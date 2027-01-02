"""模型目录、本地就绪度检测、完整性校验与 audio-separator 注册表管理。"""

from __future__ import annotations

import json
import os
import struct
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# 中国大陆用户手动下载模型与音源的网盘地址
NETDISK_URL = "https://yun.139.com/shareweb/#/w/i/2zZhw4xwMTHib"

# 模型大类标识
CATEGORY_SEPARATION = "separation"
CATEGORY_MIDI = "midi"
CATEGORY_SOUNDFONT = "soundfont"

# MuScriptor 各档位默认 config.json（用于网盘手动导入 .safetensors 时自动补齐）
MUSCRIPTOR_CONFIG_JSONS: Dict[str, str] = {
    "muscriptor_small": json.dumps(
        {
            "model_type": "muscriptor",
            "variant": "small",
            "dim": 768,
            "num_heads": 12,
            "num_layers": 14,
            "card": 1393,
        },
        indent=2,
    ),
    "muscriptor_medium": json.dumps(
        {
            "model_type": "muscriptor",
            "variant": "medium",
            "dim": 1024,
            "num_heads": 16,
            "num_layers": 24,
            "card": 1395,
        },
        indent=2,
    ),
    "muscriptor_large": json.dumps(
        {
            "model_type": "muscriptor",
            "variant": "large",
            "dim": 1536,
            "num_heads": 24,
            "num_layers": 48,
            "card": 1395,
        },
        indent=2,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """单个开源模型（音频分离或转 MIDI 乐谱）的元数据、协议声明与多线路下载定义。"""

    model_id: str
    short_name: str
    display_name: str
    role_summary: str
    filename: str
    yaml_filename: str
    registration_name: str
    size_bytes: int
    min_size_bytes: int
    metrics_badge: str
    cn_urls: Tuple[str, ...]
    global_urls: Tuple[str, ...]
    upstream_repo: str
    default_overlap: int = 4
    category: str = CATEGORY_SEPARATION
    model_format: str = "ckpt"  # "ckpt" | "onnx" | "zip_onnx" | "safetensors" | "builtin_pt"
    relative_subdir: str = ""
    license_id: str = "MIT"
    is_non_commercial: bool = False
    license_notice: str = ""
    track_role: str = ""
    usage_hint: str = ""
    required_archive_files: Tuple[str, ...] = ()
    companion_files: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], str], ...] = ()
    bundled_package_file: Optional[Tuple[str, str]] = None
    sha256: str = ""

    @property
    def size_mb_text(self) -> str:
        """返回人类可读的文件体积估算文本（MiB / GiB）。"""
        mb = self.size_bytes / (1024 * 1024)
        if mb >= 1024.0:
            return f"{self.size_bytes / (1024 ** 3):.2f} GB"
        return f"{mb:.1f} MB"

    @property
    def license_unconfirmed(self) -> bool:
        """权重页面未明示许可时，不能沿用训练代码的许可。"""
        return self.license_id == "unknown"

    @property
    def requires_yaml(self) -> bool:
        """是否依赖同目录下的分离模型 YAML 配置文件。"""
        return bool(self.yaml_filename)


@dataclass(frozen=True)
class WorkflowModeSpec:
    """工作流模式定义，用于界面展示、所需模型门控与流程图渲染。"""

    mode_id: str
    title: str
    subtitle: str
    badge: str
    description: str
    required_models: Tuple[str, ...]
    supports_hybrid_strategy: bool = False
    supports_pure_vocal_skip: bool = False
    supports_accompaniment_merge: bool = False


@dataclass(frozen=True)
class MidiTargetSpec:
    """独立/联动转 MIDI 轨道目标定义。"""

    target_id: str
    title: str
    subtitle: str
    engine_label: str
    recommended_models: Tuple[str, ...]


@dataclass(frozen=True)
class ModelCardGroup:
    """模型与下载馆展示卡片分组（支持同模型多尺寸合并在一张卡片内切换）。"""

    group_id: str
    title: str
    category: str
    variant_ids: Tuple[str, ...]
    variant_labels: Tuple[Tuple[str, str], ...] = ()
    default_variant_id: str = ""


@dataclass(frozen=True)
class ModelStatus:
    """本地模型文件的就绪状态快照。"""

    spec: ModelSpec
    ckpt_exists: bool
    ckpt_valid: bool
    yaml_exists: bool
    ckpt_size: int
    reason: str
    ckpt_path: Path
    yaml_path: Path

    @property
    def is_ready(self) -> bool:
        """模型权重与配置文件（或归档文件）同时有效时返回 True。"""
        if self.spec.requires_yaml:
            return self.ckpt_valid and self.yaml_exists
        return self.ckpt_valid


# 默认推荐轻量转 MIDI 套装（兼顾速度、低显存与功能完整性）
RECOMMENDED_MIDI_PACK: Tuple[str, ...] = (
    "adtof_drums",
    "dettato_drums",
    "dettato_notes",
    "game_small",
    "muscriptor_small",
    "beat_this",
)

# 各分离模型的 (权重GB, 原生dim_t, 原生半精度激活GB) 估算参数（供显存预估与模型目录共用）
SEPARATION_VRAM_PARAMS: Dict[str, Tuple[float, int, float]] = {
    "subroformer_base": (0.4, 1101, 0.9),
    "leap_xe": (0.45, 1876, 1.55),
    "sw_fixed": (0.78, 1101, 1.45),
    "karaoke_anvuew": (0.38, 1251, 1.15),
    "bowed_strings": (0.38, 1251, 1.35),
    "wind_mega53": (0.22, 1101, 1.05),
}

# Large 沿用原加载路径的历史峰值作为预估，待新路径完成实卡复测后再校准。
MUSCRIPTOR_VRAM_GB: Dict[str, Tuple[float, float]] = {
    "small": (1.6, 2.5),
    "medium": (2.7, 4.5),
    "large": (13.9, 16.0),
}
GAME_VRAM_GB = {"game_small": 2.0, "game_medium": 2.68, "game_large": 3.05}
GAME_RECOMMENDED_VRAM_GB = {"game_small": 4.0, "game_medium": 5.5, "game_large": 7.5}
GAME_GPU_HEADROOM_GB = 0.5
MUSCRIPTOR_LARGE_RECOMMENDED_VRAM_GB = 15.0
MUSCRIPTOR_CPU_RAM_GB: Dict[str, float] = {
    "small": 2.2,
    "medium": 4.2,
    "large": 8.8,
}


def recommend_muscriptor_variant(vram_gb: float, precision: str) -> str:
    """根据标称显存档位推荐自动选择的模型。"""
    if vram_gb >= MUSCRIPTOR_LARGE_RECOMMENDED_VRAM_GB and precision in ("FP16", "BF16"):
        return "large"
    return "medium" if vram_gb >= 5.5 else "small"


def recommend_game_model(vram_gb: Optional[float]) -> str:
    """按标称显存档位推荐 GAME 下载版本，保留无硬件信息时的均衡默认。"""
    if vram_gb is None:
        return "game_medium"
    return next(
        (mid for mid in reversed(GAME_RECOMMENDED_VRAM_GB) if vram_gb >= GAME_RECOMMENDED_VRAM_GB[mid]),
        "game_small",
    )

# 各模型实证效果、硬件资源与配置需求清单（严格依据项目 benchmark 与推理管线）
MODEL_CAPABILITY_PROFILES: Dict[str, Dict[str, Any]] = {
    "subroformer_base": {
        "effect_summary": "48 kHz 四轨模型的人声输出，伴奏由原声减去人声得到。",
        "vram_half_gb": 1.6, "vram_fp32_gb": 2.5, "supports_cpu": True,
        "dependencies": "PyTorch、einops、librosa、soxr、safetensors",
        "min_ram_gb": 4.0,
        "audio_requirements": "单声道或立体声，导出 44.1 kHz，模型内部使用 48 kHz。",
        "config_tips": "固定双声道、单窗口推理，分段大小设置仅作用于其他分离器。",
        "recommended_precision": "CUDA 优先 BF16，其次 FP16，不支持时用 FP32",
        "segment_tip": "固定 2 秒窗口，默认重叠 4 倍。",
    },
    "leap_xe": {
        "effect_summary": "MVSEP 公开基准：Vocals SDR 11.79 dB (SI-SDR 11.43 dB)、Instrumental SDR 18.10 dB (SI-SDR 18.01 dB)；高频人声保留完整、伴奏泄漏极低。",
        "vram_half_gb": 2.5,
        "vram_fp32_gb": 3.8,
        "cpu_ram_gb": 2.4,
        "min_vram_gb": 4.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "CUDA 混合精度（GTX 16 系及 RTX 使用 FP16，GTX 10 系及更早用 FP32）",
        "segment_tip": "默认原生大窗（dim_t=1876）；≤6 GB 显存可设 segment_size=512（半精度可降至约 1.5 GB）；默认 overlap=2。",
        "audio_requirements": "支持 WAV / FLAC / MP3 / M4A / OGG 等主流格式（由 FFmpeg/soundfile 自动解码）。",
        "dependencies": "audio-separator==0.48.0 + bs_roformer_leap_xe_voc_config.yaml",
        "config_tips": "适合翻唱消音、提取清唱，以及在「六轨分离」中先做高纯人声与纯伴奏前置拆分。",
    },
    "sw_fixed": {
        "effect_summary": "MVSEP 公开基准：Instrumental 17.57 dB、Bass 14.56 dB、Drums 14.04 dB、Vocals 11.27 dB、Other 8.66 dB；单次推理拆出人声/贝斯/鼓/吉他/钢琴/其他共 6 轨。",
        "vram_half_gb": 2.7,
        "vram_fp32_gb": 4.1,
        "cpu_ram_gb": 2.4,
        "min_vram_gb": 4.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "CUDA 混合精度 FP16，或 FP32",
        "segment_tip": "默认原生窗（dim_t=1101）；≤6 GB 显存可设 segment_size=512（半精度约 2.0 GB）；默认 overlap=4。",
        "audio_requirements": "支持 WAV / FLAC / MP3 / M4A / OGG 等主流格式，可搭配独立人声模型。",
        "dependencies": "audio-separator==0.48.0 + BS-Rofo-SW-Fixed-roformer.yaml",
        "config_tips": "全曲六轨分离与「全曲一键转 MIDI」的核心前置分轨模型；分轨后各乐器再路由至对应专精转谱引擎。",
    },
    "karaoke_anvuew": {
        "effect_summary": "MVSEP 公开基准：Lead Vocals SDR 10.23 dB、Backing/Instrumental SDR 15.61 dB；可将混合人声自然拆分为主唱干声与和声/伴唱。",
        "vram_half_gb": 2.0,
        "vram_fp32_gb": 3.0,
        "cpu_ram_gb": 2.0,
        "min_vram_gb": 4.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "CUDA 混合精度 FP16，或 FP32",
        "segment_tip": "默认原生窗（dim_t=1251）；默认 overlap=4；显存紧张可设 segment_size=512。",
        "audio_requirements": "输入既可为完整歌曲（先提取人声），也可为已分离的纯人声（可勾选跳过伴奏提取）。",
        "dependencies": "audio-separator==0.48.0 + karaoke_bs_roformer_anvuew_config.yaml",
        "config_tips": "主唱干声直接交给 OpenVPI GAME 转主旋律 MIDI，可大幅减少和声叠音导致的重音干扰。",
    },
    "bowed_strings": {
        "effect_summary": "MVSEP 弓弦专项 #10610 为 4.69 dB，专精提取小提琴、中提琴、大提琴、低音提琴与弦乐齐奏。",
        "vram_half_gb": 2.2,
        "vram_fp32_gb": 3.4,
        "cpu_ram_gb": 2.2,
        "min_vram_gb": 4.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "CUDA 混合精度 FP16，或 FP32",
        "segment_tip": "默认原生窗（dim_t=1251），默认 overlap=4；可按需开启 TTA 测试时增强。",
        "audio_requirements": "配合「细拆 Other 轨」功能在无损中间音轨上执行，配合复数谱 Wiener 投影避免与吉他/钢琴串音。",
        "dependencies": "audio-separator==0.48.0 + gilliaan_bsroformer_bowedstrings_v2.yaml",
        "config_tips": "交响乐、影视配乐与含弦乐编曲的流行歌推荐下载；若曲目纯电子无弦乐，投影门控会自动无损归还 Synth/Misc。",
    },
    "wind_mega53": {
        "effect_summary": "MVSEP 管乐专项 #10701 为 8.63 dB，体积仅 74 MB；专精提取铜管与木管总轨。",
        "vram_half_gb": 1.8,
        "vram_fp32_gb": 2.6,
        "cpu_ram_gb": 1.8,
        "min_vram_gb": 3.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "CUDA 混合精度 FP16，或 FP32",
        "segment_tip": "默认原生窗（dim_t=1101），默认 overlap=4；可按需开启 TTA 测试时增强。",
        "audio_requirements": "配合 Bowed Strings V2 与复数谱防撕裂投影门控使用，避免在无管乐流行曲中误窃弦乐中低频。",
        "dependencies": "audio-separator==0.48.0 + bs_roformer_mega_53stem_wind_mvsep_config.yaml",
        "config_tips": "适合管弦乐、放克铜管、爵士萨克斯/长笛/单簧管等管乐丰富的曲目；需与「细拆 Other 轨」搭配启用。",
    },
    "transkun_v2": {
        "effect_summary": "内置版分别识别离键与踏板，可在钢琴窗保留踏板或直接延长音符。叠加本工程声学协同管线后，8 曲实测 CQT 0.8679 / Chroma 0.9822 / Env 0.8936 / 力度相关 0.819，单曲耗时 10–16s。",
        "vram_half_gb": 1.6,
        "vram_fp32_gb": 1.6,
        "cpu_ram_gb": 1.6,
        "min_vram_gb": 2.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "PyTorch CUDA / CPU（自动）",
        "segment_tip": "内置滑窗推理，无需手动调 segment_size。",
        "audio_requirements": "适合纯钢琴独奏或分轨钢琴音频；支持 bake（全平台饱满时值）与 preserve_cc64（原生踏板）双模式。",
        "dependencies": "transkun==2.0.1（权重 2.0.pt 已随程序包内置，开箱即用无需下载）",
        "config_tips": "钢琴轨默认且唯一最佳首选；无需额外下载。",
    },
    "adtof_drums": {
        "effect_summary": "基于 359 小时真实非合成音乐训练，跨库零样本 F1：MDB 0.81、ENST 0.78、RBMA 0.65；精确输出底鼓/军鼓/通鼓/踩镲/吊镲 5 类鼓谱。",
        "vram_half_gb": 0.35,
        "vram_fp32_gb": 0.35,
        "cpu_ram_gb": 0.15,
        "min_vram_gb": 0.5,
        "min_ram_gb": 2.0,
        "supports_cpu": True,
        "recommended_precision": "ONNX Runtime（有 CUDA 运行库优先 GPU，否则 CPU 极速推理）",
        "segment_tip": "整曲低内存极速推理，仅 2.1 MB。",
        "audio_requirements": "适用于独立鼓轨或全曲打击乐提取，输出映射至标准 GM Channel 10。",
        "dependencies": "onnxruntime（或 onnxruntime-gpu）",
        "config_tips": "与 Dettato Drums 配合使用可兼顾常规架子鼓与管弦定音鼓。",
    },
    "dettato_drums": {
        "effect_summary": "自动区分常规架子鼓与管弦打击乐，单独输出有音高的定音鼓（Timpani），并与 ADTOF 联合补全底鼓漏检。",
        "vram_half_gb": 0.5,
        "vram_fp32_gb": 0.6,
        "cpu_ram_gb": 0.6,
        "min_vram_gb": 1.0,
        "min_ram_gb": 2.0,
        "supports_cpu": True,
        "recommended_precision": "CUDA 优先原生 BF16，旧卡用 FP16 混合精度或 FP32，支持 CPU",
        "segment_tip": "自动以 300s 分段（4s 重叠）流式推理，极低内存占用。",
        "audio_requirements": "建议使用 44.1 kHz 及以上音源（低采样率丢失的高频镲片瞬态无法恢复）。",
        "dependencies": "dettato==2.0.1 + safetensors + config.json",
        "config_tips": "推荐与 adtof_drums 一并下载，用于鼓组转谱及交响定音鼓识别。",
    },
    "dettato_notes": {
        "effect_summary": "在原曲混音中独立检测有调起音，负责合谱时复核与补回被合并策略丢弃的音符，同时支撑 CLI 的 m2i support 与 m2i stereo-review 声学取证。",
        "vram_half_gb": 0.6,
        "vram_fp32_gb": 0.8,
        "cpu_ram_gb": 0.8,
        "min_vram_gb": 1.0,
        "min_ram_gb": 2.0,
        "supports_cpu": True,
        "recommended_precision": "CUDA 优先原生 BF16，旧卡用 FP16 混合精度或 FP32，支持 CPU",
        "segment_tip": "内部按 60s 分段（8s 重叠）在 16 kHz 单声道上推理。",
        "audio_requirements": "输入音频与分轨需保持时间轴一致（内部自动重采样至 16 kHz）。",
        "dependencies": "dettato==2.0.1 + safetensors + config.json",
        "config_tips": "全曲多轨合谱与 AI 代理声学复核（support / stereo-review）必备。",
    },
    "game_small": {
        "effect_summary": "OpenVPI GAME v1.0.3（D3PM 离散扩散边界切分，Small 轻量版），支持中/粤/日/英人声旋律与音符边界识别，工程推理 F1 约 0.977–0.979。",
        "vram_half_gb": GAME_VRAM_GB["game_small"],
        "vram_fp32_gb": GAME_VRAM_GB["game_small"],
        "cpu_ram_gb": 0.25,
        "min_vram_gb": 4.0,
        "min_ram_gb": 2.0,
        "supports_cpu": True,
        "recommended_precision": "ONNX Runtime（有 CUDA 运行库优先 GPU，否则 CPU）",
        "segment_tip": "自动按静音切段推理，体积仅 43.6 MB，适合快速提取或低配设备。",
        "audio_requirements": "推荐输入干声或主唱轨；支持指定语种（auto/zh/yue/ja/en）。",
        "dependencies": "onnxruntime + zip 自动解压校验（encoder/segmenter/estimator/dur2bd/bd2dur.onnx）",
        "config_tips": "轻量首选；追求真假音与装饰音更高精度时可升级 game_medium 或 game_large。",
    },
    "game_medium": {
        "effect_summary": "OpenVPI GAME v1.0.3 均衡推荐版（171.4 MB），D3PM 扩散边界切分与真假音音高稳定度明显高于 Small，工程 F1 约 0.977–0.979。",
        "vram_half_gb": GAME_VRAM_GB["game_medium"],
        "vram_fp32_gb": GAME_VRAM_GB["game_medium"],
        "cpu_ram_gb": 0.4,
        "min_vram_gb": 6.0,
        "min_ram_gb": 2.0,
        "supports_cpu": True,
        "recommended_precision": "ONNX Runtime（GPU/CPU 均可）",
        "segment_tip": "自动静音切段推理，显存会随切片长度变化。",
        "audio_requirements": "推荐输入纯净人声或主唱干声，支持中/粤/日/英四语种。",
        "dependencies": "onnxruntime + zip 自动解压校验",
        "config_tips": "日常流行/ACG/民谣人声主旋律扒谱均衡推荐。",
    },
    "game_large": {
        "effect_summary": "OpenVPI GAME v1.0.3 大型版（344.9 MB），适合转音、倚音较多的歌声。",
        "vram_half_gb": GAME_VRAM_GB["game_large"],
        "vram_fp32_gb": GAME_VRAM_GB["game_large"],
        "cpu_ram_gb": 0.6,
        "min_vram_gb": 6.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "ONNX Runtime（GPU/CPU 均可）",
        "segment_tip": "自动静音切段推理，推理速度略慢于 Medium。",
        "audio_requirements": "搭配 Karaoke Anvuew 提取的纯净主唱干声可发挥最高精度。",
        "dependencies": "onnxruntime + zip 自动解压校验",
        "config_tips": "人声细节要求极高且硬盘空间充裕时推荐，下载后可设为 game_group 工作默认。",
    },
    "muscriptor_small": {
        "effect_summary": "MuScriptor 100M 轻量版，支持 35+ 乐器条件锁定；在全曲一键模式下负责吉他/贝斯/弦乐/管乐/合成器等轨转写与全曲兜底。",
        "vram_half_gb": MUSCRIPTOR_VRAM_GB["small"][0],
        "vram_fp32_gb": MUSCRIPTOR_VRAM_GB["small"][1],
        "cpu_ram_gb": 2.2,
        "min_vram_gb": 3.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "BF16 / FP16（约 1.6 GB 显存；无独显时 CPU 约 2.2 GB 内存）",
        "segment_tip": "内部按 5 秒切片推理（与乐器条件锁定协同）。",
        "audio_requirements": "内部重采样至 16 kHz 单声道，支持吉他/贝斯/弦乐/管乐/合成器或全混音。",
        "dependencies": "muscriptor==0.4.0 + safetensors + config.json",
        "config_tips": "适合 ≤6 GB 显存显卡或纯 CPU 设备。",
    },
    "muscriptor_medium": {
        "effect_summary": "MuScriptor 307M 均衡主力版，精度显著高于 Small 且耗时适中；支持吉他/贝斯/弦乐/管乐/合成器条件锁定。",
        "vram_half_gb": MUSCRIPTOR_VRAM_GB["medium"][0],
        "vram_fp32_gb": MUSCRIPTOR_VRAM_GB["medium"][1],
        "cpu_ram_gb": 4.2,
        "min_vram_gb": 6.0,
        "min_ram_gb": 8.0,
        "supports_cpu": True,
        "recommended_precision": "BF16 / FP16（半精度约 2.7 GB 显存；FP32 约 4.5 GB）",
        "segment_tip": "内部按 5 秒切片推理。",
        "audio_requirements": "内部重采样至 16 kHz 单声道，推荐配合 6 轨/Other 细拆后的纯净分轨。",
        "dependencies": "muscriptor==0.4.0 + safetensors + config.json",
        "config_tips": "8 GB 显存显卡黄金推荐（与 6 轨分轨同开也不易爆显存）。",
    },
    "muscriptor_large": {
        "effect_summary": "MuScriptor 1.4B 旗舰版：372 曲 D_Test 上 Multi F1 47.8–48.2（约 2.2× 于 YourMT3+ 21.9）、Onset F1 60.4、Frame F1 72.4；可处理复音扫弦及管弦编曲。",
        "vram_half_gb": MUSCRIPTOR_VRAM_GB["large"][0],
        "vram_fp32_gb": MUSCRIPTOR_VRAM_GB["large"][1],
        "cpu_ram_gb": 8.8,
        "min_vram_gb": 16.0,
        "min_ram_gb": 16.0,
        "supports_cpu": True,
        "recommended_precision": "建议 BF16 / FP16；旧版 BF16 八批次峰值保留约 13.9 GB",
        "segment_tip": "内部按 5 秒切片推理，单曲耗时约为 Transkun 的 6.5–8.5 倍（100s+）。",
        "audio_requirements": "内部重采样至 16 kHz 单声道；吉他/贝斯/弦乐/管乐/其他轨最高精度首选。",
        "dependencies": "muscriptor==0.4.0 + safetensors + config.json",
        "config_tips": "建议 16 GB 显卡使用半精度；显存紧张时自动减少批量。",
    },
    "beat_this": {
        "effect_summary": "ISMIR 2024 基准：Ballroom Beat F1 97.5% / Downbeat 95.3%、GTZAN Beat F1 92.6% / Downbeat 85.4%；叠加本工程 RANSAC 稳态锁拍后 8/8 实测 100% 锁拍。",
        "vram_half_gb": 0.7,
        "vram_fp32_gb": 0.9,
        "cpu_ram_gb": 0.8,
        "min_vram_gb": 1.0,
        "min_ram_gb": 2.0,
        "supports_cpu": True,
        "recommended_precision": "PyTorch CUDA / CPU（自动，未安装时自动回退恒定拍速永不阻塞）",
        "segment_tip": "全曲仅执行一次主节拍探测（16 kHz），开销极低。",
        "audio_requirements": "用于生成真实动态 Tempo Map 与小节线对齐；离线缺失时安全回退。",
        "dependencies": "beat-this（随 audio-separator/项目环境提供）+ beat_this-final0.ckpt",
        "config_tips": "避免直连境外 JKU 网盘超时，建议下载缓存到本地 models/midi/。",
    },
    "musescore_general_sf3": {
        "effect_summary": "38.1 MB 轻量极速全乐器 SF3 音源，覆盖完整 128 种 GM 乐器与鼓组，打开编曲台秒开即听。",
        "vram_half_gb": 0.0,
        "vram_fp32_gb": 0.0,
        "cpu_ram_gb": 0.15,
        "min_vram_gb": 0.0,
        "min_ram_gb": 2.0,
        "supports_cpu": True,
        "recommended_precision": "WebAudio SpessaSynth AudioWorklet（CPU/内存运行，不占显存）",
        "segment_tip": "不适用",
        "audio_requirements": "浏览器内置合成器实时加载；音色较基础但零等待。",
        "dependencies": "内置 SpessaSynth 引擎",
        "config_tips": "适合低内存轻薄本或只想快速核对音高/节奏的场景。",
    },
    "sgm_yamaha_grand_sf2": {
        "effect_summary": "528.3 MB 全曲风均衡主力 SF2 音源，内置高品质雅马哈音乐会大钢琴与升级吉他/贝斯，流行、摇滚、ACG 与交响表现均衡自然。",
        "vram_half_gb": 0.0,
        "vram_fp32_gb": 0.0,
        "cpu_ram_gb": 0.8,
        "min_vram_gb": 0.0,
        "min_ram_gb": 4.0,
        "supports_cpu": True,
        "recommended_precision": "WebAudio SpessaSynth AudioWorklet（约占 600–800 MB 系统内存，不占显存）",
        "segment_tip": "不适用",
        "audio_requirements": "通用 128 种 GM 音色与鼓组，加载流畅。",
        "dependencies": "内置 SpessaSynth 引擎",
        "config_tips": "绝大多数创作者的一步到位日常主力推荐。",
    },
    "orpheus_hd_sf2": {
        "effect_summary": "1.20 GB 超高清写实旗舰 SF2 音源，采样规格最高，交响弦乐群、管乐、钢琴与原声乐器厚度与层次感最接近真实乐团。",
        "vram_half_gb": 0.0,
        "vram_fp32_gb": 0.0,
        "cpu_ram_gb": 1.6,
        "min_vram_gb": 0.0,
        "min_ram_gb": 16.0,
        "supports_cpu": True,
        "recommended_precision": "WebAudio SpessaSynth AudioWorklet（约占 1.3–1.6 GB 系统内存，建议 ≥16 GB 整机内存）",
        "segment_tip": "不适用",
        "audio_requirements": "首次进入编曲台载入需数秒。",
        "dependencies": "内置 SpessaSynth 引擎",
        "config_tips": "交响/影视配乐与高写实听感首选，建议 16 GB 以上内存设备使用。",
    },
}

DETTATO_STAGES = ("dettato_notes", "dettato_evidence", "dettato_grouper", "dettato_drums")
for _stage in ("dettato_evidence", "dettato_grouper"):
    MODEL_CAPABILITY_PROFILES[_stage] = {
        "effect_summary": "整曲速写专用，配合音符与鼓组模型使用。",
        "supports_cpu": True, "dependencies": "dettato==2.0.1 + safetensors",
        "config_tips": "长曲会将中间特征转存到系统内存。显存不足时回退 CPU。",
        "recommended_precision": "CUDA 优先原生 BF16，旧卡用 FP16 混合精度或 FP32，支持 CPU",
    }


def _dettato_stage(stage: str, title: str, revision: str, size: int, digest: str) -> ModelSpec:
    name = f"dettato-{stage}"
    repo = f"kobimusic/{name}"
    url = f"{repo}/resolve/{revision}/model.safetensors"
    label = f"Dettato {stage.title()}"
    config = Path(__file__).with_name(f"{name}.json").read_text(encoding="utf-8")
    return ModelSpec(
        model_id=f"dettato_{stage}", short_name=label, display_name=f"{title} · {label}",
        role_summary=title, filename=f"{name}.safetensors", yaml_filename="",
        registration_name=label, size_bytes=size, min_size_bytes=size, metrics_badge="整曲速写",
        cn_urls=(f"https://hf-mirror.com/{url}",), global_urls=(f"https://huggingface.co/{url}",),
        upstream_repo=repo, sha256=digest, category=CATEGORY_MIDI, model_format="safetensors",
        relative_subdir=f"midi/{name}", license_id="Apache-2.0", license_notice="Dettato · Apache-2.0",
        track_role=title, usage_hint="选择「整曲速写」时使用，不影响默认分轨流程。",
        companion_files=(("config.json", (), (), config),),
    )


MODEL_SPECS: Dict[str, ModelSpec] = {
    "subroformer_base": ModelSpec(
        model_id="subroformer_base",
        short_name="SubRoformer Base",
        display_name="人声与伴奏 · SubRoformer Base",
        role_summary="分离人声并保留原曲残差作为伴奏，可用于整曲自动转谱。",
        filename="subroformer_base_4stem_1400000_ema_fp16.safetensors",
        yaml_filename="", registration_name="SubRoformer Base",
        size_bytes=207349744, min_size_bytes=207349744,
        metrics_badge="人声 SDR 12.00 dB · 本机 44 段",
        cn_urls=("https://hf-mirror.com/archimickey/SubRoformer/resolve/52aec5eb034f06b897421de603b09622d83a9548/checkpoints/subroformer_base_4stem_1400000_ema_fp16.safetensors",),
        global_urls=("https://huggingface.co/archimickey/SubRoformer/resolve/52aec5eb034f06b897421de603b09622d83a9548/checkpoints/subroformer_base_4stem_1400000_ema_fp16.safetensors",),
        upstream_repo="archimickey/SubRoformer",
        sha256="1cdcafa9fd84a0a78df71b159c8896040a57d1ab5d6c783154c078952521ad0b",
        relative_subdir="subroformer", model_format="safetensors",
        license_id="MIT", license_notice="MIT · Copyright (c) 2026 ArchiMickey",
        track_role="人声与伴奏",
        usage_hint="独立分离优先 SubRoformer，自动扒谱优先已装的 Leap Xe。手动指定默认型号对两者都生效。",
        companion_files=(("config.json", (), (), (Path(__file__).parent / "vendor/subroformer/base.json").read_text(encoding="utf-8")),),
    ),
    # ==================== I. 音频分离模型 ====================
    "leap_xe": ModelSpec(
        model_id="leap_xe",
        short_name="Leap Xe",
        display_name="人声与伴奏分离模型 (Leap Xe)",
        role_summary="将混合歌曲拆分为纯净人声与完整伴奏，高频保留完整、伴奏残留低。",
        filename="bs_leap_xe_voc.ckpt",
        yaml_filename="bs_roformer_leap_xe_voc_config.yaml",
        registration_name="Roformer Model: BS-Roformer-Leap-Xe-Vocals",
        size_bytes=267_796_851,
        min_size_bytes=240_000_000,
        metrics_badge="人声与伴奏 · 分轨转谱优先",
        cn_urls=(
            "https://hf-mirror.com/pcunwa/BS-Roformer-Leap/resolve/main/Xe/bs_leap_xe_voc.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/main/Xe/bs_leap_xe_voc.ckpt",
        ),
        upstream_repo="pcunwa/BS-Roformer-Leap (Xe)",
        default_overlap=2,
        category=CATEGORY_SEPARATION,
        model_format="ckpt",
        license_id="unknown",
        license_notice="Leap Xe 权重页未标明许可，发布或商用前请向作者确认。",
        track_role="人声 / 伴奏",
        usage_hint="分轨转谱时优先使用已安装的这个版本，也可单独分离人声。",
    ),
    "sw_fixed": ModelSpec(
        model_id="sw_fixed",
        short_name="SW-Fixed",
        display_name="六轨全乐器分离模型 (SW-Fixed)",
        role_summary="同时从歌曲中分离出人声、贝斯、鼓组、吉他、钢琴及其他伴奏共 6 条音轨。",
        filename="BS-Rofo-SW-Fixed.ckpt",
        yaml_filename="BS-Rofo-SW-Fixed-roformer.yaml",
        registration_name="Roformer Model: BS-Rofo-SW-Fixed",
        size_bytes=699_412_152,
        min_size_bytes=600_000_000,
        metrics_badge="分离人声和五类伴奏",
        cn_urls=(
            "https://hf-mirror.com/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.ckpt",
            "https://hf-mirror.com/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.ckpt",
            "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
        ),
        upstream_repo="FractalSurfer/BS-RoFormer-SW-6stem",
        default_overlap=4,
        category=CATEGORY_SEPARATION,
        model_format="ckpt",
        license_id="unknown",
        license_notice="SW-Fixed 上游和镜像均标为许可未知，发布或商用前请向作者确认。",
        track_role="6 轨全乐器",
        usage_hint="分轨后可直接对接 Transkun（钢琴）/ ADTOF（鼓组）/ GAME（人声）/ MuScriptor（吉他·贝斯）扒谱。",
    ),
    "karaoke_anvuew": ModelSpec(
        model_id="karaoke_anvuew",
        short_name="Karaoke Anvuew",
        display_name="主唱与和声分离模型 (Karaoke Anvuew)",
        role_summary="将包含混唱的人声进一步拆分为单独的主唱干声与和声/伴唱轨，过渡自然。",
        filename="karaoke_bs_roformer_anvuew.ckpt",
        yaml_filename="karaoke_bs_roformer_anvuew_config.yaml",
        registration_name="Roformer Model: BS-Roformer-Karaoke-Anvuew",
        size_bytes=204_486_925,
        min_size_bytes=180_000_000,
        metrics_badge="分开主唱与和声",
        cn_urls=(
            "https://hf-mirror.com/anvuew/karaoke_bs_roformer/resolve/main/karaoke_bs_roformer_anvuew.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/anvuew/karaoke_bs_roformer/resolve/main/karaoke_bs_roformer_anvuew.ckpt",
        ),
        upstream_repo="anvuew/karaoke_bs_roformer",
        default_overlap=4,
        category=CATEGORY_SEPARATION,
        model_format="ckpt",
        license_id="GPL-3.0",
        license_notice="Anvuew 模型卡标明 GPL-3.0，分发前请查看原作者条款。",
        track_role="主唱 / 和声",
        usage_hint="主唱干声可直接交给 GAME 精扒主旋律 MIDI，大幅降低和声叠音干扰。",
    ),
    "bowed_strings": ModelSpec(
        model_id="bowed_strings",
        short_name="Bowed Strings V2",
        display_name="弓弦乐专精分离模型 (Bowed Strings V2)",
        role_summary="专精提取小提琴、中提琴、大提琴、低音提琴及弦乐齐奏，适合听弦乐的齐奏与铺底。",
        filename="gilliaan_bsroformer_bowedstrings_v2.ckpt",
        yaml_filename="gilliaan_bsroformer_bowedstrings_v2.yaml",
        registration_name="Roformer Model: BS-Roformer-BowedStrings-V2",
        size_bytes=303_413_749,
        min_size_bytes=260_000_000,
        metrics_badge="弓弦乐 (4.70 dB)",
        cn_urls=(
            "https://hf-mirror.com/gilliaan/Stem-Separation-Models/resolve/main/BowedStrings/BandSplitRoformer/gilliaan_bsroformer_bowedstrings_v2.ckpt",
            "https://hf-mirror.com/noblebarkrr/mvsepless_resources/resolve/main/bs_roformer/bs_bowed_str2_gilliaaan.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/gilliaan/Stem-Separation-Models/resolve/main/BowedStrings/BandSplitRoformer/gilliaan_bsroformer_bowedstrings_v2.ckpt",
            "https://huggingface.co/noblebarkrr/mvsepless_resources/resolve/main/bs_roformer/bs_bowed_str2_gilliaaan.ckpt",
        ),
        upstream_repo="gilliaan/Stem-Separation-Models (BowedStrings V2)",
        default_overlap=4,
        category=CATEGORY_SEPARATION,
        model_format="ckpt",
        license_id="CC BY-NC-SA 4.0",
        is_non_commercial=True,
        license_notice="权重协议 CC BY-NC-SA 4.0（来源 gilliaan/Stem-Separation-Models）：禁止售卖模型权重或打包为商业收费服务。",
        track_role="弓弦乐总轨",
        usage_hint="配合「细拆其他轨」功能，从伴奏中拆出独立的弦乐音轨并生成更干净的弦乐 MIDI，适合交响、配乐与流行曲。",
    ),
    "wind_mega53": ModelSpec(
        model_id="wind_mega53",
        short_name="Wind Mega-53",
        display_name="管乐总轨分离模型 (Wind Mega-53)",
        role_summary="专精提取铜管（小号/长号/圆号/大号）与木管（长笛/萨克斯/单簧管/双簧管/巴松），体积仅 74 MB。",
        filename="bs_mega_53stem_wind_mvsep.ckpt",
        yaml_filename="bs_roformer_mega_53stem_wind_mvsep_config.yaml",
        registration_name="Roformer Model: BS-Roformer-Wind-Mega53",
        size_bytes=77_616_219,
        min_size_bytes=65_000_000,
        metrics_badge="管乐(铜/木管) (8.63 dB)",
        cn_urls=(
            "https://hf-mirror.com/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/resolve/main/v1/bs_mega_53stem_wind_mvsep.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/resolve/main/v1/bs_mega_53stem_wind_mvsep.ckpt",
        ),
        upstream_repo="ZFTurbo MSST v1.0.21 / noblebarkrr single-stem repack",
        default_overlap=4,
        category=CATEGORY_SEPARATION,
        model_format="ckpt",
        license_id="unknown",
        license_notice="单轨管乐权重页面未标明许可，发布或商用前请向作者确认。",
        track_role="管乐总轨（铜管+木管）",
        usage_hint="与弓弦乐模型配合，把其他伴奏里的弦乐和管乐分开。",
    ),
    # ==================== II. 转 MIDI 乐谱模型 ====================
    "transkun_v2": ModelSpec(
        model_id="transkun_v2",
        short_name="Transkun V2",
        display_name="钢琴专精转 MIDI 模型 (Transkun V2)",
        role_summary="钢琴转谱，记录每次触键的力度和离键时间，可以单独保留延音踏板。",
        filename="transkun_2.0.pt",
        yaml_filename="",
        registration_name="Transkun V2 Piano",
        size_bytes=59_140_000,
        min_size_bytes=45_000_000,
        metrics_badge="钢琴转谱 (随包内置)",
        cn_urls=(),
        global_urls=(),
        upstream_repo="Yujia-Yan/Transkun (PyPI transkun==2.0.1)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="builtin_pt",
        relative_subdir="midi",
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（已随 transkun==2.0.1 内置 2.0.pt 与 2.0.conf，开箱即用无需额外下载）。",
        track_role="钢琴转谱",
        usage_hint="专精钢琴（含复调和弦、动态力度与 CC64 延音踏板）；另有纯 ONNX 参考源 TuesdayCrowd/transkun-onnx (MIT)。",
        bundled_package_file=("transkun", "pretrained/2.0.pt"),
    ),
    "dettato_evidence": _dettato_stage(
        "evidence", "整曲音符修复", "5633f28ee330a48bc31bdd3f9f98bb1a71206141", 19_731_388,
        "25f06767a6ad72a9d409701b11ae500bd54622b3d7ddde8dd51152a148a3833a",
    ),
    "dettato_grouper": _dettato_stage(
        "grouper", "整曲声部归属", "5a94cea2329f53228d7bcf1fd6a9f8d9778cc75b", 11_603_972,
        "4d46f18dc59201d4392b5ee31a3e0640ea89268cf1fa7b8b087dcd910193e07c",
    ),
    "dettato_notes": ModelSpec(
        model_id="dettato_notes",
        short_name="Dettato Notes",
        display_name="合谱补音 · Dettato Notes",
        role_summary="在原曲中独立检测起音，复核分轨中被合并策略移除的音符。",
        filename="dettato-notes.safetensors",
        yaml_filename="",
        registration_name="Dettato Notes",
        size_bytes=61_227_952,
        min_size_bytes=61_227_952,
        metrics_badge="原曲与分轨联合复核",
        cn_urls=("https://hf-mirror.com/kobimusic/dettato/resolve/a0d1e354d282c4ed458b83b287065587979b053e/model.safetensors",),
        global_urls=("https://huggingface.co/kobimusic/dettato/resolve/a0d1e354d282c4ed458b83b287065587979b053e/model.safetensors",),
        upstream_repo="kobimusic/dettato",
        sha256="696d22c5341c6e3df1bdb5670cb7945b65aa36f06811dfa5dfe73dc06cd53be5",
        category=CATEGORY_MIDI,
        model_format="safetensors",
        relative_subdir="midi/dettato-notes",
        license_id="Apache-2.0",
        license_notice="Dettato · Apache-2.0",
        track_role="多轨合谱复核",
        usage_hint="下载后合谱时自动生效，补回的音符可在 Recovered notes 轨单独试听。",
        companion_files=(("config.json", (), (), Path(__file__).with_name("dettato-notes.json").read_text(encoding="utf-8")),),
    ),
    "dettato_drums": ModelSpec(
        model_id="dettato_drums",
        short_name="Dettato Drums",
        display_name="打击乐增强 · Dettato Drums",
        role_summary="自动区分鼓组和管弦打击乐，单独输出有音高的定音鼓。常规鼓组与 ADTOF 联合检测。",
        filename="dettato-drums.safetensors",
        yaml_filename="",
        registration_name="Dettato Drums",
        size_bytes=20_195_244,
        min_size_bytes=20_195_244,
        metrics_badge="鼓组与管弦打击乐",
        cn_urls=("https://hf-mirror.com/kobimusic/dettato-drums/resolve/97801f2328e32e4c87b12586aa81121f62cacacb/model.safetensors",),
        global_urls=("https://huggingface.co/kobimusic/dettato-drums/resolve/97801f2328e32e4c87b12586aa81121f62cacacb/model.safetensors",),
        upstream_repo="kobimusic/dettato-drums",
        sha256="fbdf6243f721dc2e445270671a9361104028d331b6b9d4641ce24102cdef9613",
        category=CATEGORY_MIDI,
        model_format="safetensors",
        relative_subdir="midi/dettato-drums",
        license_id="Apache-2.0",
        license_notice="Dettato Drums · Apache-2.0",
        track_role="鼓组与管弦打击乐",
        usage_hint="建议使用 44.1 kHz 及以上音源，低采样率缺失的高频无法恢复。",
        companion_files=(("config.json", (), (), Path(__file__).with_name("dettato-drums.json").read_text(encoding="utf-8")),),
    ),
    "adtof_drums": ModelSpec(
        model_id="adtof_drums",
        short_name="ADTOF ONNX",
        display_name="鼓组专精转 MIDI 模型 (ADTOF Frame_RNN ONNX)",
        role_summary="五类鼓组识别。基于 359 小时真实非合成音乐训练的鼓组瞬态识别，精确输出底鼓/军鼓/通鼓/踩镲/吊镲 5 类鼓谱。",
        filename="adtof_frame_rnn.onnx",
        yaml_filename="",
        registration_name="ADTOF Frame_RNN ONNX",
        size_bytes=2_171_762,
        min_size_bytes=1_800_000,
        metrics_badge="轻量鼓组 (2.1 MB)",
        cn_urls=(
            "https://hf-mirror.com/thebluescreen/adtof-drums-onnx/resolve/main/adtof_frame_rnn.onnx",
        ),
        global_urls=(
            "https://huggingface.co/thebluescreen/adtof-drums-onnx/resolve/main/adtof_frame_rnn.onnx",
        ),
        upstream_repo="thebluescreen/adtof-drums-onnx (MZehren/ADTOF)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="onnx",
        relative_subdir="midi",
        license_id="CC BY-NC-SA 4.0",
        is_non_commercial=True,
        license_notice="权重协议 CC BY-NC-SA 4.0：禁止售卖模型权重或打包为商业收费软件/付费服务（详阅 README）。",
        track_role="五类鼓组识别",
        usage_hint="纯 ONNX 单文件极速推理（内置标准阈值 [0.22, 0.24, 0.32, 0.22, 0.30] 与峰值拾取），映射至 GM Channel 10。",
    ),
    "game_small": ModelSpec(
        model_id="game_small",
        short_name="GAME Small",
        display_name="人声转 MIDI 模型 · 轻量版 (OpenVPI GAME v1.0.3 Small)",
        role_summary="歌声转谱 序列（轻量版）。针对人声演唱特化的音高与音符边界模型（支持中/粤/日/英），ONNX 推理绕开旧版 NumPy 冲突。",
        filename="GAME-1.0.3-small-onnx.zip",
        yaml_filename="",
        registration_name="OpenVPI GAME v1.0.3 Small",
        size_bytes=45_676_364,
        min_size_bytes=35_000_000,
        metrics_badge="歌声转谱 · 轻量",
        cn_urls=(
            "https://gh-proxy.com/https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
            "https://ghproxy.net/https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
        ),
        global_urls=(
            "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
        ),
        upstream_repo="openvpi/GAME (v1.0.3)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="zip_onnx",
        relative_subdir="midi/game-1.0.3-small",
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（来源 openvpi/GAME，纯 ONNX 免登录直下）。",
        track_role="人声 / 主唱 / 和声转谱（轻量）",
        usage_hint="体积仅 43.6 MB，适合快速提取人声旋律 MIDI 与测试验证。",
        required_archive_files=("config.json", "encoder.onnx", "segmenter.onnx", "estimator.onnx", "dur2bd.onnx", "bd2dur.onnx"),
    ),
    "game_medium": ModelSpec(
        model_id="game_medium",
        short_name="GAME Medium",
        display_name="人声转 MIDI 模型 · 均衡版 (OpenVPI GAME v1.0.3 Medium)",
        role_summary="歌声转谱 均衡推荐。D3PM 扩散边界切分与真假音音高稳定度更高。",
        filename="GAME-1.0.3-medium-onnx.zip",
        yaml_filename="",
        registration_name="OpenVPI GAME v1.0.3 Medium",
        size_bytes=179_775_226,
        min_size_bytes=140_000_000,
        metrics_badge="歌声转谱 · 均衡推荐",
        cn_urls=(
            "https://gh-proxy.com/https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip",
            "https://ghproxy.net/https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip",
        ),
        global_urls=(
            "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip",
        ),
        upstream_repo="openvpi/GAME (v1.0.3)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="zip_onnx",
        relative_subdir="midi/game-1.0.3-medium",
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（来源 openvpi/GAME，纯 ONNX 免登录直下）。",
        track_role="人声 / 主唱 / 和声转谱（均衡）",
        usage_hint="推荐日常流行/ACG/民谣人声主旋律扒谱使用，精度与耗时均衡。",
        required_archive_files=("config.json", "encoder.onnx", "segmenter.onnx", "estimator.onnx", "dur2bd.onnx", "bd2dur.onnx"),
    ),
    "game_large": ModelSpec(
        model_id="game_large",
        short_name="GAME Large",
        display_name="人声转 MIDI 模型 · 旗舰版 (OpenVPI GAME v1.0.3 Large)",
        role_summary="人声轨最高精度 SOTA。对滑音、装饰音与颤音音高边界刻画最细。",
        filename="GAME-1.0.3-large-onnx.zip",
        yaml_filename="",
        registration_name="OpenVPI GAME v1.0.3 Large",
        size_bytes=361_619_205,
        min_size_bytes=300_000_000,
        metrics_badge="歌声转谱 · 旗舰",
        cn_urls=(
            "https://gh-proxy.com/https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-large-onnx.zip",
            "https://ghproxy.net/https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-large-onnx.zip",
        ),
        global_urls=(
            "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-large-onnx.zip",
        ),
        upstream_repo="openvpi/GAME (v1.0.3)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="zip_onnx",
        relative_subdir="midi/game-1.0.3-large",
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（来源 openvpi/GAME，纯 ONNX 免登录直下）。",
        track_role="人声 / 主唱 / 和声转谱（最高精度）",
        usage_hint="旗舰人声扒谱精度；配合 Karaoke Anvuew 主唱干声效果最佳。",
        required_archive_files=("config.json", "encoder.onnx", "segmenter.onnx", "estimator.onnx", "dur2bd.onnx", "bd2dur.onnx"),
    ),
    "muscriptor_small": ModelSpec(
        model_id="muscriptor_small",
        short_name="MuScriptor Small",
        display_name="吉他/贝斯/多乐器转 MIDI · Small (100M)",
        role_summary="吉他、贝斯及其他杂项乐器最佳开源系列（低显存版），支持指定乐器条件锁定避免误识别。",
        filename="model.safetensors",
        yaml_filename="",
        registration_name="MuScriptor Small",
        size_bytes=411_888_600,
        min_size_bytes=380_000_000,
        metrics_badge="吉他/贝斯/其他 · 低显存",
        cn_urls=(
            "https://hf-mirror.com/cocktailpeanut/muscriptor-small/resolve/main/model.safetensors",
        ),
        global_urls=(
            "https://huggingface.co/cocktailpeanut/muscriptor-small/resolve/main/model.safetensors",
        ),
        upstream_repo="cocktailpeanut/muscriptor-small (镜像自 MuScriptor)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="safetensors",
        relative_subdir="midi/muscriptor-small",
        license_id="CC BY-NC 4.0",
        is_non_commercial=True,
        license_notice="推理代码 MIT，权重 CC BY-NC 4.0：禁止售卖模型权重或打包为商业收费软件/付费服务（详阅 README）。",
        track_role="吉他 / 贝斯 / 其他轨最佳（兼全曲兜底）",
        usage_hint="约 412 MB，适合 ≤6GB 显存显卡。全曲一键转 MIDI 时负责吉他/贝斯/弦乐等，钢琴/鼓/人声仍自动交由各自专精 SOTA。",
        companion_files=(
            (
                "config.json",
                ("https://hf-mirror.com/cocktailpeanut/muscriptor-small/resolve/main/config.json",),
                ("https://huggingface.co/cocktailpeanut/muscriptor-small/resolve/main/config.json",),
                MUSCRIPTOR_CONFIG_JSONS["muscriptor_small"],
            ),
        ),
    ),
    "muscriptor_medium": ModelSpec(
        model_id="muscriptor_medium",
        short_name="MuScriptor Medium",
        display_name="吉他/贝斯/多乐器转 MIDI · Medium (307M)",
        role_summary="吉他、贝斯及弦乐/合成器等其他乐器的均衡档位，支持 36 类乐器条件锁定。",
        filename="model.safetensors",
        yaml_filename="",
        registration_name="MuScriptor Medium",
        size_bytes=1_228_144_472,
        min_size_bytes=1_100_000_000,
        metrics_badge="吉他/贝斯/其他 · 均衡推荐",
        cn_urls=(
            "https://hf-mirror.com/cocktailpeanut/muscriptor-medium/resolve/main/model.safetensors",
        ),
        global_urls=(
            "https://huggingface.co/cocktailpeanut/muscriptor-medium/resolve/main/model.safetensors",
        ),
        upstream_repo="cocktailpeanut/muscriptor-medium (镜像自 MuScriptor)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="safetensors",
        relative_subdir="midi/muscriptor-medium",
        license_id="CC BY-NC 4.0",
        is_non_commercial=True,
        license_notice="推理代码 MIT，权重 CC BY-NC 4.0：禁止售卖模型权重或打包为商业收费软件/付费服务（详阅 README）。",
        track_role="吉他 / 贝斯 / 其他轨最佳（兼全曲兜底）",
        usage_hint="8GB 显卡黄金推荐（BF16/FP16 仅约 2.2 GB 显存），在全曲一键模式下负责吉他/贝斯/其他轨与总谱补全。",
        companion_files=(
            (
                "config.json",
                ("https://hf-mirror.com/cocktailpeanut/muscriptor-medium/resolve/main/config.json",),
                ("https://huggingface.co/cocktailpeanut/muscriptor-medium/resolve/main/config.json",),
                MUSCRIPTOR_CONFIG_JSONS["muscriptor_medium"],
            ),
        ),
    ),
    "muscriptor_large": ModelSpec(
        model_id="muscriptor_large",
        short_name="MuScriptor Large",
        display_name="吉他/贝斯/多乐器转 MIDI · Large (1.4B)",
        role_summary="吉他、贝斯及其他多乐器 1.4B 旗舰精度版，对复音扫弦、贝斯律动与复杂编曲织体捕捉最强。",
        filename="model.safetensors",
        yaml_filename="",
        registration_name="MuScriptor Large",
        size_bytes=5_465_642_136,
        min_size_bytes=5_000_000_000,
        metrics_badge="吉他/贝斯/其他 · 1.4B 旗舰",
        cn_urls=(
            "https://hf-mirror.com/cocktailpeanut/muscriptor-large/resolve/main/model.safetensors",
        ),
        global_urls=(
            "https://huggingface.co/cocktailpeanut/muscriptor-large/resolve/main/model.safetensors",
        ),
        upstream_repo="cocktailpeanut/muscriptor-large (镜像自 MuScriptor)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="safetensors",
        relative_subdir="midi/muscriptor-large",
        license_id="CC BY-NC 4.0",
        is_non_commercial=True,
        license_notice="推理代码 MIT，权重 CC BY-NC 4.0：禁止售卖模型权重或打包为商业收费软件/付费服务（详阅 README）。",
        track_role="吉他 / 贝斯 / 其他轨最佳（兼全曲兜底）",
        usage_hint="建议 ≥10GB 显存开启 BF16/FP16（约 4.8 GB 显存）；负责吉他/贝斯/其他轨高精扒谱。",
        companion_files=(
            (
                "config.json",
                ("https://hf-mirror.com/cocktailpeanut/muscriptor-large/resolve/main/config.json",),
                ("https://huggingface.co/cocktailpeanut/muscriptor-large/resolve/main/config.json",),
                MUSCRIPTOR_CONFIG_JSONS["muscriptor_large"],
            ),
        ),
    ),
    "beat_this": ModelSpec(
        model_id="beat_this",
        short_name="Beat This! final0",
        display_name="节拍与小节线对齐引擎 (Beat This! final0)",
        role_summary="为 MuScriptor 与导出 MIDI 探测真实动态 BPM、拍号与小节线；未下载或离线时自动安全跳过不卡死。",
        filename="beat_this-final0.ckpt",
        yaml_filename="",
        registration_name="Beat This final0",
        size_bytes=81_058_141,
        min_size_bytes=70_000_000,
        metrics_badge="拍速/小节线 · 可选辅助",
        cn_urls=(
            "https://hf-mirror.com/MuScriptor/assets/resolve/main/beat_this-final0.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/MuScriptor/assets/resolve/main/beat_this-final0.ckpt",
        ),
        upstream_repo="MuScriptor/assets (CPJKU/beat_this)",
        default_overlap=1,
        category=CATEGORY_MIDI,
        model_format="ckpt",
        relative_subdir="midi",
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（来源 MuScriptor/assets，本地未准备时自动回退至恒定拍速导出，永不阻塞）。",
        track_role="节拍 / 小节线对齐",
        usage_hint="避免国内网络直连境外 JKU 网盘超时；下载后即可为转写 MIDI 自动写入精准 Tempo Map。",
    ),
    # ==================== III. 跨平台 MIDI 专业音源 (SoundFont) ====================
    "musescore_general_sf3": ModelSpec(
        model_id="musescore_general_sf3",
        short_name="MuseScore General (38M)",
        display_name="轻量极速全乐器音源 (MuseScore General · 38 MB)",
        role_summary="全曲风通用（完整 128 种标准乐器 + 鼓组），体积极小、秒开即听。适合快速核对旋律/和弦音高，或轻薄本/低内存环境流畅使用；追求更饱满真实的音色时建议升级至 SGM 或 Orpheus。",
        filename="MuseScore_General.sf3",
        yaml_filename="",
        registration_name="MuseScore General SF3",
        size_bytes=39_900_972,
        min_size_bytes=30_000_000,
        metrics_badge="轻量极速 · 38 MB",
        cn_urls=(
            "https://hf-mirror.com/MuScriptor/assets/resolve/main/MuseScore_General.sf3",
            "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3",
        ),
        global_urls=(
            "https://huggingface.co/MuScriptor/assets/resolve/main/MuseScore_General.sf3",
            "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3",
        ),
        upstream_repo="MuseScore / MuScriptor/assets (MIT)",
        default_overlap=1,
        category=CATEGORY_SOUNDFONT,
        model_format="soundfont",
        relative_subdir="soundfonts",
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（MuseScore General，可自由分发与商用创作）。",
        track_role="怎么选：想秒装秒听、只需快速核对音高与节奏（或低内存设备）选它",
        usage_hint="全曲风轻量入门档；下载后编曲台自动启用，也支持直接拖入任意本地 .sf2 / .sf3 音色库。",
    ),
    "sgm_yamaha_grand_sf2": ModelSpec(
        model_id="sgm_yamaha_grand_sf2",
        short_name="SGM Yamaha Grand (528M)",
        display_name="全曲风高音质均衡音源 (SGM Yamaha Grand · 528 MB)",
        role_summary="大多数音乐创作者的一步到位首选。完整覆盖 128 种 GM 乐器与鼓组，内置高品质雅马哈音乐会大钢琴与升级吉他/贝斯，流行、摇滚、ACG、电子与交响乐都饱满自然，且加载流畅不挑内存。",
        filename="SGM-v2.01-YamahaGrand-Guit-Bass-v2.7.sf2",
        yaml_filename="",
        registration_name="SGM v2.01 YamahaGrand SF2",
        size_bytes=553_961_000,
        min_size_bytes=450_000_000,
        metrics_badge="全曲风主力推荐 · 528 MB",
        cn_urls=(
            "https://hf-mirror.com/datasets/projectlosangeles/soundfonts4u/resolve/main/SGM-v2.01-YamahaGrand-Guit-Bass-v2.7.sf2",
        ),
        global_urls=(
            "https://huggingface.co/datasets/projectlosangeles/soundfonts4u/resolve/main/SGM-v2.01-YamahaGrand-Guit-Bass-v2.7.sf2",
        ),
        upstream_repo="SGM-V2.01 / SoundFonts4U (CC-BY)",
        default_overlap=1,
        category=CATEGORY_SOUNDFONT,
        model_format="soundfont",
        relative_subdir="soundfonts",
        license_id="CC-BY",
        is_non_commercial=False,
        license_notice="社区免费共享 GM 音源（基于 SGM-V2.01 + SoundFonts4U 整合），支持国内 hf-mirror 高速直下。",
        track_role="怎么选：只想装一个音源通吃流行/摇滚/钢琴/ACG/交响，追求音质与流畅度平衡选它",
        usage_hint="日常编曲与试听的综合主力推荐；下载后编曲台自动优先加载，可随时在顶部一键切换。",
    ),
    "orpheus_hd_sf2": ModelSpec(
        model_id="orpheus_hd_sf2",
        short_name="Orpheus 旗舰 (1.2G)",
        display_name="超高清写实旗舰音源 (Orpheus · 1.2 GB)",
        role_summary="面向追求极致听感与原声细节的创作者。同样完整支持全曲风 128 种乐器与鼓组，采样规格最高，交响弦乐群、管乐、钢琴与原声乐器的厚度与层次感最接近真实乐团（建议 16 GB 以上内存）。",
        filename="Orpheus_18.06.2020.sf2",
        yaml_filename="",
        registration_name="Orpheus HD SF2",
        size_bytes=1_288_280_000,
        min_size_bytes=1_100_000_000,
        metrics_badge="超高清写实旗舰 · 1.2 GB",
        cn_urls=(
            "https://hf-mirror.com/datasets/projectlosangeles/soundfonts4u/resolve/main/Orpheus_18.06.2020.sf2",
        ),
        global_urls=(
            "https://huggingface.co/datasets/projectlosangeles/soundfonts4u/resolve/main/Orpheus_18.06.2020.sf2",
        ),
        upstream_repo="Orpheus SoundFont / SoundFonts4U",
        default_overlap=1,
        category=CATEGORY_SOUNDFONT,
        model_format="soundfont",
        relative_subdir="soundfonts",
        license_id="Free (Community)",
        is_non_commercial=False,
        license_notice="社区免费共享超高清 GM 音源（由用户按需从 hf-mirror / HuggingFace 自行下载）。",
        track_role="怎么选：常听交响/影视配乐、追求最高原声写实度且电脑内存 ≥16 GB 选它",
        usage_hint="体积约 1.2 GB，首次打开试听台载入需数秒；下载后可在顶部音源栏与 SGM / MuseScore 自由切换。",
    ),
}

SEPARATION_MODEL_ORDER: Tuple[str, ...] = (
    "subroformer_base",
    "leap_xe",
    "sw_fixed",
    "karaoke_anvuew",
    "bowed_strings",
    "wind_mega53",
)
OTHER_REFINE_MODEL_IDS: Tuple[str, ...] = ("bowed_strings", "wind_mega53")
OTHER_REFINE_SUPPORTED_MODES: Tuple[str, ...] = ("six_stem_hybrid", "six_stem_direct", "full_flagship")
MIDI_MODEL_ORDER: Tuple[str, ...] = (
    "transkun_v2",
    "adtof_drums",
    *DETTATO_STAGES,
    "game_small",
    "game_medium",
    "game_large",
    "muscriptor_small",
    "muscriptor_medium",
    "muscriptor_large",
    "beat_this",
)
SOUNDFONT_MODEL_ORDER: Tuple[str, ...] = (
    "musescore_general_sf3",
    "sgm_yamaha_grand_sf2",
    "orpheus_hd_sf2",
)
# 保持既有 MODEL_ORDER 与 ALL_MODEL_ORDER 向后兼容（仅分离 + 转谱模型）
MODEL_ORDER: Tuple[str, ...] = SEPARATION_MODEL_ORDER
ALL_MODEL_ORDER: Tuple[str, ...] = SEPARATION_MODEL_ORDER + MIDI_MODEL_ORDER
ALL_ASSET_ORDER: Tuple[str, ...] = ALL_MODEL_ORDER + SOUNDFONT_MODEL_ORDER

# 下载馆卡片分组（同模型多档位尺寸合并为单卡片内部切换）
SEPARATION_CARD_GROUPS: Tuple[ModelCardGroup, ...] = (
    ModelCardGroup(
        group_id="leap_xe",
        title="人声与伴奏分离模型",
        category=CATEGORY_SEPARATION,
        variant_ids=("subroformer_base", "leap_xe"),
        variant_labels=(("subroformer_base", "SubRoformer"), ("leap_xe", "Leap Xe")),
        default_variant_id="subroformer_base",
    ),
    ModelCardGroup(
        group_id="sw_fixed",
        title="六轨全乐器分离模型 (SW-Fixed)",
        category=CATEGORY_SEPARATION,
        variant_ids=("sw_fixed",),
        default_variant_id="sw_fixed",
    ),
    ModelCardGroup(
        group_id="karaoke_anvuew",
        title="主唱与和声分离模型 (Karaoke Anvuew)",
        category=CATEGORY_SEPARATION,
        variant_ids=("karaoke_anvuew",),
        default_variant_id="karaoke_anvuew",
    ),
    ModelCardGroup(
        group_id="bowed_strings",
        title="弓弦乐专精分离模型 (Bowed Strings V2)",
        category=CATEGORY_SEPARATION,
        variant_ids=("bowed_strings",),
        default_variant_id="bowed_strings",
    ),
    ModelCardGroup(
        group_id="wind_mega53",
        title="管乐总轨分离模型 (Wind Mega-53)",
        category=CATEGORY_SEPARATION,
        variant_ids=("wind_mega53",),
        default_variant_id="wind_mega53",
    ),
)

MIDI_CARD_GROUPS: Tuple[ModelCardGroup, ...] = (
    *(ModelCardGroup(mid, MODEL_SPECS[mid].display_name, CATEGORY_MIDI, (mid,), default_variant_id=mid)
      for mid in ("dettato_evidence", "dettato_grouper")),
    ModelCardGroup(
        group_id="transkun_v2",
        title="钢琴专精转 MIDI 模型 (Transkun V2)",
        category=CATEGORY_MIDI,
        variant_ids=("transkun_v2",),
        default_variant_id="transkun_v2",
    ),
    ModelCardGroup(
        group_id="dettato_notes",
        title="合谱补音 · Dettato Notes",
        category=CATEGORY_MIDI,
        variant_ids=("dettato_notes",),
        default_variant_id="dettato_notes",
    ),
    ModelCardGroup(
        group_id="dettato_drums",
        title="打击乐增强 · Dettato Drums",
        category=CATEGORY_MIDI,
        variant_ids=("dettato_drums",),
        default_variant_id="dettato_drums",
    ),
    ModelCardGroup(
        group_id="adtof_drums",
        title="鼓组专精转 MIDI 模型 (ADTOF Frame_RNN ONNX)",
        category=CATEGORY_MIDI,
        variant_ids=("adtof_drums",),
        default_variant_id="adtof_drums",
    ),
    ModelCardGroup(
        group_id="game_group",
        title="人声专精转 MIDI 模型 (OpenVPI GAME v1.0.3 ONNX)",
        category=CATEGORY_MIDI,
        variant_ids=("game_small", "game_medium", "game_large"),
        variant_labels=(
            ("game_small", "Small · 43.6M（显存最小）"),
            ("game_medium", "Medium · 171M（均衡开销）"),
            ("game_large", "Large · 345M（效果最好）"),
        ),
        default_variant_id="game_medium",
    ),
    ModelCardGroup(
        group_id="muscriptor_group",
        title="吉他 / 贝斯 / 多乐器转 MIDI 模型 (MuScriptor)",
        category=CATEGORY_MIDI,
        variant_ids=("muscriptor_small", "muscriptor_medium", "muscriptor_large"),
        variant_labels=(
            ("muscriptor_small", "Small · 393M（显存最小）"),
            ("muscriptor_medium", "Medium · 1.14G（均衡开销）"),
            ("muscriptor_large", "Large · 5.09G（效果最好）"),
        ),
        default_variant_id="muscriptor_medium",
    ),
    ModelCardGroup(
        group_id="beat_this",
        title="节拍与小节线对齐引擎 (Beat This! final0)",
        category=CATEGORY_MIDI,
        variant_ids=("beat_this",),
        default_variant_id="beat_this",
    ),
)

SOUNDFONT_CARD_GROUPS: Tuple[ModelCardGroup, ...] = (
    ModelCardGroup(
        group_id="soundfont_group",
        title="跨平台 MIDI 专业音源库 (全曲风通用 · 三档精选)",
        category=CATEGORY_SOUNDFONT,
        variant_ids=(
            "musescore_general_sf3",
            "sgm_yamaha_grand_sf2",
            "orpheus_hd_sf2",
        ),
        variant_labels=(
            ("musescore_general_sf3", "MuseScore General · 38M（轻量极速 · 核对音高/低内存）"),
            ("sgm_yamaha_grand_sf2", "SGM Yamaha Grand · 528M（全曲风均衡推荐 · 日常主力）"),
            ("orpheus_hd_sf2", "Orpheus · 1.2G（超高清写实 · 交响/原声旗舰）"),
        ),
        default_variant_id="musescore_general_sf3",
    ),
)

ALL_CARD_GROUPS: Tuple[ModelCardGroup, ...] = (
    SEPARATION_CARD_GROUPS + MIDI_CARD_GROUPS + SOUNDFONT_CARD_GROUPS
)

_PREFERRED_VARIANTS_FILE = ".preferred_variants.json"
_PREFERRED_VARIANTS_LOCK = threading.Lock()
_REGISTER_MODELS_LOCK = threading.Lock()

_GROUP_AUTO_FALLBACK_ORDER: Dict[str, Tuple[str, ...]] = {
    "game_group": ("game_large", "game_medium", "game_small"),
    "muscriptor_group": ("muscriptor_medium", "muscriptor_small", "muscriptor_large"),
    "soundfont_group": ("sgm_yamaha_grand_sf2", "orpheus_hd_sf2", "musescore_general_sf3"),
}


def find_group_for_model(model_id: str) -> Optional[ModelCardGroup]:
    """根据模型 ID 查找所属的卡片分组。"""
    for grp in ALL_CARD_GROUPS:
        if model_id in grp.variant_ids:
            return grp
    return None


def load_preferred_variants(models_dir: str | Path) -> Dict[str, str]:
    """读取用户为多尺寸模型族指定的工作默认变体映射（按 models_dir 隔离保存）。"""
    pref_path = Path(models_dir) / _PREFERRED_VARIANTS_FILE
    if not pref_path.is_file():
        return {}
    try:
        raw = json.loads(pref_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {
            str(k): str(v)
            for k, v in raw.items()
            if isinstance(k, str) and isinstance(v, str) and v in MODEL_SPECS
        }
    except Exception:
        return {}


def save_preferred_variant(
    models_dir: str | Path,
    group_id: str,
    model_id: Optional[str],
) -> Dict[str, str]:
    """持久化设置或清除指定模型族的工作默认变体。"""
    root = Path(models_dir)
    with _PREFERRED_VARIANTS_LOCK:
        root.mkdir(parents=True, exist_ok=True)
        prefs = load_preferred_variants(root)
        if model_id is None:
            prefs.pop(group_id, None)
        else:
            if model_id not in MODEL_SPECS:
                raise KeyError(f"未知模型 ID: {model_id}")
            prefs[group_id] = model_id
        pref_path = root / _PREFERRED_VARIANTS_FILE
        tmp_path = root / f"{_PREFERRED_VARIANTS_FILE}.{threading.get_ident()}.tmp"
        try:
            tmp_path.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, pref_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return prefs


def resolve_effective_default_variant(
    models_dir: str | Path,
    group: ModelCardGroup,
    *,
    statuses: Optional[Dict[str, ModelStatus]] = None,
) -> Optional[str]:
    """返回多尺寸模型族当前实际生效的工作默认变体（优先用户指定且已就绪项，否则按默认优先级回退）。"""
    if len(group.variant_ids) <= 1:
        return None
    st_map = statuses or {vid: get_model_status(vid, models_dir) for vid in group.variant_ids}
    prefs = load_preferred_variants(models_dir)
    pref_id = prefs.get(group.group_id)
    if pref_id in group.variant_ids and st_map.get(pref_id) is not None and st_map[pref_id].is_ready:
        return pref_id

    fallback_order = _GROUP_AUTO_FALLBACK_ORDER.get(group.group_id, group.variant_ids)
    for vid in fallback_order:
        if vid in group.variant_ids and st_map.get(vid) is not None and st_map[vid].is_ready:
            return vid
    for vid in group.variant_ids:
        if st_map.get(vid) is not None and st_map[vid].is_ready:
            return vid
    return None


# 五种分层工作流模式（界面文案直白易懂，技术详情收纳于进阶设置）
WORKFLOW_MODES: Dict[str, WorkflowModeSpec] = {
    "vocal_inst": WorkflowModeSpec(
        mode_id="vocal_inst",
        title="人声与伴奏",
        subtitle="想跟着伴奏唱，或只听歌手的声音？选这个，速度也快。",
        badge="2 轨",
        description="将混合歌曲拆分为人声干声与纯伴奏，适合翻唱消音、提取清唱或后续精修。",
        required_models=("leap_xe",),
    ),
    "six_stem_direct": WorkflowModeSpec(
        mode_id="six_stem_direct",
        title="六轨全乐器分离（单模型快速）",
        subtitle="拆出人声、钢琴、鼓、吉他、贝斯及其他",
        badge="6 轨 · 快速",
        description="单次推理同时拆出 6 条音轨，耗时更短；如需更干净的人声可在进阶设置切回高质量混合。",
        required_models=("sw_fixed",),
        supports_accompaniment_merge=True,
    ),
    "six_stem_hybrid": WorkflowModeSpec(
        mode_id="six_stem_hybrid",
        title="乐器分轨",
        subtitle="想单听吉他或跟着鼓练习？把人声、钢琴、吉他、贝斯、鼓和其他伴奏分开。",
        badge="6 轨 · 推荐",
        description="兼顾人声纯净度与全乐器分离度，拆出后可直接转写各乐器 MIDI 乐谱。",
        required_models=("leap_xe", "sw_fixed"),
        supports_hybrid_strategy=True,
    ),
    "lead_backing": WorkflowModeSpec(
        mode_id="lead_backing",
        title="主唱与和声",
        subtitle="想学副歌的和声？把主唱和伴唱分开，逐句跟唱。",
        badge="和声练习",
        description="从歌曲中分离出主唱干声、和声与伴奏；若原文件已是纯人声，可在进阶设置勾选跳过伴奏提取。",
        required_models=("leap_xe", "karaoke_anvuew"),
        supports_pure_vocal_skip=True,
    ),
    "full_flagship": WorkflowModeSpec(
        mode_id="full_flagship",
        title="人声和乐器全拆",
        subtitle="想同时拿到主唱、和声和乐器分轨？选这个，处理时间更长。",
        badge="9 轨",
        description="完整输出主唱、和声、总人声、伴奏及 5 种乐器分轨，适合深度扒谱与再编曲。",
        required_models=("leap_xe", "sw_fixed", "karaoke_anvuew"),
        supports_hybrid_strategy=True,
    ),
}

WORKFLOW_ORDER: Tuple[str, ...] = (
    "vocal_inst",
    "six_stem_direct",
    "six_stem_hybrid",
    "lead_backing",
    "full_flagship",
)


# 转 MIDI 目标乐器配置表（简洁面向音乐创作者；底层引擎名收于 engine_label 供进阶提示）
STEM_SCORE_PROFILES = ("auto", "fusion")
SONG_PROFILES = ("auto", "dettato", "fusion")
MIDI_TARGET_PROFILES: Dict[str, MidiTargetSpec] = {
    "auto": MidiTargetSpec(
        target_id="auto",
        title="分轨转谱",
        subtitle="先把歌声和乐器拆开听，再分别记谱。想弄清钢琴和吉他各弹了什么，或想单独试听每件乐器，选这个。",
        engine_label="自动分轨 + 多专精引擎（Transkun / Dettato / GAME / MuScriptor）",
        recommended_models=("leap_xe", "sw_fixed", "transkun_v2", "adtof_drums", "dettato_drums", "dettato_notes", "game_medium", "muscriptor_medium"),
    ),
    "fusion": MidiTargetSpec(
        target_id="fusion", title="联合转谱",
        subtitle="分轨和速写效果都不理想时，可以试试联合转谱。两种流程都会运行，用整曲速写复核分轨总谱，耗时更长。",
        engine_label="分轨专精 + Dettato 整曲复核",
        recommended_models=("leap_xe", "sw_fixed", "transkun_v2", "adtof_drums", *DETTATO_STAGES, "game_medium", "muscriptor_medium"),
    ),
    "dettato": MidiTargetSpec(
        target_id="dettato", title="整曲速写",
        subtitle="想快点记下旋律和节奏？速写直接听原曲，省去分轨时间。有些轻音和尾音在分轨时会变弱，直接听有机会记得更全。只出多轨 MIDI，有时会把音符分给别的乐器。",
        engine_label="Dettato", recommended_models=DETTATO_STAGES,
    ),
    "piano": MidiTargetSpec(
        target_id="piano",
        title="钢琴单轨扒谱",
        subtitle="适合纯钢琴独奏或钢琴分轨，保留左右手和弦、力度与踏板（开箱即用）",
        engine_label="Transkun V2（钢琴专精 · 内置）",
        recommended_models=("transkun_v2",),
    ),
    "drums": MidiTargetSpec(
        target_id="drums",
        title="鼓组单轨扒谱",
        subtitle="识别底鼓、军鼓、通鼓、踩镲与吊镲节奏并写入标准鼓组轨道",
        engine_label="ADTOF + Dettato（鼓组与定音鼓）",
        recommended_models=("adtof_drums", "dettato_drums"),
    ),
    "vocals": MidiTargetSpec(
        target_id="vocals",
        title="人声主旋律扒谱",
        subtitle="提取演唱音高与节拍切分，支持中文、粤语、日语与英语人声",
        engine_label="GAME + Dettato（独唱与合唱）",
        recommended_models=("game_large", "game_medium", "game_small", "dettato_notes"),
    ),
    "guitar": MidiTargetSpec(
        target_id="guitar",
        title="吉他单轨扒谱",
        subtitle="识别木吉他分解/扫弦与电吉他旋律和弦",
        engine_label="MuScriptor（吉他模式）",
        recommended_models=("muscriptor_medium", "muscriptor_small", "muscriptor_large"),
    ),
    "bass": MidiTargetSpec(
        target_id="bass",
        title="贝斯单轨扒谱",
        subtitle="专注低频根音与贝斯律动线识别",
        engine_label="MuScriptor（贝斯模式）",
        recommended_models=("muscriptor_medium", "muscriptor_small", "muscriptor_large"),
    ),
    "strings": MidiTargetSpec(
        target_id="strings",
        title="弓弦乐单轨扒谱",
        subtitle="锁定小/中/大/低音提琴与弦乐合奏音色，适合交响弦乐与流行弦乐铺底",
        engine_label="MuScriptor（弓弦乐组）",
        recommended_models=("muscriptor_medium", "muscriptor_small", "muscriptor_large"),
    ),
    "wind": MidiTargetSpec(
        target_id="wind",
        title="管乐单轨扒谱",
        subtitle="锁定铜管（小号/长号/圆号/大号）与木管（长笛/萨克斯/单簧管/双簧管/巴松）",
        engine_label="MuScriptor（铜管+木管组）",
        recommended_models=("muscriptor_medium", "muscriptor_small", "muscriptor_large"),
    ),
    "other": MidiTargetSpec(
        target_id="other",
        title="合成器 / 杂项伴奏扒谱",
        subtitle="适合合成器、风琴、竖琴、管弦打击乐或未细拆的其他伴奏轨道",
        engine_label="MuScriptor（合成器/杂项多轨）",
        recommended_models=("muscriptor_medium", "muscriptor_small", "muscriptor_large"),
    ),
}

MIDI_DIRECT_TARGET_ORDER: Tuple[str, ...] = ("auto", "piano", "drums", "vocals", "guitar", "bass", "strings", "wind")
MIDI_STEM_EXPORT_ORDER: Tuple[str, ...] = ("vocals", "piano", "drums", "guitar", "bass", "strings", "wind", "other")


def get_model_target_dir(spec: ModelSpec, models_dir: str | Path) -> Path:
    """解析模型权重文件实际存放的目标目录。"""
    root = Path(models_dir)
    if spec.relative_subdir:
        return root / spec.relative_subdir
    return root


def get_model_file_path(spec: ModelSpec, models_dir: str | Path) -> Path:
    """解析模型主权重文件（或 ZIP 归档下载解压目标目录/文件）路径。"""
    if spec.model_format == "builtin_pt":
        override = get_model_target_dir(spec, models_dir) / spec.filename
        if override.is_file():
            return override
        if spec.bundled_package_file is not None:
            try:
                from importlib.resources import files

                pkg_name, rel_path = spec.bundled_package_file
                candidate = Path(str(files(pkg_name).joinpath(rel_path)))
                if candidate.is_file():
                    return candidate
            except Exception:
                pass
        return override
    if spec.model_format == "zip_onnx":
        return get_model_target_dir(spec, models_dir)
    return get_model_target_dir(spec, models_dir) / spec.filename


def validate_ckpt_file(path: str | Path, min_size_bytes: int = 1, require_zip: bool = True) -> Tuple[bool, str]:
    """校验模型权重文件是否存在、体积达标且具备合法 PyTorch/ZIP 容器结构。"""
    target = Path(path)
    if not target.is_file():
        return False, "文件不存在"

    try:
        size = target.stat().st_size
    except OSError as exc:
        return False, f"无法读取文件大小: {exc}"

    if size < min_size_bytes:
        return False, f"文件过小 ({size:,} 字节，预期至少 {min_size_bytes:,} 字节)，可能下载不完整"

    if require_zip:
        try:
            with zipfile.ZipFile(target, "r") as archive:
                if not archive.namelist():
                    return False, "模型压缩包内部条目为空"
        except Exception as exc:
            return False, f"权重文件结构损坏: {exc}"

    return True, "校验通过"


def validate_safetensors_file(path: str | Path, min_size_bytes: int = 1) -> Tuple[bool, str]:
    """快速 O(1) 校验 .safetensors 文件体积与 8 字节 JSON 张量索引头结构。"""
    target = Path(path)
    if not target.is_file():
        return False, "文件不存在"

    try:
        size = target.stat().st_size
    except OSError as exc:
        return False, f"无法读取文件大小: {exc}"

    if size < min_size_bytes:
        return False, f"文件过小 ({size:,} 字节，预期至少 {min_size_bytes:,} 字节)，可能下载不完整"

    if size < 16:
        return False, "safetensors 文件头不完整"

    try:
        with open(target, "rb") as fh:
            raw_len = fh.read(8)
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 100_000_000 or 8 + header_len > size:
                return False, "safetensors 头部长度异常，文件可能已损坏"
            header_json = fh.read(header_len)
            parsed = json.loads(header_json.decode("utf-8"))
            if not isinstance(parsed, dict) or not parsed:
                return False, "safetensors 张量索引为空"
    except Exception as exc:
        return False, f"safetensors 校验失败: {exc}"

    return True, "校验通过"


def inspect_muscriptor_safetensors_variant(path: str | Path) -> Optional[str]:
    """根据 MuScriptor safetensors 权重头部隐藏维度与层数自动识别 small / medium / large 档位。"""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        size = target.stat().st_size
        with open(target, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            if 2 <= header_len <= 20_000_000 and 8 + header_len <= size:
                meta = json.loads(fh.read(header_len).decode("utf-8"))
                out_norm = meta.get("out_norm.weight") or {}
                shape = out_norm.get("shape")
                if isinstance(shape, list) and len(shape) == 1:
                    dim = int(shape[0])
                    if dim == 768:
                        return "muscriptor_small"
                    if dim == 1024:
                        return "muscriptor_medium"
                    if dim == 1536:
                        return "muscriptor_large"
    except Exception:
        pass

    # 头部未命中时退回文件体积区间判断
    try:
        size = target.stat().st_size
        if 350_000_000 <= size <= 600_000_000:
            return "muscriptor_small"
        if 1_000_000_000 <= size <= 1_800_000_000:
            return "muscriptor_medium"
        if size >= 4_500_000_000:
            return "muscriptor_large"
    except OSError:
        pass
    return None


def validate_soundfont_file(path: str | Path, min_size_bytes: int = 1024) -> Tuple[bool, str]:
    """快速 O(1) 校验 .sf2 / .sf3 / .dls 音源文件的体积与 RIFF 容器魔数头。"""
    target = Path(path)
    if not target.is_file():
        return False, "音源文件不存在"

    try:
        size = target.stat().st_size
    except OSError as exc:
        return False, f"无法读取音源文件大小: {exc}"

    if size < min_size_bytes:
        return False, f"文件过小 ({size:,} 字节，预期至少 {min_size_bytes:,} 字节)，可能下载不完整"

    try:
        with open(target, "rb") as fh:
            header = fh.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] not in (b"sfbk", b"DLS "):
            return False, "不是有效的 SoundFont (SF2/SF3) 或 DLS RIFF 容器"
    except Exception as exc:
        return False, f"音源文件头校验失败: {exc}"

    return True, "校验通过"


def discover_soundfonts(models_dir: str | Path) -> List[Dict[str, object]]:
    """扫描 models/soundfonts 目录下的所有有效 SoundFont 文件（内置推荐优先排序）。"""
    sf_dir = Path(models_dir) / "soundfonts"
    if not sf_dir.is_dir():
        return []

    builtin_by_name = {
        MODEL_SPECS[mid].filename.lower(): MODEL_SPECS[mid]
        for mid in SOUNDFONT_MODEL_ORDER
    }
    preferred_sf_id = load_preferred_variants(models_dir).get("soundfont_group")
    found: List[Dict[str, object]] = []
    for entry in sorted(sf_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in (".sf3", ".sf2", ".dls"):
            continue
        ok, _ = validate_soundfont_file(entry, min_size_bytes=4096)
        if not ok:
            continue
        spec = builtin_by_name.get(entry.name.lower())
        size_bytes = entry.stat().st_size
        priority = 0
        if spec is not None:
            if preferred_sf_id and spec.model_id == preferred_sf_id:
                priority = -1
            else:
                _sf_prio = {
                    "orpheus_hd_sf2": 0,
                    "sgm_yamaha_grand_sf2": 0,
                    "musescore_general_sf3": 1,
                }
                priority = _sf_prio.get(spec.model_id, 2)
        else:
            priority = 3
        found.append(
            {
                "id": spec.model_id if spec else f"custom:{entry.name}",
                "filename": entry.name,
                "label": spec.short_name if spec else entry.stem,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "path": str(entry),
                "is_builtin": spec is not None,
                "is_default": bool(spec is not None and preferred_sf_id and spec.model_id == preferred_sf_id),
                "_priority": priority,
            }
        )
    found.sort(key=lambda item: (int(item["_priority"]), str(item["filename"]).lower()))
    for item in found:
        item.pop("_priority", None)
    return found


def validate_onnx_file(
    path: str | Path,
    min_size_bytes: int = 1,
    *,
    verify_session: bool = False,
) -> Tuple[bool, str]:
    """校验 ONNX 文件是否存在、体积达标，必要时通过 onnxruntime 加载图结构。"""
    target = Path(path)
    if not target.is_file():
        return False, "文件不存在"

    try:
        size = target.stat().st_size
    except OSError as exc:
        return False, f"无法读取文件大小: {exc}"

    if size < min_size_bytes:
        return False, f"文件过小 ({size:,} 字节，预期至少 {min_size_bytes:,} 字节)，可能下载不完整"

    if verify_session:
        try:
            import onnxruntime as ort

            ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        except Exception as exc:
            return False, f"ONNX 模型加载校验失败: {exc}"

    return True, "校验通过"


def validate_zip_onnx_dir(
    target_dir: str | Path,
    required_files: Tuple[str, ...],
    min_total_bytes: int = 1,
    *,
    verify_sessions: bool = False,
) -> Tuple[bool, int, str]:
    """校验解压后的 ONNX 套件目录（如 OpenVPI GAME v1.0.3）是否完整。"""
    folder = Path(target_dir)
    if not folder.is_dir():
        return False, 0, "尚未解压模型套件"

    total_size = 0
    missing: List[str] = []
    for rel in required_files:
        fp = folder / rel
        if not fp.is_file() or fp.stat().st_size <= 0:
            missing.append(rel)
        else:
            total_size += fp.stat().st_size

    if missing:
        return False, total_size, f"缺少组件: {', '.join(missing)}"

    cfg_path = folder / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict) or "samplerate" not in cfg:
                return False, total_size, "config.json 内容无效"
        except Exception as exc:
            return False, total_size, f"config.json 解析失败: {exc}"

    if total_size < min_total_bytes:
        return False, total_size, f"解压文件总体积过小 ({total_size:,} 字节)"

    if verify_sessions:
        try:
            import onnxruntime as ort

            for rel in required_files:
                if rel.endswith(".onnx"):
                    ort.InferenceSession(str(folder / rel), providers=["CPUExecutionProvider"])
        except Exception as exc:
            return False, total_size, f"ONNX 组件校验失败: {exc}"

    return True, total_size, "校验通过"


def get_model_status(model_id: str, models_dir: str | Path) -> ModelStatus:
    """检查指定模型（分离或转 MIDI）在本地 models 目录或内置包中的完整就绪情况。"""
    spec = MODEL_SPECS[model_id]
    root = Path(models_dir)
    target_dir = get_model_target_dir(spec, root)
    ckpt_path = get_model_file_path(spec, root)
    yaml_path = root / spec.yaml_filename if spec.yaml_filename else target_dir / "config.json"

    if spec.model_format == "builtin_pt":
        ckpt_exists = ckpt_path.is_file()
        ckpt_size = ckpt_path.stat().st_size if ckpt_exists else 0
        if not ckpt_exists:
            return ModelStatus(
                spec=spec,
                ckpt_exists=False,
                ckpt_valid=False,
                yaml_exists=False,
                ckpt_size=0,
                reason="未检测到 transkun 内置权重 2.0.pt",
                ckpt_path=ckpt_path,
                yaml_path=yaml_path,
            )
        valid, reason = validate_ckpt_file(ckpt_path, min_size_bytes=spec.min_size_bytes, require_zip=True)
        return ModelStatus(
            spec=spec,
            ckpt_exists=True,
            ckpt_valid=valid,
            yaml_exists=True,
            ckpt_size=ckpt_size,
            reason="已就绪（随包内置）" if valid else reason,
            ckpt_path=ckpt_path,
            yaml_path=yaml_path,
        )

    if spec.model_format == "zip_onnx":
        ok, total_size, reason = validate_zip_onnx_dir(
            ckpt_path,
            spec.required_archive_files,
            min_total_bytes=spec.min_size_bytes,
            verify_sessions=False,
        )
        cfg_exists = (ckpt_path / "config.json").is_file()
        return ModelStatus(
            spec=spec,
            ckpt_exists=ckpt_path.is_dir() and total_size > 0,
            ckpt_valid=ok,
            yaml_exists=cfg_exists,
            ckpt_size=total_size,
            reason="已就绪" if ok else (f"尚未下载模型套件 ({spec.size_mb_text})" if total_size == 0 else reason),
            ckpt_path=ckpt_path,
            yaml_path=ckpt_path / "config.json",
        )

    if spec.model_format == "safetensors":
        ckpt_exists = ckpt_path.is_file()
        ckpt_size = ckpt_path.stat().st_size if ckpt_exists else 0
        if not ckpt_exists:
            return ModelStatus(
                spec=spec,
                ckpt_exists=False,
                ckpt_valid=False,
                yaml_exists=(target_dir / "config.json").is_file(),
                ckpt_size=0,
                reason=f"尚未下载模型文件 ({spec.size_mb_text})",
                ckpt_path=ckpt_path,
                yaml_path=target_dir / "config.json",
            )
        valid, reason = validate_safetensors_file(ckpt_path, min_size_bytes=spec.min_size_bytes)
        cfg_ok = (target_dir / "config.json").is_file()
        if valid and not cfg_ok and spec.companion_files:
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "config.json").write_text(spec.companion_files[0][3], encoding="utf-8")
                cfg_ok = True
            except OSError:
                pass
        return ModelStatus(
            spec=spec,
            ckpt_exists=True,
            ckpt_valid=valid and cfg_ok,
            yaml_exists=cfg_ok,
            ckpt_size=ckpt_size,
            reason="已就绪" if (valid and cfg_ok) else (reason if not valid else "缺少 config.json"),
            ckpt_path=ckpt_path,
            yaml_path=target_dir / "config.json",
        )

    if spec.model_format == "soundfont":
        ckpt_exists = ckpt_path.is_file()
        ckpt_size = ckpt_path.stat().st_size if ckpt_exists else 0
        if not ckpt_exists:
            return ModelStatus(
                spec=spec,
                ckpt_exists=False,
                ckpt_valid=False,
                yaml_exists=True,
                ckpt_size=0,
                reason=f"尚未下载音源 ({spec.size_mb_text})",
                ckpt_path=ckpt_path,
                yaml_path=yaml_path,
            )
        valid, reason = validate_soundfont_file(ckpt_path, min_size_bytes=spec.min_size_bytes)
        return ModelStatus(
            spec=spec,
            ckpt_exists=True,
            ckpt_valid=valid,
            yaml_exists=True,
            ckpt_size=ckpt_size,
            reason="已就绪" if valid else reason,
            ckpt_path=ckpt_path,
            yaml_path=yaml_path,
        )

    if spec.model_format == "onnx":
        ckpt_exists = ckpt_path.is_file()
        ckpt_size = ckpt_path.stat().st_size if ckpt_exists else 0
        if not ckpt_exists:
            return ModelStatus(
                spec=spec,
                ckpt_exists=False,
                ckpt_valid=False,
                yaml_exists=True,
                ckpt_size=0,
                reason=f"尚未下载模型文件 ({spec.size_mb_text})",
                ckpt_path=ckpt_path,
                yaml_path=yaml_path,
            )
        valid, reason = validate_onnx_file(ckpt_path, min_size_bytes=spec.min_size_bytes, verify_session=False)
        return ModelStatus(
            spec=spec,
            ckpt_exists=True,
            ckpt_valid=valid,
            yaml_exists=True,
            ckpt_size=ckpt_size,
            reason="已就绪" if valid else reason,
            ckpt_path=ckpt_path,
            yaml_path=yaml_path,
        )

    # 默认 ckpt（含分离模型与 beat_this）
    ckpt_exists = ckpt_path.is_file()
    yaml_exists = yaml_path.is_file() if spec.requires_yaml else True
    ckpt_size = ckpt_path.stat().st_size if ckpt_exists else 0

    if spec.requires_yaml and not yaml_exists:
        return ModelStatus(
            spec=spec,
            ckpt_exists=ckpt_exists,
            ckpt_valid=False,
            yaml_exists=False,
            ckpt_size=ckpt_size,
            reason=f"缺少配置文件 {spec.yaml_filename}",
            ckpt_path=ckpt_path,
            yaml_path=yaml_path,
        )

    if not ckpt_exists:
        return ModelStatus(
            spec=spec,
            ckpt_exists=False,
            ckpt_valid=False,
            yaml_exists=yaml_exists,
            ckpt_size=0,
            reason=f"尚未下载模型文件 ({spec.size_mb_text})",
            ckpt_path=ckpt_path,
            yaml_path=yaml_path,
        )

    ckpt_valid, reason = validate_ckpt_file(ckpt_path, min_size_bytes=spec.min_size_bytes, require_zip=True)
    return ModelStatus(
        spec=spec,
        ckpt_exists=True,
        ckpt_valid=ckpt_valid,
        yaml_exists=yaml_exists,
        ckpt_size=ckpt_size,
        reason="已就绪" if ckpt_valid else reason,
        ckpt_path=ckpt_path,
        yaml_path=yaml_path,
    )


def get_all_model_statuses(
    models_dir: str | Path,
    *,
    include_midi: bool = False,
    include_soundfonts: bool = False,
) -> Dict[str, ModelStatus]:
    """获取目录内全部内置模型状态字典（默认返回分离模型；按需包含转谱与音源）。"""
    order: Tuple[str, ...] = ALL_MODEL_ORDER if include_midi else MODEL_ORDER
    if include_soundfonts:
        order = order + SOUNDFONT_MODEL_ORDER
    return {mid: get_model_status(mid, models_dir) for mid in order}


def get_all_soundfont_statuses(models_dir: str | Path) -> Dict[str, ModelStatus]:
    """获取全部内置跨平台 MIDI 音源的就绪状态字典。"""
    return {mid: get_model_status(mid, models_dir) for mid in SOUNDFONT_MODEL_ORDER}


def get_all_midi_model_statuses(models_dir: str | Path) -> Dict[str, ModelStatus]:
    """获取全部转 MIDI 乐谱模型的状态字典。"""
    return {mid: get_model_status(mid, models_dir) for mid in MIDI_MODEL_ORDER}


def get_best_available_game_model(
    models_dir: str | Path,
    *,
    vram_gb: Optional[float] = None,
    free_vram_gb: Optional[float] = None,
) -> Optional[ModelStatus]:
    """优先使用工作默认；自动选择时优先使用适合显存预算的已安装版本。"""
    pref_id = load_preferred_variants(models_dir).get("game_group")
    if pref_id in GAME_VRAM_GB:
        st = get_model_status(pref_id, models_dir)
        if st.is_ready:
            return st
    fallback = None
    for mid in ("game_large", "game_medium", "game_small"):
        st = get_model_status(mid, models_dir)
        if not st.is_ready:
            continue
        fallback = st
        if (vram_gb is None or vram_gb >= GAME_RECOMMENDED_VRAM_GB[mid]) and (
            free_vram_gb is None or free_vram_gb >= GAME_VRAM_GB[mid] + GAME_GPU_HEADROOM_GB
        ):
            return st
    return fallback


def get_best_available_muscriptor_model(
    models_dir: str | Path,
    preferred_variant: str = "auto",
    *,
    recommended_variant: Optional[str] = None,
) -> Optional[ModelStatus]:
    """根据显式档位或用户在组件下载页设定的工作默认，返回本地已就绪的 MuScriptor 模型。"""
    pref = (preferred_variant or "auto").lower()
    if pref in MUSCRIPTOR_VRAM_GB:
        # 手选及预设指定的档位同时是上限，缺失时只尝试更小的权重。
        variants = tuple(MUSCRIPTOR_VRAM_GB)
        candidates = tuple(reversed(variants[:variants.index(pref) + 1]))
    else:
        saved_pref = load_preferred_variants(models_dir).get("muscriptor_group")
        if saved_pref in ("muscriptor_small", "muscriptor_medium", "muscriptor_large"):
            st = get_model_status(saved_pref, models_dir)
            if st.is_ready:
                return st
        if recommended_variant in MUSCRIPTOR_VRAM_GB:
            st = get_model_status(f"muscriptor_{recommended_variant}", models_dir)
            if st.is_ready:
                return st
        candidates = ("medium", "small", "large")
    for variant in candidates:
        st = get_model_status(f"muscriptor_{variant}", models_dir)
        if st.is_ready:
            return st
    return None


def vocal_separator_id(models_dir: str | Path, *, for_midi: bool = False) -> str:
    """优先尊重下载馆选择，已安装的旧模型可独立完成作业。"""
    group = find_group_for_model("subroformer_base")
    if for_midi and load_preferred_variants(models_dir).get(group.group_id) not in group.variant_ids:
        if get_model_status("leap_xe", models_dir).is_ready:
            return "leap_xe"
    return resolve_effective_default_variant(models_dir, group) or group.default_variant_id


def get_required_model_ids(
    mode_id: str,
    skip_vocal_extract: bool = False,
    refine_other_stems: bool = False,
    models_dir: str | Path | None = None,
    for_midi: bool = False,
) -> Tuple[str, ...]:
    """根据工作流模式、纯人声开关与 Other 轨细拆开关计算实际需要的分离模型 ID 列表。"""
    if mode_id == "lead_backing" and skip_vocal_extract:
        base: Tuple[str, ...] = ("karaoke_anvuew",)
    else:
        base = WORKFLOW_MODES[mode_id].required_models
    if models_dir is not None and "leap_xe" in base:
        base = tuple(vocal_separator_id(models_dir, for_midi=for_midi) if mid == "leap_xe" else mid for mid in base)
    if refine_other_stems and mode_id in OTHER_REFINE_SUPPORTED_MODES:
        extra = tuple(mid for mid in OTHER_REFINE_MODEL_IDS if mid not in base)
        return base + extra
    return base


def get_missing_models_for_other_refine(models_dir: str | Path) -> List[ModelSpec]:
    """返回开启「Other 细拆为弦乐/管乐/合成器」所缺失的专精分离模型清单。"""
    missing: List[ModelSpec] = []
    for mid in OTHER_REFINE_MODEL_IDS:
        if not get_model_status(mid, models_dir).is_ready:
            missing.append(MODEL_SPECS[mid])
    return missing


def get_missing_models_for_mode(
    mode_id: str,
    models_dir: str | Path,
    skip_vocal_extract: bool = False,
    refine_other_stems: bool = False,
) -> List[ModelSpec]:
    """返回指定分离工作流在当前环境下尚未就绪的模型清单。"""
    required_ids = get_required_model_ids(
        mode_id,
        models_dir=models_dir,
        skip_vocal_extract=skip_vocal_extract,
        refine_other_stems=refine_other_stems,
    )
    missing: List[ModelSpec] = []
    for mid in required_ids:
        status = get_model_status(mid, models_dir)
        if not status.is_ready:
            missing.append(MODEL_SPECS[mid])
    return missing


def get_missing_models_for_midi_targets(
    targets: Tuple[str, ...] | List[str],
    models_dir: str | Path,
    *,
    muscriptor_variant: str = "auto",
    recommended_muscriptor: str = "muscriptor_medium",
    vram_gb: Optional[float] = None,
) -> List[ModelSpec]:
    """检查给定转 MIDI 目标清单缺失的最优专精/通用模型（去重返回）。"""
    missing_ids: List[str] = []
    seen = set()

    def _add(mid: str) -> None:
        if mid not in seen:
            seen.add(mid)
            missing_ids.append(mid)

    roles = {role.lower() for role in targets}
    needs_notes = "vocals" in roles or len(roles - {"drums"}) >= 2
    if needs_notes and not get_model_status("dettato_notes", models_dir).is_ready:
        _add("dettato_notes")

    for target in targets:
        t = target.lower()
        if t == "piano":
            if not get_model_status("transkun_v2", models_dir).is_ready:
                _add("transkun_v2")
        elif t == "drums":
            for drum_id in ("adtof_drums", "dettato_drums"):
                if not get_model_status(drum_id, models_dir).is_ready:
                    _add(drum_id)
        elif t in ("vocals", "lead_vocals", "backing_vocals"):
            if get_best_available_game_model(models_dir) is None:
                _add(recommend_game_model(vram_gb))
        else:
            if get_best_available_muscriptor_model(models_dir, preferred_variant=muscriptor_variant) is None:
                pref_id = (
                    f"muscriptor_{muscriptor_variant}"
                    if muscriptor_variant in ("small", "medium", "large")
                    else recommended_muscriptor
                )
                if pref_id not in MODEL_SPECS:
                    pref_id = "muscriptor_medium"
                _add(pref_id)

    return [MODEL_SPECS[mid] for mid in missing_ids]


def get_missing_models_for_direct_midi(
    target_profile: str,
    models_dir: str | Path,
    *,
    skip_separation: bool = False,
    refine_other_stems: bool = False,
    muscriptor_variant: str = "auto",
    recommended_muscriptor: str = "muscriptor_medium",
    vram_gb: Optional[float] = None,
) -> List[ModelSpec]:
    """校验「一键转 MIDI」模式所需全套模型：
    - 全曲自动模式（默认 skip_separation=False）：需分轨(Leap Xe + SW-Fixed，开启细拆时加 Bowed Strings V2 + Wind Mega-53)
      + 全部各轨最佳 SOTA(Transkun/Dettato/GAME/MuScriptor)；
    - 仅单模型兜底或单乐器单轨模式：仅检查目标对应的 SOTA 模型。
    """
    profile = (target_profile or "auto").lower()
    if profile == "dettato":
        return [MODEL_SPECS[mid] for mid in DETTATO_STAGES if not get_model_status(mid, models_dir).is_ready]
    if profile in STEM_SCORE_PROFILES and not skip_separation:
        missing_specs: List[ModelSpec] = []
        seen = set()
        for spec in get_missing_models_for_mode(
            "six_stem_hybrid",
            models_dir,
            refine_other_stems=refine_other_stems,
        ):
            if spec.model_id not in seen:
                seen.add(spec.model_id)
                missing_specs.append(spec)
        for spec in get_missing_models_for_midi_targets(
            ("piano", "drums", "vocals", "guitar"),
            models_dir,
            muscriptor_variant=muscriptor_variant,
            recommended_muscriptor=recommended_muscriptor,
            vram_gb=vram_gb,
        ):
            if spec.model_id not in seen:
                seen.add(spec.model_id)
                missing_specs.append(spec)
        if profile == "fusion":
            missing_specs.extend(MODEL_SPECS[mid] for mid in DETTATO_STAGES
                                 if mid not in seen and not get_model_status(mid, models_dir).is_ready)
        return missing_specs

    return get_missing_models_for_midi_targets(
        (profile,),
        models_dir,
        muscriptor_variant=muscriptor_variant,
        recommended_muscriptor=recommended_muscriptor,
        vram_gb=vram_gb,
    )


def get_stem_sota_routing_table(
    models_dir: str | Path,
    *,
    muscriptor_variant: str = "auto",
    vram_gb: Optional[float] = None,
    recommended_variant: Optional[str] = None,
) -> List[Tuple[str, str, bool]]:
    """返回各音轨与唯一最佳 SOTA 模型的对应关系及当前本地就绪状态。"""
    transkun_ready = get_model_status("transkun_v2", models_dir).is_ready
    enhanced = get_model_status("dettato_drums", models_dir).is_ready
    notes_ready = get_model_status("dettato_notes", models_dir).is_ready
    game_st = get_best_available_game_model(models_dir, vram_gb=vram_gb)
    mus_st = get_best_available_muscriptor_model(
        models_dir, preferred_variant=muscriptor_variant, recommended_variant=recommended_variant,
    )
    return [
        ("钢琴轨", "Transkun V2", transkun_ready),
        ("鼓组轨", "ADTOF + Dettato", enhanced and get_model_status("adtof_drums", models_dir).is_ready),
        ("人声轨", (game_st.spec.short_name if game_st else "GAME") + " + Dettato", game_st is not None and notes_ready),
        ("吉他/贝斯/其他", mus_st.spec.short_name if mus_st else "MuScriptor", mus_st is not None),
    ]


def auto_register_models(models_dir: str | Path) -> None:
    """将项目所需的分离模型与 YAML 映射写入 audio_separator 的 models.json。"""
    try:
        from importlib.resources import files
    except ImportError:
        return

    try:
        models_json_path = Path(str(files("audio_separator").joinpath("models.json")))
    except Exception:
        return

    if not models_json_path.is_file():
        return

    with _REGISTER_MODELS_LOCK:
        try:
            data = json.loads(models_json_path.read_text(encoding="utf-8"))
        except Exception:
            return

        # `roformer_download_list` 为外部 audio-separator 库约定键名，需保持原样
        download_list = data.setdefault("roformer_download_list", {})
        changed = False

        # 清理早期版本中错误的 BS-Roformer-SW-Fixed 映射，避免名称冲突
        stale_key = "Roformer Model: BS-Roformer-SW-Fixed"
        if stale_key in download_list:
            download_list.pop(stale_key, None)
            changed = True

        root = Path(models_dir)
        for mid in SEPARATION_MODEL_ORDER:
            spec = MODEL_SPECS[mid]
            yaml_exists = (root / spec.yaml_filename).is_file()
            if not yaml_exists:
                continue
            expected_mapping = {spec.filename: spec.yaml_filename}
            if download_list.get(spec.registration_name) != expected_mapping:
                download_list[spec.registration_name] = expected_mapping
                changed = True

        if changed:
            tmp_path = models_json_path.with_name(f"{models_json_path.name}.{threading.get_ident()}.tmp")
            try:
                tmp_path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_path, models_json_path)
            finally:
                tmp_path.unlink(missing_ok=True)


def get_model_capability_profile(model_id: str) -> Dict[str, Any]:
    """返回指定模型的效果指标与硬件/配置需求描述。"""
    return dict(MODEL_CAPABILITY_PROFILES.get(model_id, {}))


def evaluate_model_hardware_fit(model_id: str, hw_info: Optional[Any]) -> Dict[str, Any]:
    """结合本机 HardwareInfo 评估模型运行适配度与推荐设置。"""
    profile = get_model_capability_profile(model_id)
    if hw_info is None:
        return {"fit": "unknown", "advice": "未探测本机硬件（可移除 --no-hw 获取自动适配建议）"}

    spec = MODEL_SPECS[model_id]
    vram_half = float(profile.get("vram_half_gb") or 0.0)
    vram_fp32 = float(profile.get("vram_fp32_gb") or vram_half)
    cpu_ram = float(profile.get("cpu_ram_gb") or 1.0)

    if spec.category == CATEGORY_SOUNDFONT:
        return {
            "fit": "recommended" if model_id == "sgm_yamaha_grand_sf2" else "ok",
            "advice": f"浏览器音频合成运行（预计占用约 {cpu_ram:.1f} GB 内存，建议整机内存 ≥{profile.get('min_ram_gb', 4):.0f} GB）",
        }

    cuda_avail = bool(getattr(hw_info, "cuda_available", False))
    avail_vram = getattr(hw_info, "vram_gb", None)
    rec_prec = str(getattr(hw_info, "recommended_precision", "FP32"))

    if not cuda_avail or avail_vram is None:
        if model_id == "muscriptor_large":
            return {
                "fit": "heavy_cpu",
                "advice": f"当前为 CPU 模式，预计占用约 {cpu_ram:.1f} GB 内存且耗时较长，建议改用 muscriptor_small",
            }
        return {
            "fit": "cpu_ok",
            "advice": f"当前为 CPU 模式可运行（预计系统内存 ≈ {cpu_ram:.1f} GB）",
        }

    need_vram = vram_half if rec_prec in ("BF16", "FP16") else vram_fp32
    if model_id == "muscriptor_large" and avail_vram < MUSCRIPTOR_LARGE_RECOMMENDED_VRAM_GB:
        return {
            "fit": "tight_or_exceed",
            "advice": f"当前显存 {avail_vram:.1f} GB，Large 预计占用 ≈ {need_vram:.1f} GB 显存，推荐改用 muscriptor_medium 或 muscriptor_small",
        }
    if need_vram <= avail_vram * 0.78:
        extra = ""
        if model_id.startswith("muscriptor_"):
            rec_var = f"muscriptor_{getattr(hw_info, 'recommended_muscriptor_variant', 'medium')}"
            if model_id == rec_var:
                extra = "（本机硬件黄金推荐）"
        return {
            "fit": "recommended" if extra else "ok",
            "advice": f"当前 {avail_vram:.1f} GB 显存下以 {rec_prec} 运行预计 ≈ {need_vram:.1f} GB{extra}",
        }
    action = (
        "建议选用较小模型或 CPU"
        if model_id.startswith(("muscriptor_", "game_"))
        else "建议开启省显存分段 512"
    )
    if need_vram <= avail_vram * 0.96:
        return {
            "fit": "tight",
            "advice": f"当前 {avail_vram:.1f} GB 显存接近上限（预计 ≈ {need_vram:.1f} GB），{action}",
        }
    return {
        "fit": "tight_use_low_vram",
        "advice": f"当前 {avail_vram:.1f} GB 显存偏紧（预计 ≈ {need_vram:.1f} GB），{action}",
    }


def resolve_model_target_spec(
    target: str,
    models_dir: str | Path,
    *,
    skip_vocal_extract: bool = False,
    refine_other_stems: bool = False,
    muscriptor_variant: str = "auto",
    recommended_muscriptor: str = "muscriptor_medium",
    vram_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """统一将工作流名或转 MIDI 目标解析为所需与缺失模型 ID 列表。"""
    raw = (target or "").strip().lower()
    if not raw:
        raise ValueError("目标场景不能为空。")

    all_statuses = get_all_model_statuses(models_dir, include_midi=True, include_soundfonts=True)

    def _pack(label: str, req_ids: List[str], miss_ids: List[str]) -> Dict[str, Any]:
        return {
            "target": target,
            "label": label,
            "required_model_ids": req_ids,
            "missing_model_ids": miss_ids,
            "ready": len(miss_ids) == 0,
        }

    # 1. 预定义套装 / 全量分类别名
    if raw in ("recommended_midi", "midi_recommended", "midi_pack"):
        req = list(RECOMMENDED_MIDI_PACK)
        miss = [mid for mid in req if not all_statuses[mid].is_ready]
        return _pack("推荐轻量转 MIDI 套装", req, miss)

    if raw in ("all_separation", "separation", "sep"):
        req = list(SEPARATION_MODEL_ORDER)
        miss = [mid for mid in req if not all_statuses[mid].is_ready]
        return _pack("全部分离模型", req, miss)

    if raw in ("all_midi", "midi"):
        req = list(MIDI_MODEL_ORDER)
        miss = [mid for mid in req if not all_statuses[mid].is_ready]
        return _pack("全部转 MIDI 模型", req, miss)

    if raw in ("soundfont", "soundfonts", "recommended_soundfont"):
        req = ["sgm_yamaha_grand_sf2"]
        any_sf_ready = any(all_statuses[mid].is_ready for mid in SOUNDFONT_MODEL_ORDER)
        miss = [] if (raw == "soundfont" and any_sf_ready) else [mid for mid in req if not all_statuses[mid].is_ready]
        return _pack("主力推荐专业音源 (SGM Yamaha Grand)", req, miss)

    if raw == "all":
        req = list(ALL_ASSET_ORDER)
        miss = [mid for mid in req if not all_statuses[mid].is_ready]
        return _pack("全量分离/扒谱/音源资源", req, miss)

    # 2. 音频分离工作流（支持 `sep:<mode>` 或直接 `<mode>`）
    sep_key = raw[4:] if raw.startswith("sep:") else raw
    if sep_key in WORKFLOW_MODES:
        req_ids = list(
            get_required_model_ids(
                sep_key,
                models_dir=models_dir,
                skip_vocal_extract=skip_vocal_extract,
                refine_other_stems=refine_other_stems,
            )
        )
        miss_specs = get_missing_models_for_mode(
            sep_key,
            models_dir,
            skip_vocal_extract=skip_vocal_extract,
            refine_other_stems=refine_other_stems,
        )
        wf = WORKFLOW_MODES[sep_key]
        label = wf.title + ("（含 Other 弦/管细拆）" if refine_other_stems and sep_key in OTHER_REFINE_SUPPORTED_MODES else "")
        return _pack(label, req_ids, [s.model_id for s in miss_specs])

    # 3. 转 MIDI 乐器目标（支持 `midi:<profile>` 或直接 `<profile>`）
    midi_key = raw[5:] if raw.startswith("midi:") else raw
    if midi_key in MIDI_TARGET_PROFILES:
        prof = MIDI_TARGET_PROFILES[midi_key]
        miss_specs = get_missing_models_for_direct_midi(
            midi_key,
            models_dir,
            skip_separation=False,
            refine_other_stems=refine_other_stems,
            muscriptor_variant=muscriptor_variant,
            recommended_muscriptor=recommended_muscriptor,
            vram_gb=vram_gb,
        )
        eff_mus = (
            f"muscriptor_{muscriptor_variant}"
            if muscriptor_variant in ("small", "medium", "large")
            else recommended_muscriptor
        )
        game = get_best_available_game_model(models_dir, vram_gb=vram_gb) if midi_key in (*STEM_SCORE_PROFILES, "vocals") else None
        game_id = game.spec.model_id if game else recommend_game_model(vram_gb)
        if midi_key in STEM_SCORE_PROFILES:
            req_ids = list(
                get_required_model_ids("six_stem_hybrid", refine_other_stems=refine_other_stems, models_dir=models_dir, for_midi=True)
            ) + ["transkun_v2", "adtof_drums", "dettato_drums", "dettato_notes", game_id, eff_mus]
            if midi_key == "fusion":
                req_ids.extend(DETTATO_STAGES)
        elif midi_key == "dettato":
            req_ids = list(DETTATO_STAGES)
        elif midi_key == "piano":
            req_ids = ["transkun_v2"]
        elif midi_key == "drums":
            req_ids = ["adtof_drums", "dettato_drums"]
        elif midi_key == "vocals":
            req_ids = [game_id, "dettato_notes"]
        else:
            req_ids = [eff_mus]
        # 去重保持顺序
        dedup_req = list(dict.fromkeys(req_ids))
        return _pack(prof.title, dedup_req, [s.model_id for s in miss_specs])

    valid_hints = (
        list(WORKFLOW_MODES.keys())
        + [f"midi:{k}" for k in MIDI_TARGET_PROFILES.keys()]
        + ["recommended_midi", "recommended_soundfont", "all_separation", "all_midi", "soundfont"]
    )
    raise ValueError(f"无法识别的目标场景 `{target}`。可选：{', '.join(valid_hints)}")
