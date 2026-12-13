"""模型目录、本地就绪度检测、完整性校验与 audio-separator 注册表管理。"""

from __future__ import annotations

import json
import os
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# 123 网盘分流地址（兼容国内小白一键手动导入）
NETDISK_URL = "https://www.123865.com/s/fuDMjv-gp05d"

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
    def requires_yaml(self) -> bool:
        """是否依赖同目录下的 RoFormer YAML 配置文件。"""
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


# 三款专业开源音频分离模型 + 九项转 MIDI 乐谱模型目录
MODEL_SPECS: Dict[str, ModelSpec] = {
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
        metrics_badge="人声/伴奏 · 开源最强",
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
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（来源 pcunwa/BS-Roformer-Leap，仅供个人学习与研究交流）。",
        track_role="人声 / 伴奏 · SOTA",
        usage_hint="提取干声或消音伴奏首选，适合与 SW-Fixed 混合协同。",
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
        metrics_badge="6 轨乐器 · 开源最强",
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
        license_id="CC BY-NC-SA 4.0",
        is_non_commercial=True,
        license_notice="权重协议 CC BY-NC-SA 4.0：禁止售卖模型权重或打包为商业收费软件/付费服务（详阅 README）。",
        track_role="6 轨全乐器 · 开源最强",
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
        metrics_badge="主唱/和声 · 开源最强",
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
        license_id="MIT",
        is_non_commercial=False,
        license_notice="开源协议：MIT（来源 anvuew/karaoke_bs_roformer）。",
        track_role="主唱 / 和声 · SOTA",
        usage_hint="主唱干声可直接交给 GAME 精扒主旋律 MIDI，大幅降低和声叠音干扰。",
    ),
    "bowed_strings": ModelSpec(
        model_id="bowed_strings",
        short_name="Bowed Strings V2",
        display_name="弓弦乐专精分离模型 (Bowed Strings V2)",
        role_summary="专精提取小提琴、中提琴、大提琴、低音提琴及弦乐齐奏，Fullness 丰满度领先闭源榜首。",
        filename="gilliaan_bsroformer_bowedstrings_v2.ckpt",
        yaml_filename="gilliaan_bsroformer_bowedstrings_v2.yaml",
        registration_name="Roformer Model: BS-Roformer-BowedStrings-V2",
        size_bytes=303_413_749,
        min_size_bytes=260_000_000,
        metrics_badge="弓弦乐 · 开源 #1 (4.70 dB)",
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
        track_role="弓弦乐总轨 · 开源 SOTA",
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
        metrics_badge="管乐(铜/木管) · 开源 #1 (8.63 dB)",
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
        license_id="MIT",
        is_non_commercial=False,
        license_notice="源自 ZFTurbo/Music-Source-Separation-Training (MIT) 开源 Mega-53 模型的单目标管乐裁剪权重。",
        track_role="管乐总轨（铜管+木管）· 开源 SOTA",
        usage_hint="MVSEP Wind 盲测榜开源第 1（总榜第 2），与弓弦乐模型协同将 Other 细分为弦乐、管乐与合成器/杂项。",
    ),
    # ==================== II. 转 MIDI 乐谱模型 ====================
    "transkun_v2": ModelSpec(
        model_id="transkun_v2",
        short_name="Transkun V2",
        display_name="钢琴专精转 MIDI 模型 (Transkun V2)",
        role_summary="钢琴轨唯一最佳 SOTA。Neural Semi-CRF 事件级钢琴扒谱模型，MAESTRO Note w/ Offset F1 达 98.32%–98.40%，保留力度与延音踏板。",
        filename="transkun_2.0.pt",
        yaml_filename="",
        registration_name="Transkun V2 Piano",
        size_bytes=59_140_000,
        min_size_bytes=45_000_000,
        metrics_badge="钢琴轨最佳 SOTA (随包内置)",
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
        track_role="钢琴轨唯一最佳 SOTA",
        usage_hint="专精钢琴（含复调和弦、动态力度与 CC64 延音踏板）；另有纯 ONNX 参考源 TuesdayCrowd/transkun-onnx (MIT)。",
        bundled_package_file=("transkun", "pretrained/2.0.pt"),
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
        role_summary="人声轨最佳 SOTA 序列（轻量版）。针对人声演唱特化的音高与音符边界模型（支持中/粤/日/英），ONNX 推理绕开旧版 NumPy 冲突。",
        filename="GAME-1.0.3-small-onnx.zip",
        yaml_filename="",
        registration_name="OpenVPI GAME v1.0.3 Small",
        size_bytes=45_676_364,
        min_size_bytes=35_000_000,
        metrics_badge="人声轨最佳 SOTA · 轻量",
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
        track_role="人声 / 主唱 / 和声最佳 SOTA（轻量）",
        usage_hint="体积仅 43.6 MB，适合快速提取人声旋律 MIDI 与测试验证。",
        required_archive_files=("config.json", "encoder.onnx", "segmenter.onnx", "estimator.onnx", "dur2bd.onnx", "bd2dur.onnx"),
    ),
    "game_medium": ModelSpec(
        model_id="game_medium",
        short_name="GAME Medium",
        display_name="人声转 MIDI 模型 · 均衡版 (OpenVPI GAME v1.0.3 Medium)",
        role_summary="人声轨最佳 SOTA 均衡推荐。D3PM 扩散边界切分与真假音音高稳定度更高。",
        filename="GAME-1.0.3-medium-onnx.zip",
        yaml_filename="",
        registration_name="OpenVPI GAME v1.0.3 Medium",
        size_bytes=179_775_226,
        min_size_bytes=140_000_000,
        metrics_badge="人声轨最佳 SOTA · 均衡推荐",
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
        track_role="人声 / 主唱 / 和声最佳 SOTA（均衡）",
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
        metrics_badge="人声轨最佳 SOTA · 旗舰",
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
        track_role="人声 / 主唱 / 和声最佳 SOTA（最高精度）",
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
        metrics_badge="吉他/贝斯/其他最佳 · 低显存",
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
        role_summary="吉他、贝斯及弦乐/合成器等其他乐器最佳 SOTA 均衡档位，支持 36 类乐器条件锁定。",
        filename="model.safetensors",
        yaml_filename="",
        registration_name="MuScriptor Medium",
        size_bytes=1_228_144_472,
        min_size_bytes=1_100_000_000,
        metrics_badge="吉他/贝斯/其他最佳 · 均衡推荐",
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
        metrics_badge="吉他/贝斯/其他最佳 · 1.4B 旗舰",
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
    "dettato_drums",
    "dettato_notes",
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
        title="人声与伴奏分离模型 (Leap Xe)",
        category=CATEGORY_SEPARATION,
        variant_ids=("leap_xe",),
        default_variant_id="leap_xe",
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
    root.mkdir(parents=True, exist_ok=True)
    prefs = load_preferred_variants(root)
    if model_id is None:
        prefs.pop(group_id, None)
    else:
        if model_id not in MODEL_SPECS:
            raise KeyError(f"未知模型 ID: {model_id}")
        prefs[group_id] = model_id
    pref_path = root / _PREFERRED_VARIANTS_FILE
    tmp_path = root / f"{_PREFERRED_VARIANTS_FILE}.tmp"
    tmp_path.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(pref_path)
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
        title="人声与伴奏分离",
        subtitle="拆出纯净人声 + 完整伴奏，速度快",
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
        title="六轨全乐器分离",
        subtitle="拆出人声、钢琴、鼓、吉他、贝斯、其他及纯伴奏",
        badge="6 轨 · 推荐",
        description="兼顾人声纯净度与全乐器分离度，拆出后可直接转写各乐器 MIDI 乐谱。",
        required_models=("leap_xe", "sw_fixed"),
        supports_hybrid_strategy=True,
    ),
    "lead_backing": WorkflowModeSpec(
        mode_id="lead_backing",
        title="主唱与和声分离",
        subtitle="进一步把人声拆分为主唱干声与和声伴唱",
        badge="人声细拆",
        description="从歌曲中分离出主唱干声、和声与伴奏；若原文件已是纯人声，可在进阶设置勾选跳过伴奏提取。",
        required_models=("leap_xe", "karaoke_anvuew"),
        supports_pure_vocal_skip=True,
    ),
    "full_flagship": WorkflowModeSpec(
        mode_id="full_flagship",
        title="全音轨完整拆解",
        subtitle="一次拆齐主唱、和声、伴奏及全部乐器共 9 轨",
        badge="9 轨全套",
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
MIDI_TARGET_PROFILES: Dict[str, MidiTargetSpec] = {
    "auto": MidiTargetSpec(
        target_id="auto",
        title="整首歌曲自动扒谱",
        subtitle="自动先拆出人声、钢琴、鼓、吉他与贝斯，各自转成 MIDI 并合成多轨总谱",
        engine_label="自动分轨 + 多专精引擎（Transkun / Dettato / GAME / MuScriptor）",
        recommended_models=("leap_xe", "sw_fixed", "transkun_v2", "adtof_drums", "dettato_drums", "dettato_notes", "game_medium", "muscriptor_medium"),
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

    # 默认 ckpt（含 3 款分离 RoFormer 与 beat_this）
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


def get_best_available_game_model(models_dir: str | Path) -> Optional[ModelStatus]:
    """优先返回用户设为工作默认的 OpenVPI GAME ONNX 模型，否则按 Large -> Medium -> Small 回退。"""
    pref_id = load_preferred_variants(models_dir).get("game_group")
    if pref_id in ("game_large", "game_medium", "game_small"):
        st = get_model_status(pref_id, models_dir)
        if st.is_ready:
            return st
    for mid in ("game_large", "game_medium", "game_small"):
        st = get_model_status(mid, models_dir)
        if st.is_ready:
            return st
    return None


def get_best_available_muscriptor_model(
    models_dir: str | Path,
    preferred_variant: str = "auto",
) -> Optional[ModelStatus]:
    """根据显式档位或用户在组件下载页设定的工作默认，返回本地已就绪的 MuScriptor 模型。"""
    pref = (preferred_variant or "auto").lower()
    if pref in ("small", "medium", "large"):
        cand = f"muscriptor_{pref}"
        st = get_model_status(cand, models_dir)
        if st.is_ready:
            return st
    else:
        saved_pref = load_preferred_variants(models_dir).get("muscriptor_group")
        if saved_pref in ("muscriptor_small", "muscriptor_medium", "muscriptor_large"):
            st = get_model_status(saved_pref, models_dir)
            if st.is_ready:
                return st
    for mid in ("muscriptor_medium", "muscriptor_small", "muscriptor_large"):
        st = get_model_status(mid, models_dir)
        if st.is_ready:
            return st
    return None


def get_required_model_ids(
    mode_id: str,
    skip_vocal_extract: bool = False,
    refine_other_stems: bool = False,
) -> Tuple[str, ...]:
    """根据工作流模式、纯人声开关与 Other 轨细拆开关计算实际需要的分离模型 ID 列表。"""
    if mode_id == "lead_backing" and skip_vocal_extract:
        base: Tuple[str, ...] = ("karaoke_anvuew",)
    else:
        base = WORKFLOW_MODES[mode_id].required_models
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
                _add("game_medium")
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
) -> List[ModelSpec]:
    """校验「一键转 MIDI」模式所需全套模型：
    - 全曲自动模式（默认 skip_separation=False）：需分轨(Leap Xe + SW-Fixed，开启细拆时加 Bowed Strings V2 + Wind Mega-53)
      + 全部各轨最佳 SOTA(Transkun/Dettato/GAME/MuScriptor)；
    - 仅单模型兜底或单乐器单轨模式：仅检查目标对应的 SOTA 模型。
    """
    profile = (target_profile or "auto").lower()
    if profile == "auto" and not skip_separation:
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
        ):
            if spec.model_id not in seen:
                seen.add(spec.model_id)
                missing_specs.append(spec)
        return missing_specs

    return get_missing_models_for_midi_targets(
        (profile,),
        models_dir,
        muscriptor_variant=muscriptor_variant,
        recommended_muscriptor=recommended_muscriptor,
    )


def get_stem_sota_routing_table(
    models_dir: str | Path,
    *,
    muscriptor_variant: str = "auto",
) -> List[Tuple[str, str, bool]]:
    """返回各音轨与唯一最佳 SOTA 模型的对应关系及当前本地就绪状态。"""
    transkun_ready = get_model_status("transkun_v2", models_dir).is_ready
    enhanced = get_model_status("dettato_drums", models_dir).is_ready
    notes_ready = get_model_status("dettato_notes", models_dir).is_ready
    game_st = get_best_available_game_model(models_dir)
    mus_st = get_best_available_muscriptor_model(models_dir, preferred_variant=muscriptor_variant)
    return [
        ("钢琴轨", "Transkun V2", transkun_ready),
        ("鼓组轨", "ADTOF + Dettato", enhanced and get_model_status("adtof_drums", models_dir).is_ready),
        ("人声轨", (game_st.spec.short_name if game_st else "GAME") + " + Dettato", game_st is not None and notes_ready),
        ("吉他/贝斯/其他", mus_st.spec.short_name if mus_st else "MuScriptor", mus_st is not None),
    ]


def auto_register_models(models_dir: str | Path) -> None:
    """将项目所需的 3 个 SOTA RoFormer 模型与 YAML 映射写入 audio_separator 的 models.json。"""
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

    try:
        data = json.loads(models_json_path.read_text(encoding="utf-8"))
    except Exception:
        return

    roformer_list = data.setdefault("roformer_download_list", {})
    changed = False

    # 清理早期版本中错误的 BS-Roformer-SW-Fixed 映射，避免名称冲突
    stale_key = "Roformer Model: BS-Roformer-SW-Fixed"
    if stale_key in roformer_list:
        roformer_list.pop(stale_key, None)
        changed = True

    root = Path(models_dir)
    for mid in SEPARATION_MODEL_ORDER:
        spec = MODEL_SPECS[mid]
        yaml_exists = (root / spec.yaml_filename).is_file()
        if not yaml_exists:
            continue
        expected_mapping = {spec.filename: spec.yaml_filename}
        if roformer_list.get(spec.registration_name) != expected_mapping:
            roformer_list[spec.registration_name] = expected_mapping
            changed = True

    if changed:
        models_json_path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
