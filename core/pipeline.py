"""硬件探测、显存实时预估、audio-separator 子进程调度与“分离 + 转 MIDI”统一工作流引擎。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.midi.instrumentation import Palette, apply_palette, score_directory
from core.midi.tempo import TEMPO_MODE_FOLLOW, TEMPO_MODE_STEADY
from core.midi_pipeline import (
    PIANO_PEDAL_BAKE,
    MidiCancelledError,
    MixReference,
    classify_stem_role,
    estimate_audio_master_tempo,
    merge_midi_files,
    make_score_reviewer,
    transcribe_stem_to_midi,
)
from core.model_catalog import (
    STEM_SCORE_PROFILES,
    GAME_VRAM_GB,
    MODEL_SPECS,
    MUSCRIPTOR_CPU_RAM_GB,
    MUSCRIPTOR_VRAM_GB,
    OTHER_REFINE_SUPPORTED_MODES,
    SEPARATION_VRAM_PARAMS,
    WORKFLOW_MODES,
    auto_register_models,
    get_best_available_game_model,
    get_best_available_muscriptor_model,
    get_missing_models_for_direct_midi,
    get_missing_models_for_mode,
    get_required_model_ids,
    get_model_status,
    recommend_game_model,
    recommend_muscriptor_variant,
    vocal_separator_id,
)


SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".ogg",
    ".aac",
    ".wma",
    ".opus",
    ".aiff",
}
_WIENER_BLOCK_FRAMES = 2048


_ERROR_LINE = re.compile(
    r"^(?:[\w.]*?(?:Error|Exception)\s*:|\[(?:错误|ERROR|FATAL)\]|ERROR\b|FATAL\b)"
    r"|CUDA (?:error:|out of memory|driver version is insufficient)"
    r"|no kernel image is available|not compatible with the current PyTorch installation"
    r"|CUDNN_STATUS_\w+|CUBLAS_STATUS_\w+|\[ONNXRuntimeError\]",
    re.IGNORECASE,
)


def model_error_line(text: str) -> str:
    """从当前模型输出提取明确错误，保留原文，普通警告和进度不作错误。"""
    for line in reversed(text.splitlines()):
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line).strip()
        if _ERROR_LINE.search(line):
            return line[:400]
    return ""


class SeparationCancelledError(RuntimeError):
    """用户在分离或转写执行过程中主动中止任务。"""


@dataclass(frozen=True)
class HardwareInfo:
    """本机推理硬件能力检测结果（前 7 个字段保持构造位置兼容）。"""

    cuda_available: bool
    gpu_name: str
    vram_gb: Optional[float]
    cpu_count: int
    recommend_autocast: bool
    recommend_low_vram: bool
    summary_text: str
    compute_capability: Optional[Tuple[int, int]] = None
    gpu_arch: str = "CPU"
    supports_bf16: bool = False
    supports_fp16: bool = False
    recommended_precision: str = "FP32"
    recommended_preset: str = "low_vram"
    recommended_segment_size: int = 0
    recommended_muscriptor_variant: str = "small"
    onnx_cuda_available: bool = False


@dataclass(frozen=True)
class VramEstimate:
    """当前工作流与硬件参数下的实时显存占用预估。"""

    sep_peak_gb: float
    midi_peak_gb: float
    total_peak_gb: float
    available_gb: Optional[float]
    risk_level: str  # "ok" | "tight" | "exceed" | "cpu"
    label_text: str


@dataclass(frozen=True)
class SeparationConfig:
    """用户提交的单次批量分离（及可选联动转 MIDI）作业参数。"""

    mode_id: str
    input_files: Tuple[Path, ...]
    output_dir: Path
    output_format: str = "WAV"  # "WAV" | "FLAC" | "MP3"
    overlap: int = 4  # 2 | 4 | 8
    use_autocast: bool = True
    low_vram_mode: bool = False
    hybrid_strategy: str = "parallel"  # "parallel" | "cascade"
    skip_vocal_extract: bool = False  # 仅 lead_backing 模式生效
    merge_accompaniment: bool = True  # 仅 six_stem_direct 模式生效
    keep_debug_stems: bool = False  # 是否保留对比调试残余轨
    precision: str = "BF16"  # "BF16" | "FP16" | "FP32"
    segment_size_override: int = 0  # 0 = 原生大窗，正值覆盖分离模型分段
    enable_midi: bool = False
    midi_targets: Tuple[str, ...] = ("vocals", "piano", "drums", "guitar", "bass", "strings", "wind", "other")
    midi_merge_score: bool = True
    muscriptor_variant: str = "auto"  # "auto" | "small" | "medium" | "large"
    game_language: str = "auto"  # "auto" | "zh" | "yue" | "ja" | "en"
    piano_pedal_mode: str = PIANO_PEDAL_BAKE  # "bake" | "preserve_cc64"
    refine_other_stems: bool = False  # 是否将 Other 轨进一步细拆为 Strings / Wind / Synth_Misc
    other_refine_tta: bool = False  # 弦乐/管乐推理是否启用声道翻转+反相 TTA 测试时增强
    symphonic_merge_bass: bool = False  # 交响/无电贝斯模式：将 Bass 与 Other 合并投影，避免大提琴/低音提琴分裂
    palette: Palette = Palette()


@dataclass(frozen=True)
class DirectMidiConfig:
    """一键转 MIDI 作业参数：全曲默认先高纯六轨分离再路由各轨 SOTA，单轨目标直通对应 SOTA。"""

    target_profile: str  # "auto" | "dettato" | "fusion" | "piano" | "drums" | "vocals" | "guitar" | "bass" | "strings" | "wind"
    input_files: Tuple[Path, ...]
    output_dir: Path
    precision: str = "BF16"
    muscriptor_variant: str = "auto"
    game_language: str = "auto"
    piano_pedal_mode: str = PIANO_PEDAL_BAKE  # "bake" | "preserve_cc64"
    skip_separation: bool = False  # 仅 target_profile=="auto" 时生效；True=仅用 MuScriptor 整曲直出
    keep_separated_stems: bool = False  # target_profile=="auto" 且未跳过分轨时是否保留分轨 WAV
    overlap: int = 4
    segment_size_override: int = 0
    use_autocast: bool = True
    refine_other_stems: bool = False  # 全曲自动扒谱时是否先将 Other 细拆为弦乐/管乐/合成器
    other_refine_tta: bool = False
    symphonic_merge_bass: bool = False
    follow_beats: bool = False  # 整曲转写时按实测拍点校准 DAW 网格
    palette: Palette = Palette()


@dataclass(frozen=True)
class TrackResult:
    """单首音频文件的分轨/转谱完成结果。"""

    input_file: Path
    track_output_dir: Path
    generated_files: Tuple[Path, ...]
    elapsed_seconds: float


@dataclass
class BatchProgress:
    """向界面汇报的实时进度快照。"""

    overall_percent: int
    track_index: int
    total_tracks: int
    step_index: int
    total_steps: int
    track_name: str
    stage_title: str


LogFn = Callable[[str], None]
ProgressFn = Callable[[BatchProgress], None]
TrackDoneFn = Callable[[TrackResult], None]


def collect_audio_files(paths: List[str | Path]) -> List[Path]:
    """展开传入的文件与文件夹路径，去重并过滤出受支持的音频文件。"""
    collected: List[Path] = []
    seen = set()

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    collected.append(resolved)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(resolved)

    return collected


def configure_ffmpeg_env(base_dir: str | Path) -> Optional[Path]:
    """将项目便携目录中的 ffmpeg.exe 注入环境变量并同步配置 pydub。"""
    base = Path(base_dir)
    candidates = [
        base / ".runtime" / "ffmpeg" / "ffmpeg.exe",
        base / "ffmpeg.exe",
    ]

    ffmpeg_exe: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            ffmpeg_exe = cand
            break

    if ffmpeg_exe is None:
        try:
            import imageio_ffmpeg

            pkg_ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
            if pkg_ffmpeg.is_file():
                runtime_dir = base / ".runtime" / "ffmpeg"
                runtime_dir.mkdir(parents=True, exist_ok=True)
                target = runtime_dir / "ffmpeg.exe"
                if not target.is_file():
                    shutil.copy2(pkg_ffmpeg, target)
                ffmpeg_exe = target
        except Exception:
            ffmpeg_exe = None

    if ffmpeg_exe is not None:
        ff_dir = str(ffmpeg_exe.parent)
        old_path = os.environ.get("PATH", "")
        if ff_dir.lower() not in old_path.lower():
            os.environ["PATH"] = ff_dir + os.pathsep + old_path
        os.environ["IMAGEIO_FFMPEG_EXE"] = str(ffmpeg_exe)

    return ffmpeg_exe


def _classify_cuda_arch(major: int, minor: int) -> Tuple[str, bool, bool]:
    """根据 CUDA Compute Capability 判断显卡架构代际与 BF16/FP16 原生张量核心能力。"""
    if major >= 10:
        return "Blackwell", True, True
    if major == 8 and minor == 9:
        return "Ada", True, True
    if major == 8:
        return "Ampere", True, True
    if major == 7 and minor >= 5:
        return "Turing", False, True
    if major == 7:
        return "Volta", False, True
    if major == 6:
        return "Pascal", False, False
    return f"SM{major}.{minor}", False, False


def _detect_ort_cuda_ready() -> bool:
    """无噪检测 onnxruntime CUDAExecutionProvider 所需的 CUDA/cuDNN 运行库是否已就绪。"""
    try:
        import onnxruntime as ort
        from core.midi_pipeline import _has_ort_cuda_runtime

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        return bool(_has_ort_cuda_runtime())
    except Exception:
        return False


def detect_hardware_info() -> HardwareInfo:
    """探测显卡型号、计算代际（Blackwell/Ada/Ampere/Turing）、BF16/FP16 能力、显存与最优默认配置。"""
    cpu_count = os.cpu_count() or 4
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = props.total_memory / (1024 ** 3)
            major, minor = int(props.major), int(props.minor)
            arch_name, arch_bf16, arch_fp16 = _classify_cuda_arch(major, minor)
            supports_bf16 = bool(arch_bf16 and torch.cuda.is_bf16_supported())
            supports_fp16 = bool(arch_fp16)

            if supports_bf16:
                rec_precision = "BF16"
            elif supports_fp16:
                rec_precision = "FP16"
            else:
                rec_precision = "FP32"

            low_vram = vram_gb < 5.5
            if vram_gb >= 9.5:
                rec_preset = "max_perf"
                rec_seg = 0
            elif not low_vram:
                rec_preset = "balanced"
                rec_seg = 768 if vram_gb < 7.5 else 1024
            else:
                rec_preset = "low_vram"
                rec_seg = 512
            rec_muscriptor = recommend_muscriptor_variant(vram_gb, rec_precision)

            short_gpu = gpu_name.replace("NVIDIA GeForce ", "").strip()
            summary = f"GPU: {short_gpu} ({vram_gb:.1f} GB · {arch_name} · {rec_precision})"
            return HardwareInfo(
                cuda_available=True,
                gpu_name=gpu_name,
                vram_gb=vram_gb,
                cpu_count=cpu_count,
                recommend_autocast=(rec_precision in ("BF16", "FP16")),
                recommend_low_vram=low_vram,
                summary_text=summary,
                compute_capability=(major, minor),
                gpu_arch=arch_name,
                supports_bf16=supports_bf16,
                supports_fp16=supports_fp16,
                recommended_precision=rec_precision,
                recommended_preset=rec_preset,
                recommended_segment_size=rec_seg,
                recommended_muscriptor_variant=rec_muscriptor,
                onnx_cuda_available=_detect_ort_cuda_ready(),
            )
    except Exception:
        pass

    return HardwareInfo(
        cuda_available=False,
        gpu_name="CPU",
        vram_gb=None,
        cpu_count=cpu_count,
        recommend_autocast=False,
        recommend_low_vram=False,
        summary_text=f"CPU/ONNX 模式（{cpu_count} 核心）",
        compute_capability=None,
        gpu_arch="CPU",
        supports_bf16=False,
        supports_fp16=False,
        recommended_precision="FP32",
        recommended_preset="low_vram",
        recommended_segment_size=512,
        recommended_muscriptor_variant="small",
        onnx_cuda_available=False,
    )


def resolve_preset_parameters(
    preset_id: str,
    hw_info: HardwareInfo,
) -> Dict[str, object]:
    """将「自动最强 / 均衡 / 省显存」简化档位映射为具体的精度、分段与 MuScriptor 规模参数。"""
    if not hw_info.cuda_available:
        if preset_id == "max_perf":
            return {
                "precision": "FP32",
                "segment_size": 0,
                "overlap": 4,
                "muscriptor_variant": "medium",
            }
        if preset_id == "balanced":
            return {
                "precision": "FP32",
                "segment_size": 1024,
                "overlap": 4,
                "muscriptor_variant": "small",
            }
        return {
            "precision": "FP32",
            "segment_size": 512,
            "overlap": 2,
            "muscriptor_variant": "small",
        }

    best_prec = hw_info.recommended_precision
    if preset_id == "max_perf":
        return {
            "precision": best_prec,
            "segment_size": 0,
            "overlap": 4,
            "muscriptor_variant": hw_info.recommended_muscriptor_variant,
        }
    if preset_id == "balanced":
        vram_gb = hw_info.vram_gb or 8.0
        seg = (768 if vram_gb < 7.5 else 1024) if vram_gb < 9.5 else 0
        mus = "small" if vram_gb < 5.5 else "medium"
        return {
            "precision": best_prec,
            "segment_size": seg,
            "overlap": 4,
            "muscriptor_variant": mus,
        }
    # low_vram
    return {
        "precision": "FP16" if hw_info.supports_fp16 else best_prec,
        "segment_size": 512,
        "overlap": 2,
        "muscriptor_variant": "small",
    }


def estimate_peak_vram(
    hw_info: HardwareInfo,
    *,
    workflow_kind: str = "separate",  # "separate" | "midi_only"
    mode_id: Optional[str] = "six_stem_hybrid",
    skip_vocal_extract: bool = False,
    refine_other_stems: bool = False,
    overlap: int = 4,
    precision: str = "BF16",
    segment_size_override: int = 0,
    enable_midi: bool = False,
    midi_targets: Tuple[str, ...] = ("vocals", "piano", "drums", "guitar", "bass", "strings", "wind", "other"),
    direct_midi_profile: str = "auto",
    direct_skip_separation: bool = False,
    muscriptor_variant: str = "auto",
    models_dir: Optional[Path] = None,
) -> VramEstimate:
    """实时计算当前推理链路的预计峰值显存（分轨与转 MIDI 分步释放，取两者最大峰值）。"""
    is_auto_sota_pipe = (
        workflow_kind == "midi_only"
        and direct_midi_profile in STEM_SCORE_PROFILES
        and not direct_skip_separation
    )
    if not hw_info.cuda_available:
        # 估算系统内存占用
        cpu_ram = 2.4 if (workflow_kind == "separate" or is_auto_sota_pipe) else 1.6
        if enable_midi or workflow_kind == "midi_only":
            var = muscriptor_variant if muscriptor_variant in ("small", "medium", "large") else "small"
            cpu_ram = max(cpu_ram, MUSCRIPTOR_CPU_RAM_GB[var])
        return VramEstimate(
            sep_peak_gb=0.0,
            midi_peak_gb=0.0,
            total_peak_gb=0.0,
            available_gb=None,
            risk_level="cpu",
            label_text=f"纯 CPU/ONNX 推理（不使用显存 · 预计系统内存 ≈ {cpu_ram:.1f} GB）",
        )

    prec = (precision or "BF16").upper()
    is_half = prec in ("BF16", "FP16")
    cuda_ctx_gb = 0.45

    # 1. 分轨阶段峰值估算（各模型依次执行，取最大单模型峰值）
    sep_peak = 0.0
    wiener_peak = 0.0
    effective_sep_mode = "six_stem_hybrid" if is_auto_sota_pipe else (
        mode_id if workflow_kind == "separate" else None
    )
    if effective_sep_mode and effective_sep_mode in WORKFLOW_MODES:
        req_models = get_required_model_ids(
            effective_sep_mode,
            models_dir=models_dir,
            for_midi=is_auto_sota_pipe,
            skip_vocal_extract=(skip_vocal_extract if workflow_kind == "separate" else False),
            refine_other_stems=refine_other_stems,
        )
        ov_extra = 0.18 if overlap >= 8 else (0.06 if overlap >= 4 else 0.0)
        for mid in req_models:
            w_gb, native_dim_t, act_half_gb = SEPARATION_VRAM_PARAMS.get(mid, (0.5, 1101, 1.3))
            eff_dim_t = segment_size_override if segment_size_override > 0 and mid != "subroformer_base" else native_dim_t
            seg_ratio = min(1.35, max(0.32, eff_dim_t / float(native_dim_t)))
            prec_scale = 1.0 if is_half else 1.72
            est_m = cuda_ctx_gb + w_gb * (1.0 if is_half else 1.45) + act_half_gb * seg_ratio * prec_scale + ov_extra
            sep_peak = max(sep_peak, est_m)
        if refine_other_stems and effective_sep_mode in OTHER_REFINE_SUPPORTED_MODES:
            # 2048 帧约合 24 秒双声道音频，以历史整段峰值折算并留出工作区余量。
            wiener_peak = 0.9
            sep_peak = max(sep_peak, wiener_peak)

    # 2. 转 MIDI 阶段峰值估算
    midi_peak = 0.0
    need_midi = (workflow_kind == "midi_only") or (workflow_kind == "separate" and enable_midi)
    if need_midi:
        if is_auto_sota_pipe:
            targets: Tuple[str, ...] = ("vocals", "piano", "drums", "guitar", "bass", "other")
        elif workflow_kind == "midi_only":
            targets = (direct_midi_profile,)
        else:
            targets = midi_targets
        if "piano" in targets:
            midi_peak = max(midi_peak, cuda_ctx_gb + 1.15)
        if ("dettato" in targets or (is_auto_sota_pipe and direct_midi_profile == "fusion")) and hw_info.supports_bf16:
            midi_peak = max(midi_peak, cuda_ctx_gb + 2.0)
        if "drums" in targets:
            midi_peak = max(midi_peak, 0.35 if hw_info.onnx_cuda_available else 0.15)
        if any(t in targets for t in ("vocals", "lead_vocals", "backing_vocals")):
            if hw_info.onnx_cuda_available:
                game = get_best_available_game_model(models_dir, vram_gb=hw_info.vram_gb) if models_dir else None
                game_id = game.spec.model_id if game else recommend_game_model(hw_info.vram_gb)
                midi_peak = max(midi_peak, GAME_VRAM_GB[game_id])
            if "vocals" in targets:
                midi_peak = max(midi_peak, cuda_ctx_gb + 1.06)

        uses_muscriptor = any(
            t in ("auto", "full_mix", "guitar", "bass", "strings", "wind", "synth_misc", "other") for t in targets
        )
        if uses_muscriptor:
            eff_var = hw_info.recommended_muscriptor_variant if muscriptor_variant == "auto" else muscriptor_variant
            if models_dir is not None:
                best_st = get_best_available_muscriptor_model(
                    models_dir, preferred_variant=muscriptor_variant, recommended_variant=eff_var,
                )
                if best_st is not None:
                    eff_var = best_st.spec.model_id.removeprefix("muscriptor_")
            mus_vram = MUSCRIPTOR_VRAM_GB.get(eff_var, MUSCRIPTOR_VRAM_GB["medium"])[0 if is_half else 1]
            midi_peak = max(midi_peak, mus_vram)

    total_peak = round(max(sep_peak, midi_peak), 1)
    avail = hw_info.vram_gb or 8.0
    ratio = total_peak / max(avail, 0.1)

    if ratio <= 0.78:
        risk = "ok"
        status_note = "余量充足"
    elif ratio <= 0.95:
        risk = "tight"
        status_note = "接近上限 · 可选省显存预设或较小模型"
    else:
        risk = "exceed"
        status_note = "显存可能不足 · 建议省显存预设或较小模型"

    detail = ""
    if sep_peak > 0 and midi_peak > 0:
        detail = f"（分轨 {sep_peak:.1f}G / 扒谱 {midi_peak:.1f}G）"
    if wiener_peak:
        detail += f"（Wiener 分块约 {wiener_peak:.1f}G）"
    return VramEstimate(
        sep_peak_gb=round(sep_peak, 2),
        midi_peak_gb=round(midi_peak, 2),
        total_peak_gb=total_peak,
        available_gb=avail,
        risk_level=risk,
        label_text=f"预计峰值显存 ≈ {total_peak:.1f} GB / 总显存 {avail:.1f} GB{detail} · {status_note}",
    )


def describe_pipeline_steps(config: SeparationConfig) -> List[str]:
    """根据用户配置返回当前作业中每首歌曲执行的语义步骤标签列表。"""
    mode = config.mode_id
    if mode == "vocal_inst":
        steps = ["分离人声与伴奏"]
    elif mode == "six_stem_direct":
        steps = ["分离人声、贝斯、鼓组、吉他、钢琴、其他"]
        if config.merge_accompaniment:
            steps.append("合并乐器为纯伴奏总轨")
    elif mode == "six_stem_hybrid":
        if config.hybrid_strategy == "cascade":
            steps = [
                "第 1 步：分离人声与纯伴奏",
                "第 2 步：拆分纯伴奏中的贝斯/鼓/吉他/钢琴/其他",
            ]
        else:
            steps = [
                "第 1 步：提取高纯度人声与伴奏",
                "第 2 步：并行分离贝斯、鼓组、吉他、钢琴、其他",
            ]
    elif mode == "lead_backing":
        if config.skip_vocal_extract:
            steps = ["直接分离主唱干声与和声"]
        else:
            steps = [
                "第 1 步：提取人声总轨与伴奏",
                "第 2 步：细拆主唱干声与和声/伴唱",
            ]
    elif mode == "full_flagship":
        step3_label = (
            "第 3 步：拆出纯伴奏中的 5 轨乐器"
            if config.hybrid_strategy == "cascade"
            else "第 3 步：从原曲分离 5 轨乐器"
        )
        steps = [
            "第 1 步：分离人声总轨与伴奏",
            "第 2 步：细拆主唱干声与和声/伴唱",
            step3_label,
        ]
    else:
        raise ValueError(f"不支持的工作流模式: {mode}")

    if config.refine_other_stems and mode in OTHER_REFINE_SUPPORTED_MODES:
        steps.append("细拆 Other：提取弓弦乐 (Bowed Strings V2)")
        steps.append("细拆 Other：提取管乐并执行复数谱投影 (Wind + Synth/Misc)")

    if config.enable_midi:
        steps.append("各轨专精转写 MIDI 乐谱")
    return steps


def evaluate_other_stem_presence(
    strings_audio,
    wind_audio,
    synth_misc_audio,
    reference_audio,
    *,
    sr: int = 44100,
) -> Dict[str, Any]:
    """评估 Other 细拆出的 Strings 与 Wind 是否真实存在，拦截“无管乐/无弦乐却被强拆导致两轨互相撕裂”。

    核心声学判据（经交响/流行/电音多曲实测验证，零误伤交响管乐、流行萨克斯/长笛 Solo 与短放克铜管齐奏）：
    1. Wind 缺席（判定为弦乐/残余串音撕裂）满足以下任一条件：
       - (A) 极弱底噪：能量占比 <0.15% 或 P98 低于全曲 >=24 dB；
       - (B) 无独立主导弱串音：全曲占比 <1.8%、P98 <= Mix-12 dB、强主导时长 <5.0s 且纯净独立(+20dB>Strings) <4.0s；
       - (C) 典型“窃取弦乐中低频体”特征：存在真实 Strings、Wind 占比 <3.0%、纯净独立(+20dB>Strings) <4.0s
         且最响段 >1kHz 高频谐波占比 <16%（真实长笛/铜管/木管普遍 34%~80%，被窃大提琴/中提琴体仅 ~7%）。
    2. Strings 缺席（极保守，防误伤流行副歌弦乐与电音短小提琴桥段）：
       - 仅当占比 <0.20%、P98 <= Mix-20 dB 且独立领先 Synth_Misc <2.0s 时才判定为纯电子铺底误检。
    """
    import numpy as np
    from scipy.signal import stft

    def _mono(arr) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        return a.mean(axis=1) if a.ndim > 1 else a

    sm = _mono(strings_audio)
    wm = _mono(wind_audio)
    cm = _mono(synth_misc_audio)
    rm = _mono(reference_audio)

    win = max(1, int(round(0.5 * max(8000, int(sr)))))
    nf = min(len(sm), len(wm), len(cm), len(rm)) // win
    if nf < 4:
        return {
            "wind_present": True,
            "strings_present": True,
            "absorb_wind_into_strings": False,
            "wind_reason": "",
            "strings_reason": "",
            "metrics": {},
        }

    r_fr = np.sqrt(np.mean(rm[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
    s_fr = np.sqrt(np.mean(sm[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
    w_fr = np.sqrt(np.mean(wm[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
    c_fr = np.sqrt(np.mean(cm[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)

    r_db = 20.0 * np.log10(r_fr + 1e-9)
    s_db = 20.0 * np.log10(s_fr + 1e-9)
    w_db = 20.0 * np.log10(w_fr + 1e-9)

    r_p98 = float(np.percentile(r_db, 98))
    s_p98 = float(np.percentile(s_db, 98))
    w_p98 = float(np.percentile(w_db, 98))

    r_pow = float(np.sum(r_fr ** 2) + 1e-12)
    s_share = float(np.sum(s_fr ** 2) / r_pow)
    w_share = float(np.sum(w_fr ** 2) / r_pow)

    s_rel_db = s_p98 - r_p98
    w_rel_db = w_p98 - r_p98

    w_lead13_sec = float(np.sum((w_fr > s_fr * 1.35) & (w_db > r_p98 - 13.0)) * 0.5)
    w_pure20_sec = float(np.sum((w_fr > s_fr * 10.0) & (w_db > r_p98 - 18.0)) * 0.5)
    s_indep_sec = float(np.sum((s_fr > c_fr * 1.5) & (s_db > r_p98 - 18.0)) * 0.5)

    # 在 Wind 最响的 10 秒窗口计算 >1000Hz 谐波能量占比，识别“闷糊低频弦乐体误拆”
    top_f = int(np.argmax(w_fr))
    t0 = max(0, int((top_f * 0.5 - 4.0) * sr))
    t1 = min(len(wm), t0 + int(10.0 * sr))
    w_seg = wm[t0:t1]
    w_hi_1k = 1.0
    if w_seg.size >= 2048 and float(np.max(np.abs(w_seg))) > 1e-5:
        f_ax, _, z_w = stft(w_seg, fs=sr, nperseg=2048)
        pw = np.mean(np.abs(z_w) ** 2, axis=1)
        tot_pw = float(np.sum(pw) + 1e-12)
        w_hi_1k = float(np.sum(pw[f_ax >= 1000.0]) / tot_pw)

    # 1. Strings 存在性判定（高保真保守门限，保护流行副歌弦乐与短小提琴桥段）
    strings_absent = (s_share < 0.002) and (s_rel_db <= -20.0) and (s_indep_sec < 2.0)
    strings_present = not strings_absent
    strings_reason = (
        f"弦乐占比仅 {s_share*100:.2f}%（P98 {s_rel_db:+.1f}dB，无独立乐段），判定为合成器铺底误检"
        if strings_absent
        else ""
    )

    # 2. Wind 存在性判定
    wind_silent = (w_share < 0.0015) or (w_rel_db <= -24.0)
    wind_weak_bleed = (
        (w_share < 0.018)
        and (w_rel_db <= -12.0)
        and (w_lead13_sec < 5.0)
        and (w_pure20_sec < 4.0)
    )
    wind_muffled_string_theft = (
        strings_present
        and (w_share < 0.030)
        and (w_pure20_sec < 4.0)
        and (w_hi_1k < 0.16)
    )
    wind_absent = wind_silent or wind_weak_bleed or wind_muffled_string_theft
    wind_present = not wind_absent

    # 若无真实管乐、存在真实弦乐，且 Wind 能量并非纯零且高频闷糊（典型大/中提琴体被窃），将其归还给 Strings 防止两轨撕裂
    absorb_wind_into_strings = (
        wind_absent
        and strings_present
        and (not wind_silent)
        and (w_hi_1k < 0.22 or wind_muffled_string_theft)
    )
    if wind_absent:
        if absorb_wind_into_strings:
            wind_reason = (
                f"无独立管乐（占比 {w_share*100:.2f}%，P98 {w_rel_db:+.1f}dB，>1kHz仅 {w_hi_1k*100:.1f}%），"
                "判定为窃取弦乐中低频体，已归还 Strings 并置零 Wind 防两轨撕裂"
            )
        else:
            wind_reason = (
                f"无独立管乐（占比 {w_share*100:.2f}%，P98 {w_rel_db:+.1f}dB），"
                "已置零 Wind 并将微弱能量归还残余轨"
            )
    else:
        wind_reason = ""

    return {
        "wind_present": wind_present,
        "strings_present": strings_present,
        "absorb_wind_into_strings": absorb_wind_into_strings,
        "wind_reason": wind_reason,
        "strings_reason": strings_reason,
        "metrics": {
            "w_share": round(w_share, 5),
            "w_rel_db": round(w_rel_db, 2),
            "w_lead13_sec": round(w_lead13_sec, 2),
            "w_pure20_sec": round(w_pure20_sec, 2),
            "w_hi_1k": round(w_hi_1k, 4),
            "s_share": round(s_share, 5),
            "s_rel_db": round(s_rel_db, 2),
            "s_indep_sec": round(s_indep_sec, 2),
        },
    }


def _wiener_project_torch(
    other: "np.ndarray",
    s_raw: "np.ndarray",
    w_raw: "np.ndarray",
    *,
    has_s: bool,
    has_w: bool,
    power: float,
    nperseg: int,
    hop: int,
    device: str,
):
    import numpy as np
    import torch

    n_samples = len(other)
    strings_out = np.zeros_like(other, dtype=np.float32)
    wind_out = np.zeros_like(other, dtype=np.float32)
    block = _WIENER_BLOCK_FRAMES * hop
    # 分析窗和合成窗都会跨越接缝。用整跳长的上下文计算，再仅保留块中央。
    halo = ((nperseg + hop - 1) // hop) * hop
    window = torch.hann_window(nperseg, periodic=True, device=device, dtype=torch.float32)
    stft_params = dict(n_fft=nperseg, hop_length=hop, window=window, center=True)

    def _project_block(left: int, right: int, keep: slice) -> None:
        def _spectrum(audio):
            wave = np.ascontiguousarray(audio[left:right].T, dtype=np.float32)
            return torch.stft(torch.from_numpy(wave).to(device), return_complex=True, **stft_params)

        z_o = _spectrum(other)
        a_o = z_o.abs()
        a_s = _spectrum(s_raw).abs() if has_s else torch.zeros_like(a_o)
        a_w = _spectrum(w_raw).abs() if has_w else torch.zeros_like(a_o)
        a_r = torch.clamp(a_o - 1.15 * (a_s + a_w), min=0.0)
        p_s = a_s.pow_(power) if has_s else a_s
        p_w = a_w.pow_(power) if has_w else a_w
        denom = (p_s + p_w).add_(a_r.pow_(power)).add_(1e-10)

        for present, source, output in ((has_s, p_s, strings_out), (has_w, p_w, wind_out)):
            if present:
                rec = torch.istft(z_o * (source / denom), length=right - left, **stft_params)
                output[left + keep.start : left + keep.stop] = rec[:, keep].T.cpu().numpy()

    with torch.no_grad():
        for start in range(0, n_samples, block):
            end = min(n_samples, start + block)
            left = max(0, start - halo)
            right = min(n_samples, end + halo)
            _project_block(left, right, slice(start - left, end - left))

    return strings_out, wind_out, (other - strings_out - wind_out).astype(np.float32)


def _wiener_project_core(
    other: "np.ndarray",
    s_raw: "np.ndarray",
    w_raw: "np.ndarray",
    *,
    power: float,
    n_fft: int,
    hop_length: int,
):
    import numpy as np

    n_samples, n_ch = other.shape
    nperseg = min(int(n_fft), max(64, n_samples))
    hop = max(1, min(nperseg // 2, int(hop_length)))
    noverlap = min(nperseg - 1, max(nperseg // 2, nperseg - hop))
    eps = np.float32(1e-10)
    p = float(power)

    has_s = float(np.max(np.abs(s_raw))) >= 1e-7
    has_w = float(np.max(np.abs(w_raw))) >= 1e-7
    if not has_s and not has_w:
        zeros = np.zeros_like(other, dtype=np.float32)
        return zeros, zeros.copy(), other.copy()

    # GPU 仅保留当前块的频谱，整曲输出拼接在系统内存。
    if n_samples >= 65536:
        try:
            import torch

            if torch.cuda.is_available():
                return _wiener_project_torch(
                    other, s_raw, w_raw, has_s=has_s, has_w=has_w, power=p,
                    nperseg=nperseg, hop=hop, device="cuda",
                )
        except Exception:
            pass

    from scipy.signal import istft, stft

    strings_out = np.zeros_like(other, dtype=np.float32)
    wind_out = np.zeros_like(other, dtype=np.float32)

    for ch in range(n_ch):
        _, _, z_o = stft(other[:, ch], nperseg=nperseg, noverlap=noverlap, window="hann")
        a_o = np.abs(z_o).astype(np.float32)
        if has_s:
            _, _, z_s = stft(s_raw[:, ch], nperseg=nperseg, noverlap=noverlap, window="hann")
            a_s = np.abs(z_s).astype(np.float32)
        else:
            a_s = np.zeros_like(a_o)
        if has_w:
            _, _, z_w = stft(w_raw[:, ch], nperseg=nperseg, noverlap=noverlap, window="hann")
            a_w = np.abs(z_w).astype(np.float32)
        else:
            a_w = np.zeros_like(a_o)

        # 轻度收紧残差竞争门限（1.15×）：当弦乐/管乐已占主体时避免把 25~35% 的余韵/管乐漏入 Synth_Misc，
        # 同时纯钢片琴/竖琴/合成器频点（a_s+a_w≈0）保持 100% 原样落入 Synth_Misc 且严格守恒。
        a_r = np.maximum(a_o - np.float32(1.15) * (a_s + a_w), 0.0)

        p_s = np.power(a_s, p) if has_s else np.zeros_like(a_o)
        p_w = np.power(a_w, p) if has_w else np.zeros_like(a_o)
        p_r = np.power(a_r, p)
        denom = p_s + p_w + p_r + eps

        if has_s:
            _, rec_s = istft(z_o * (p_s / denom), nperseg=nperseg, noverlap=noverlap, window="hann")
            strings_out[:, ch] = rec_s[:n_samples].astype(np.float32)
        if has_w:
            _, rec_w = istft(z_o * (p_w / denom), nperseg=nperseg, noverlap=noverlap, window="hann")
            wind_out[:, ch] = rec_w[:n_samples].astype(np.float32)

    synth_misc = (other - strings_out - wind_out).astype(np.float32)
    return strings_out, wind_out, synth_misc


def project_other_stems_wiener(
    other_audio,
    strings_raw,
    wind_raw,
    *,
    power: float = 2.0,
    n_fft: int = 2048,
    hop_length: int = 512,
    reference_audio=None,
    sr: int = 44100,
    adaptive_presence_gate: bool = True,
    diagnostics_out: Optional[Dict[str, Any]] = None,
):
    """将 In-Domain 满血推理出的弦乐/管乐候选轨，通过自适应防撕裂两段式复数谱 Wiener 软掩码锁回 Other 母轨。

    性质：
    1. 彻底阻断已归属 Guitar/Piano/Drums/Vocals 的串音；
    2. 当提供 `reference_audio`（整曲混音）且时长 >=4s 时，自动判定曲目是否真实存在 Wind/Strings：
       - 若无管乐却发生管乐模型窃取弦乐中低频（如流行歌副歌弦乐），自动将误检管乐能量完整归还 Strings 并置零 Wind，
         彻底杜绝“强拆导致 Strings 变空洞、Wind 变杂音”的双轨互相撕裂；
       - 若纯电子曲既无弦乐也无管乐，直接无损原样输出 `synth_misc = other_audio`；
    3. 严格逐采样点相位守恒：strings_out + wind_out + synth_misc == other_audio。
    """
    import numpy as np

    def _to_2d(arr) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            return a[:, None]
        return a

    other = _to_2d(other_audio)
    n_samples, n_ch = other.shape

    def _align(arr) -> np.ndarray:
        a = _to_2d(arr)
        if a.shape[1] == 1 and n_ch > 1:
            a = np.repeat(a, n_ch, axis=1)
        elif a.shape[1] > n_ch:
            a = a[:, :n_ch]
        if a.shape[0] < n_samples:
            a = np.pad(a, ((0, n_samples - a.shape[0]), (0, 0)), mode="constant")
        elif a.shape[0] > n_samples:
            a = a[:n_samples, :]
        return a

    s_raw = _align(strings_raw)
    w_raw = _align(wind_raw)

    # 若母轨近乎全静音，直接返回零数组避免数值噪声放大
    if n_samples == 0 or float(np.max(np.abs(other))) < 1e-6:
        zeros = np.zeros_like(other, dtype=np.float32)
        return zeros, zeros.copy(), other.copy()

    # Pass 1：标准三源复数谱 Wiener 投影
    strings_out, wind_out, synth_misc = _wiener_project_core(
        other, s_raw, w_raw, power=power, n_fft=n_fft, hop_length=hop_length
    )

    # Pass 2：自适应声学存在性防撕裂重投影（仅在有整曲参考且时长 >=4s 时触发）
    if adaptive_presence_gate and reference_audio is not None and n_samples >= int(sr * 4):
        ref_aligned = _align(reference_audio)
        diag = evaluate_other_stem_presence(strings_out, wind_out, synth_misc, ref_aligned, sr=sr)
        if diagnostics_out is not None:
            diagnostics_out.clear()
            diagnostics_out.update(diag)

        s_ok = bool(diag["strings_present"])
        w_ok = bool(diag["wind_present"])
        if not s_ok and not w_ok:
            zeros = np.zeros_like(other, dtype=np.float32)
            return zeros, zeros.copy(), other.copy()
        if not w_ok and s_ok:
            s_eff = (s_raw + w_raw) if diag["absorb_wind_into_strings"] else s_raw
            strings_out, wind_out, synth_misc = _wiener_project_core(
                other, s_eff, np.zeros_like(w_raw), power=power, n_fft=n_fft, hop_length=hop_length
            )
        elif w_ok and not s_ok:
            strings_out, wind_out, synth_misc = _wiener_project_core(
                other, np.zeros_like(s_raw), w_raw, power=power, n_fft=n_fft, hop_length=hop_length
            )

    return strings_out, wind_out, synth_misc


def _read_stereo_audio_for_projection(path: Path, base_dir: Path):
    """读取分轨音频为 float32 [samples, channels] 及采样率（优先 soundfile，回退 ffmpeg）。"""
    import numpy as np
    import soundfile as sf

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sr)
    except Exception:
        ffmpeg_exe = configure_ffmpeg_env(base_dir)
        if ffmpeg_exe is None:
            raise
        tmp_wav = path.with_suffix(".proj_tmp.wav")
        try:
            subprocess.run(
                [str(ffmpeg_exe), "-y", "-i", str(path), "-ac", "2", "-ar", "44100", "-codec:a", "pcm_f32le", str(tmp_wav)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
            return np.asarray(data, dtype=np.float32), int(sr)
        finally:
            tmp_wav.unlink(missing_ok=True)


_WINDOWS_SAFE_MAX_PATH = 240
_WINDOWS_INPUT_ALIAS_THRESHOLD = 248
_STAGE_ROOT_NAME = "_m2i_tmp"


def _to_win_extended_path(path: Path) -> str:
    """将 Windows 绝对路径转换为扩展长路径写法（\\\\?\\...），仅用于支持它的系统/C API。"""
    raw = str(path.resolve())
    if os.name != "nt" or raw.startswith("\\\\?\\"):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw[2:]
    return "\\\\?\\" + raw


def _fit_song_stem(
    output_dir: Path,
    raw_stem: str,
    *,
    dir_suffix: str = "",
    reserved_rel_len: int = 36,
    deliver_mp3_temp: bool = False,
    max_path: int = _WINDOWS_SAFE_MAX_PATH,
    force_limit: Optional[bool] = None,
) -> str:
    """按 Windows 路径预算返回安全曲名前缀；常规短路径原样保留，超限时附加短哈希截断。"""
    should_limit = (os.name == "nt") if force_limit is None else bool(force_limit)
    if not should_limit:
        return raw_stem

    out_abs = str(output_dir.resolve()).rstrip("\\/")
    # 最终文件形如：<output_dir>\<stem><dir_suffix>\<stem><最长相对后缀>
    pair_budget = (max_path - len(out_abs) - 2 - len(dir_suffix) - reserved_rel_len) // 2
    # NTFS 单段文件名上限 255 字符
    single_budget = 255 - max(len(dir_suffix), reserved_rel_len)
    budget = min(pair_budget, single_budget)

    if deliver_mp3_temp:
        # 联动转谱交付 MP3 时，无损中转轨放在 <output_dir>\_m2i_tmp\<8位id>\l\<stem><最长后缀>
        mp3_temp_overhead = 1 + len(_STAGE_ROOT_NAME) + 1 + 8 + 1 + 1 + 1
        budget = min(budget, max_path - len(out_abs) - mp3_temp_overhead - 27)

    if budget < 8:
        raise ValueError(
            f"输出目录路径过长（{len(out_abs)} 字符），无法在 Windows 260 字符限制内安全写入分轨文件。"
            "请将程序或输出目录移动到更短的路径（例如 D:\\MusicToIdea）。"
        )

    if len(raw_stem) <= budget:
        return raw_stem

    digest = hashlib.sha256(raw_stem.encode("utf-8")).hexdigest()[:8]
    prefix_len = budget - 1 - len(digest)
    if prefix_len >= 1:
        prefix = raw_stem[:prefix_len].rstrip(" .")
        if prefix:
            return f"{prefix}_{digest}"
    return digest


def _make_stage_dir(output_dir: Path) -> Tuple[Path, Path]:
    """生成同盘短名临时工作目录（懒创建，确保同盘移动零拷贝且不重复拼接歌名）。"""
    tmp_root = output_dir / _STAGE_ROOT_NAME
    return tmp_root / uuid.uuid4().hex[:8], tmp_root


def _cleanup_stage_dir(stage_dir: Path, tmp_root: Path) -> None:
    """清理单曲临时工作目录；若外层汇总临时目录已空则一并删除。"""
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    try:
        if tmp_root.is_dir():
            tmp_root.rmdir()
    except OSError:
        pass


def _prepare_short_input_path(
    input_path: Path,
    stage_dir: Path,
    log_cb: LogFn,
    *,
    threshold: int = _WINDOWS_INPUT_ALIAS_THRESHOLD,
    force_check: Optional[bool] = None,
) -> Path:
    """Windows 下输入文件路径接近 MAX_PATH 时，在同盘临时目录建短名硬链接/副本供下游读取。"""
    should_check = (os.name == "nt") if force_check is None else bool(force_check)
    if not should_check:
        return input_path

    src_abs = input_path.resolve()
    if len(str(src_abs)) < threshold:
        return input_path

    ext_src = _to_win_extended_path(src_abs)
    if os.path.isfile(str(src_abs)):
        fs_src = str(src_abs)
    elif os.path.isfile(ext_src):
        fs_src = ext_src
    else:
        return input_path

    stage_dir.mkdir(parents=True, exist_ok=True)
    suffix = input_path.suffix.lower() or ".audio"
    alias = stage_dir / f"src_in{suffix}"
    if alias.exists():
        alias.unlink(missing_ok=True)

    try:
        os.link(fs_src, str(alias))
    except OSError:
        if fs_src != ext_src:
            try:
                os.link(ext_src, str(alias))
            except OSError:
                shutil.copy2(ext_src, str(alias))
        else:
            shutil.copy2(fs_src, str(alias))
    log_cb("    [路径保护] 输入文件路径较长，已创建短名临时引用以避免 Windows 路径限制。")
    return alias


def _write_lossless_wav(path: Path, audio, sr: int) -> Path:
    """将 float32 数组写为无损 24-bit WAV（自动防止峰值溢出削波）。"""
    import numpy as np
    import soundfile as sf

    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.999:
        arr = arr * (0.999 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(path), arr, int(sr), subtype="PCM_24")
    except Exception as exc:
        raise OSError(
            f"写入无损音轨失败（可能为路径超过 Windows 长度限制、磁盘空间不足或目录无权限）：{path} ({exc})"
        ) from exc
    return path


def _resolve_cli_entrypoint() -> List[str]:
    """通过当前环境的控制台 Python 调用 audio-separator 的命令行入口。"""
    py_exe = Path(sys.executable)
    if py_exe.name.lower() == "pythonw.exe":
        py_exe = py_exe.with_name("python.exe")
    # pip 生成的 Windows 启动器写入了安装时的 Python 绝对路径，便携目录移动后会失效。
    return [str(py_exe), "-m", "core.separator_cli"]


def build_separator_command(
    *,
    model_filename: str,
    input_file: Path,
    output_dir: Path,
    models_dir: Path,
    output_format: str,
    overlap: int,
    use_autocast: bool,
    low_vram_mode: bool,
    segment_size_override: int = 0,
    custom_output_names: Optional[Dict[str, str]] = None,
    single_stem: Optional[str] = None,
) -> List[str]:
    """构造传递给 audio-separator CLI 的标准化命令行参数列表。"""
    cmd = _resolve_cli_entrypoint() + [
        str(input_file),
        "--model_filename",
        model_filename,
        "--model_file_dir",
        str(models_dir),
        "--output_dir",
        str(output_dir),
        "--output_format",
        output_format.upper(),
        "--mdxc_overlap",
        str(overlap),
    ]

    if use_autocast:
        cmd.append("--use_autocast")

    eff_seg = int(segment_size_override) if segment_size_override > 0 else (512 if low_vram_mode else 0)
    if eff_seg > 0:
        cmd.extend(["--mdxc_override_model_segment_size", "--mdxc_segment_size", str(eff_seg)])

    if single_stem:
        cmd.extend(["--single_stem", str(single_stem)])

    if custom_output_names:
        cmd.extend(["--custom_output_names", json.dumps(custom_output_names, ensure_ascii=False)])

    return cmd


class SeparationRunner:
    """支持取消控制、分轨推理与各轨专精转 MIDI 的批量执行引擎。"""

    def __init__(self, base_dir: str | Path, models_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.models_dir = Path(models_dir)
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None

    def cancel(self) -> None:
        """请求立即中止当前批量作业并清理正在运行的推理子进程。"""
        self._cancel_event.set()
        with self._lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except OSError:
                pass

    def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise SeparationCancelledError("任务已被用户中止。")

    def _run_model_step(
        self,
        *,
        model_id: str,
        input_file: Path,
        target_dir: Path,
        output_format: str,
        overlap: int,
        use_autocast: bool,
        low_vram_mode: bool,
        segment_size_override: int,
        custom_output_names: Dict[str, str],
        log_cb: LogFn,
        single_stem: Optional[str] = None,
    ) -> Dict[str, Path]:
        """执行单次模型分离并返回 {custom_basename: actual_output_path} 映射。"""
        self._check_cancelled()
        target_dir.mkdir(parents=True, exist_ok=True)
        spec = MODEL_SPECS[model_id]

        if model_id == "subroformer_base":
            from core.subroformer import SubRoformerWriteError, separate

            try:
                return separate(
                    input_file, self.base_dir, get_model_status(model_id, self.models_dir).ckpt_path,
                    target_dir, custom_output_names, overlap, use_autocast, self._check_cancelled, log_cb,
                )
            except (SeparationCancelledError, SubRoformerWriteError):
                raise
            except (RuntimeError, ImportError, ValueError, OSError) as exc:
                if not get_model_status("leap_xe", self.models_dir).is_ready:
                    raise
                log_cb(f"    [人声] SubRoformer 推理失败，回退 Leap Xe：{exc}")
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._check_cancelled()
            spec = MODEL_SPECS["leap_xe"]

        # 上游会清理自定义文件名。使用稳定的临时文件名识别音轨，再按原歌名交付。
        engine_names = {stem: f"stem-{index}" for index, stem in enumerate(custom_output_names, start=1)}
        nonfinite = False
        last_error = ""

        def observe(line: str) -> None:
            nonlocal nonfinite, last_error
            last_error = model_error_line(line) or last_error
            if "Audio data must contain only finite values" in line:
                nonfinite = True
            log_cb(line)

        with tempfile.TemporaryDirectory(prefix="_sep_", dir=target_dir) as temp_dir:
            def run(directory: Path, autocast: bool) -> int:
                nonlocal last_error
                last_error = ""
                self._check_cancelled()
                cmd = build_separator_command(
                    model_filename=spec.filename,
                    input_file=input_file,
                    output_dir=directory,
                    models_dir=self.models_dir,
                    output_format=output_format,
                    overlap=overlap,
                    use_autocast=autocast,
                    low_vram_mode=low_vram_mode,
                    segment_size_override=segment_size_override,
                    custom_output_names=engine_names,
                    single_stem=single_stem,
                )
                code = self._run_separator_process(cmd, observe)
                self._check_cancelled()
                return code

            engine_dir = Path(temp_dir)
            log_cb(f"    启动模型：{spec.short_name} ({spec.filename})")
            return_code = run(engine_dir, use_autocast)
            if return_code and use_autocast and nonfinite:
                # 首次失败可能已有部分分轨落盘，重试只认独立目录中的文件。
                log_cb(f"    [分离] {spec.short_name} 检测到非有限音频数值，关闭混合精度重试一次。")
                engine_dir = engine_dir / "fp32"
                engine_dir.mkdir()
                return_code = run(engine_dir, False)
            if return_code != 0:
                reason = last_error or "请查看运行日志中的模型输出。"
                raise RuntimeError(
                    f"模型 {spec.short_name} 执行失败（退出码 {return_code}）。{reason}"
                )

            ext = output_format.lower()
            available = {p.stem: p for p in engine_dir.glob(f"*.{ext}") if p.is_file()}
            missing = [name for stem, name in custom_output_names.items() if engine_names[stem] not in available]
            if missing:
                expected = "、".join(missing)
                actual = "、".join(sorted(p.name for p in available.values())) or "无"
                detail = f"模型 {spec.short_name} 缺少预期音轨：{expected}。实际写出的文件：{actual}。"
                if len(missing) == len(engine_names):
                    raise FileNotFoundError(detail)
                log_cb(f"    [分离警告] {detail}")

            outputs: Dict[str, Path] = {}
            for stem, name in custom_output_names.items():
                source = available.get(engine_names[stem])
                if source is not None:
                    outputs[name] = source.replace(target_dir / f"{name}.{ext}")
            return outputs

    def _run_separator_process(self, cmd: List[str], log_cb: LogFn) -> int:
        """转发分离进程的原始输出，并保留取消控制。"""
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(self.base_dir),
            creationflags=creation_flags,
        )

        with self._lock:
            self._active_proc = proc

        try:
            assert proc.stdout is not None
            with proc.stdout:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line:
                        log_cb(f"      {line}")
                    if self._cancel_event.is_set():
                        self.cancel()
                        break
            return proc.wait()
        finally:
            with self._lock:
                self._active_proc = None

    def _export_final_audio(self, source_file: Path, dest_path: Path, target_format: str) -> Path:
        """按目标格式导出最终音轨；同格式直接原子移动，否则调用 ffmpeg 无损/高质量转码。"""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        src_ext = source_file.suffix.lstrip(".").upper()
        dst_ext = target_format.upper()

        if src_ext == dst_ext:
            if source_file.resolve() != dest_path.resolve():
                shutil.move(str(source_file), str(dest_path))
            return dest_path

        ffmpeg_exe = configure_ffmpeg_env(self.base_dir)
        if ffmpeg_exe is None:
            raise RuntimeError("未找到 FFmpeg 运行时，无法进行格式转换。")

        cmd = [str(ffmpeg_exe), "-y", "-i", str(source_file)]
        if dst_ext == "MP3":
            cmd.extend(["-codec:a", "libmp3lame", "-b:a", "320k"])
        elif dst_ext == "FLAC":
            cmd.extend(["-codec:a", "flac"])
        else:
            cmd.extend(["-codec:a", "pcm_s16le"])
        cmd.append(str(dest_path))

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg 导出失败 ({dest_path.name}): {res.stdout}")
        return dest_path

    def _merge_accompaniment(
        self,
        stem_files: List[Path],
        output_path: Path,
        output_format: str,
        log_cb: LogFn,
    ) -> Optional[Path]:
        """将多条乐器分轨叠加合成为完整纯伴奏音轨。"""
        valid_files = [p for p in stem_files if p.is_file()]
        if not valid_files:
            log_cb("    [提示] 未找到可合并的乐器分轨，跳过伴奏合成。")
            return None

        configure_ffmpeg_env(self.base_dir)
        from pydub import AudioSegment

        log_cb(f"    正在合成 {len(valid_files)} 条乐器轨为完整纯伴奏...")
        combined = AudioSegment.from_file(str(valid_files[0]))
        for extra_file in valid_files[1:]:
            seg = AudioSegment.from_file(str(extra_file))
            if len(seg) > len(combined):
                combined = combined + AudioSegment.silent(duration=len(seg) - len(combined))
            elif len(seg) < len(combined):
                seg = seg + AudioSegment.silent(duration=len(combined) - len(seg))
            combined = combined.overlay(seg)

        fmt = output_format.lower()
        export_kwargs = {"format": fmt}
        if fmt == "mp3":
            export_kwargs["bitrate"] = "320k"

        combined.export(str(output_path), **export_kwargs)
        log_cb(f"    [+] 已输出合成纯伴奏: {output_path.name}")
        return output_path

    def _run_leap_stage(
        self,
        *,
        song_stem: str,
        input_file: Path,
        stage_dir: Path,
        track_dir: Path,
        config: SeparationConfig,
        vocal_tag: str,
        lossless_stage: bool,
        log_cb: LogFn,
    ) -> Tuple[Path, Path, List[Path]]:
        """执行人声与伴奏分离，返回中间轨及已导出的文件。"""
        ext = config.output_format.lower()
        stage_fmt = "WAV" if (lossless_stage and config.output_format == "MP3") else config.output_format
        use_short_stage = stage_dir.resolve() != track_dir.resolve()
        names = (
            {"vocals": "vocals", "other": "inst"}
            if use_short_stage
            else {
                "vocals": f"{song_stem}_({vocal_tag})",
                "other": f"{song_stem}_(Instrumental)",
            }
        )
        out_map = self._run_model_step(
            model_id=vocal_separator_id(self.models_dir),
            input_file=input_file,
            target_dir=stage_dir,
            output_format=stage_fmt,
            overlap=config.overlap,
            use_autocast=config.use_autocast,
            low_vram_mode=config.low_vram_mode,
            segment_size_override=config.segment_size_override,
            custom_output_names=names,
            log_cb=log_cb,
        )
        missing = [name for name in names.values() if name not in out_map]
        if missing:
            raise FileNotFoundError(f"未生成人声分离所需的音轨：{'、'.join(missing)}。")
        voc_stage = out_map[names["vocals"]]
        inst_stage = out_map[names["other"]]

        final_voc = self._export_final_audio(
            voc_stage,
            track_dir / f"{song_stem}_({vocal_tag}).{ext}",
            config.output_format,
        )
        final_inst = self._export_final_audio(
            inst_stage,
            track_dir / f"{song_stem}_(Instrumental).{ext}",
            config.output_format,
        )
        voc_for_next = voc_stage if voc_stage.is_file() else final_voc
        inst_for_next = inst_stage if inst_stage.is_file() else final_inst
        return voc_for_next, inst_for_next, [final_voc, final_inst]

    def _run_karaoke_stage(
        self,
        *,
        song_stem: str,
        input_file: Path,
        track_dir: Path,
        config: SeparationConfig,
        log_cb: LogFn,
    ) -> List[Path]:
        """执行 Karaoke BS-Roformer Anvuew 主唱/和声精细拆分。"""
        names = {
            "Vocals": f"{song_stem}_(主唱干声_Lead)",
            "Instrumental": f"{song_stem}_(和声_Backing)",
        }
        out_map = self._run_model_step(
            model_id="karaoke_anvuew",
            input_file=input_file,
            target_dir=track_dir,
            output_format=config.output_format,
            overlap=config.overlap,
            use_autocast=config.use_autocast,
            low_vram_mode=config.low_vram_mode,
            segment_size_override=config.segment_size_override,
            custom_output_names=names,
            log_cb=log_cb,
        )
        return list(out_map.values())

    def _run_sw_instruments_stage(
        self,
        *,
        song_stem: str,
        input_file: Path,
        stage_dir: Path,
        track_dir: Path,
        config: SeparationConfig,
        log_cb: LogFn,
    ) -> Tuple[List[Path], Optional[Path], Optional[Path]]:
        """执行 SW-Fixed 并提取 5 条乐器分轨；若启用 Other 细拆则保留无损 Other（及可选 Bass）供投影。"""
        ext = config.output_format.lower()
        refine = config.refine_other_stems and config.mode_id in OTHER_REFINE_SUPPORTED_MODES
        stage_fmt = "WAV" if (refine and config.output_format == "MP3") else config.output_format
        role_labels = (
            ("vocals", "Vocals_SW_Debug"),
            ("bass", "Bass"),
            ("drums", "Drums"),
            ("guitar", "Guitar"),
            ("piano", "Piano"),
            ("other", "Other"),
        )
        use_short_stage = stage_dir.resolve() != track_dir.resolve()
        names = (
            {role: ("sw_vocals" if role == "vocals" else role) for role, _ in role_labels}
            if use_short_stage
            else {role: f"{song_stem}_({label})" for role, label in role_labels}
        )
        out_map = self._run_model_step(
            model_id="sw_fixed",
            input_file=input_file,
            target_dir=stage_dir,
            output_format=stage_fmt,
            overlap=config.overlap,
            use_autocast=config.use_autocast,
            low_vram_mode=config.low_vram_mode,
            segment_size_override=config.segment_size_override,
            custom_output_names=names,
            log_cb=log_cb,
        )

        generated: List[Path] = []
        other_stage_path: Optional[Path] = None
        bass_stage_path: Optional[Path] = None

        for role, stem_label in (
            ("bass", "Bass"),
            ("drums", "Drums"),
            ("guitar", "Guitar"),
            ("piano", "Piano"),
            ("other", "Other"),
        ):
            key = names[role]
            if key not in out_map or not out_map[key].is_file():
                continue
            src_path = out_map[key]
            if refine and stem_label == "Other":
                other_stage_path = src_path
                continue
            if refine and config.symphonic_merge_bass and stem_label == "Bass":
                bass_stage_path = src_path
                continue
            dst = self._export_final_audio(
                src_path,
                track_dir / f"{song_stem}_({stem_label}).{ext}",
                config.output_format,
            )
            generated.append(dst)

        debug_key = names["vocals"]
        if config.keep_debug_stems and debug_key in out_map and out_map[debug_key].is_file():
            debug_suffix = "残余人声对照" if config.hybrid_strategy == "cascade" else "SW人声参考"
            dst = self._export_final_audio(
                out_map[debug_key],
                track_dir / f"{song_stem}_({debug_suffix}).{ext}",
                config.output_format,
            )
            generated.append(dst)

        return generated, other_stage_path, bass_stage_path

    def _run_single_stem_with_optional_tta(
        self,
        *,
        model_id: str,
        primary_stem: str,
        output_basename: str,
        input_file: Path,
        stage_dir: Path,
        overlap: int,
        use_autocast: bool,
        low_vram_mode: bool,
        segment_size_override: int,
        use_tta: bool,
        log_cb: LogFn,
    ) -> Path:
        """运行单目标分离模型（如 Bowed Strings V2 / Wind Mega-53），可选声道互换+反相 TTA 平均。"""
        short_tag = (
            "s"
            if model_id == "bowed_strings"
            else ("w" if model_id == "wind_mega53" else hashlib.sha1(model_id.encode("utf-8")).hexdigest()[:4])
        )
        pass1_dir = stage_dir / f"{short_tag}1"
        out1 = self._run_model_step(
            model_id=model_id,
            input_file=input_file,
            target_dir=pass1_dir,
            output_format="WAV",
            overlap=overlap,
            use_autocast=use_autocast,
            low_vram_mode=low_vram_mode,
            segment_size_override=segment_size_override,
            custom_output_names={primary_stem: output_basename},
            single_stem=primary_stem,
            log_cb=log_cb,
        )
        p1_path = out1.get(output_basename)
        if p1_path is None or not p1_path.is_file():
            raise RuntimeError(f"模型 {MODEL_SPECS[model_id].short_name} 未生成预期音轨：{output_basename}")

        if not use_tta:
            return p1_path

        self._check_cancelled()
        log_cb(f"    [TTA] {MODEL_SPECS[model_id].short_name} 启用声道翻转 + 反相二次推理平均...")
        orig_audio, orig_sr = _read_stereo_audio_for_projection(input_file, self.base_dir)
        tta_in_audio = -orig_audio[:, ::-1] if orig_audio.shape[1] >= 2 else -orig_audio
        tta_in_path = stage_dir / f"{short_tag}_t.wav"
        _write_lossless_wav(tta_in_path, tta_in_audio, orig_sr)

        pass2_dir = stage_dir / f"{short_tag}2"
        out2 = self._run_model_step(
            model_id=model_id,
            input_file=tta_in_path,
            target_dir=pass2_dir,
            output_format="WAV",
            overlap=overlap,
            use_autocast=use_autocast,
            low_vram_mode=low_vram_mode,
            segment_size_override=segment_size_override,
            custom_output_names={primary_stem: output_basename},
            single_stem=primary_stem,
            log_cb=log_cb,
        )
        p2_path = out2.get(output_basename)
        if p2_path is None or not p2_path.is_file():
            return p1_path

        a1, sr1 = _read_stereo_audio_for_projection(p1_path, self.base_dir)
        a2, _ = _read_stereo_audio_for_projection(p2_path, self.base_dir)
        a2_restored = -a2[:, ::-1] if a2.shape[1] >= 2 else -a2
        n_min = min(a1.shape[0], a2_restored.shape[0])
        avg = 0.5 * (a1[:n_min] + a2_restored[:n_min])
        avg_path = stage_dir / f"{short_tag}_avg.wav"
        return _write_lossless_wav(avg_path, avg, sr1)

    def _run_other_refinement_stage(
        self,
        *,
        song_stem: str,
        in_domain_input: Path,
        other_stage_path: Path,
        bass_stage_path: Optional[Path],
        stage_dir: Path,
        track_dir: Path,
        output_format: str,
        overlap: int,
        use_autocast: bool,
        low_vram_mode: bool,
        segment_size_override: int,
        use_tta: bool,
        symphonic_merge_bass: bool,
        log_cb: LogFn,
        mix_audio_path: Optional[Path] = None,
        on_strings_step: Optional[Callable[[], None]] = None,
        on_wind_step: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Path]:
        """在完整伴奏（In-Domain）上提取弓弦乐与管乐，经复数谱 Wiener 软投影锁回 Other 母轨。"""
        if on_strings_step:
            on_strings_step()
        log_cb("    [Other 细拆 1/2] 在纯净伴奏上满血提取弓弦乐 (Bowed Strings V2)...")
        strings_raw_path = self._run_single_stem_with_optional_tta(
            model_id="bowed_strings",
            primary_stem="strings",
            output_basename="strings_raw",
            input_file=in_domain_input,
            stage_dir=stage_dir,
            overlap=overlap,
            use_autocast=use_autocast,
            low_vram_mode=low_vram_mode,
            segment_size_override=segment_size_override,
            use_tta=use_tta,
            log_cb=log_cb,
        )

        if on_wind_step:
            on_wind_step()
        log_cb("    [Other 细拆 2/2] 在纯净伴奏上满血提取管乐总轨 (Wind Mega-53)...")
        wind_raw_path = self._run_single_stem_with_optional_tta(
            model_id="wind_mega53",
            primary_stem="wind",
            output_basename="wind_raw",
            input_file=in_domain_input,
            stage_dir=stage_dir,
            overlap=overlap,
            use_autocast=use_autocast,
            low_vram_mode=low_vram_mode,
            segment_size_override=segment_size_override,
            use_tta=use_tta,
            log_cb=log_cb,
        )

        self._check_cancelled()
        log_cb("    [相位投影] 执行复数谱 Wiener 软掩码投影：Strings + Wind + Synth_Misc ≡ Other")
        other_audio, sr = _read_stereo_audio_for_projection(other_stage_path, self.base_dir)
        if symphonic_merge_bass and bass_stage_path is not None and bass_stage_path.is_file():
            import numpy as np

            bass_audio, _ = _read_stereo_audio_for_projection(bass_stage_path, self.base_dir)
            n_max = max(other_audio.shape[0], bass_audio.shape[0])
            if other_audio.shape[0] < n_max:
                other_audio = np.pad(other_audio, ((0, n_max - other_audio.shape[0]), (0, 0)))
            if bass_audio.shape[0] < n_max:
                bass_audio = np.pad(bass_audio, ((0, n_max - bass_audio.shape[0]), (0, 0)))
            if bass_audio.shape[1] != other_audio.shape[1]:
                bass_audio = np.repeat(bass_audio[:, :1], other_audio.shape[1], axis=1)
            other_audio = other_audio + bass_audio
            log_cb("    [交响模式] 已将 Bass 与 Other 合并投影，低音弦乐（大提琴/低音提琴）将完整归入 Strings。")

        strings_raw, _ = _read_stereo_audio_for_projection(strings_raw_path, self.base_dir)
        wind_raw, _ = _read_stereo_audio_for_projection(wind_raw_path, self.base_dir)

        ref_audio = None
        ref_path = mix_audio_path if (mix_audio_path is not None and mix_audio_path.is_file()) else in_domain_input
        if ref_path is not None and ref_path.is_file():
            try:
                ref_audio, ref_sr = _read_stereo_audio_for_projection(ref_path, self.base_dir)
                if ref_sr != sr and ref_sr > 0 and sr > 0:
                    import soxr

                    ref_audio = soxr.resample(ref_audio, ref_sr, sr).astype("float32")
            except Exception:
                ref_audio = None

        presence_diag: Dict[str, Any] = {}
        strings_out, wind_out, synth_misc_out = project_other_stems_wiener(
            other_audio,
            strings_raw,
            wind_raw,
            power=2.0,
            n_fft=2048,
            hop_length=512,
            reference_audio=ref_audio,
            sr=sr,
            adaptive_presence_gate=True,
            diagnostics_out=presence_diag,
        )
        if presence_diag:
            if not presence_diag.get("wind_present", True) and presence_diag.get("wind_reason"):
                log_cb(f"    [防撕裂门控·管乐] {presence_diag['wind_reason']}")
            if not presence_diag.get("strings_present", True) and presence_diag.get("strings_reason"):
                log_cb(f"    [防撕裂门控·弦乐] {presence_diag['strings_reason']}")

        ext = output_format.lower()
        exported: Dict[str, Path] = {}
        for key, label, arr in (
            ("strings", "Strings", strings_out),
            ("wind", "Wind", wind_out),
            ("synth_misc", "Synth_Misc", synth_misc_out),
        ):
            tmp_wav = _write_lossless_wav(stage_dir / f"{key}_proj.wav", arr, sr)
            final_path = self._export_final_audio(
                tmp_wav,
                track_dir / f"{song_stem}_({label}).{ext}",
                output_format,
            )
            exported[key] = final_path
            log_cb(f"    [+] 已输出细拆音轨：{final_path.name}")

        return exported

    def _run_midi_transcription_stage(
        self,
        *,
        song_stem: str,
        generated_stems: List[Path],
        track_dir: Path,
        config: SeparationConfig,
        log_cb: LogFn,
        source_audio_path: Optional[Path] = None,
    ) -> List[Path]:
        """根据分离出的音轨与用户选择的转写目标，调用各轨专精/通用模型导出 MIDI 乐谱。"""
        self._check_cancelled()
        targets = set(t.lower() for t in config.midi_targets)
        midi_dir = track_dir / "midi"
        midi_dir.mkdir(parents=True, exist_ok=True)

        # 筛选需转写的音轨：若同时存在主唱干声与总人声，优先转主唱干声和和声，避免重复
        role_candidates: List[Tuple[str, Path]] = []
        roles_present = {classify_stem_role(p.name) for p in generated_stems}
        has_split_vocals = ("lead_vocals" in roles_present) or ("backing_vocals" in roles_present)

        for stem_path in generated_stems:
            role = classify_stem_role(stem_path.name)
            if role == "diagnostic" or (role == "full_mix" and config.mode_id not in ("vocal_inst", "lead_backing")):
                continue
            if role == "vocals" and has_split_vocals:
                continue
            # 检查是否匹配用户勾选的目标类别
            match_key = (
                "vocals"
                if role in ("vocals", "lead_vocals", "backing_vocals")
                else (
                    "other"
                    if role == "synth_misc"
                    else (
                        "other"
                        if role == "full_mix" and "other" in targets and "piano" not in roles_present
                        else role
                    )
                )
            )
            if role == "full_mix" and config.mode_id == "vocal_inst" and "other" in targets:
                match_key = "other"
            if match_key in targets or role in targets:
                role_candidates.append((role, stem_path))

        if not role_candidates:
            log_cb("    [MIDI] 当前分离模式未产生勾选目标对应音轨，跳过 MIDI 转写。")
            return []

        # 在原曲混音上统一分析一次全局主节拍，所有分轨与总谱严格共享同一拍速网格
        reference = MixReference(source_audio_path, self.base_dir) if source_audio_path else None
        master_tempo = (
            estimate_audio_master_tempo(
                source_audio_path,
                reference=reference,
                models_dir=self.models_dir,
                base_dir=self.base_dir,
                log_cb=log_cb,
            )
            if source_audio_path is not None and source_audio_path.is_file()
            else None
        )

        with score_directory(midi_dir, config.palette) as score_dir:
            exported_midis: List[Tuple[str, Path]] = []
            stem_audio_map: Dict[str, Path] = {}
            for role, stem_path in role_candidates:
                self._check_cancelled()
                out_mid = score_dir / f"{stem_path.stem}.mid"
                try:
                    written = transcribe_stem_to_midi(
                        audio_path=stem_path,
                        stem_role=role,
                        out_midi_path=out_mid,
                        models_dir=self.models_dir,
                        base_dir=self.base_dir,
                        precision=config.precision,
                        palette=config.palette,
                        muscriptor_variant=config.muscriptor_variant,
                        game_language=config.game_language,
                        piano_pedal_mode=config.piano_pedal_mode,
                        tempo_grid=master_tempo,
                        reference_mix_path=reference,
                        log_cb=log_cb,
                    )
                    exported_midis.append((role, written))
                    stem_audio_map[role] = stem_path
                    log_cb(f"    [MIDI +] 已导出乐谱：{written.name}")
                except FileNotFoundError as exc:
                    log_cb(f"    [MIDI 跳过] {stem_path.name}: {exc}")

            out_files = [p for _, p in exported_midis]
            if config.midi_merge_score and len(exported_midis) >= 2:
                merged_path = score_dir / f"{song_stem}_(Full_Score).mid"
                merged = merge_midi_files(
                    exported_midis,
                    merged_path,
                    tempo_grid=master_tempo,
                    stem_audio_paths=stem_audio_map,
                    mix_audio_path=source_audio_path if (source_audio_path and source_audio_path.is_file()) else None,
                    prepared_stems=True,
                    palette=config.palette,
                    score_reviewer=make_score_reviewer(
                        source_audio_path, self.models_dir, self.base_dir, log_cb, self._check_cancelled,
                        reference=reference,
                    ),
                )
                if merged is not None:
                    out_files.append(merged)
                    log_cb(f"    [MIDI +] 已合成多轨总谱：{merged.name}")

            return apply_palette(out_files, config.palette, log_cb, midi_dir)

    def run_batch(
        self,
        config: SeparationConfig,
        log_cb: LogFn,
        progress_cb: Optional[ProgressFn] = None,
        track_done_cb: Optional[TrackDoneFn] = None,
    ) -> List[TrackResult]:
        """校验模型并按配置依次处理全部输入音频文件。"""
        self._cancel_event.clear()

        if not config.input_files:
            raise ValueError("未提供任何待处理的音频文件。")

        missing = get_missing_models_for_mode(
            config.mode_id,
            self.models_dir,
            skip_vocal_extract=config.skip_vocal_extract,
            refine_other_stems=config.refine_other_stems,
        )
        if missing:
            missing_names = "、".join(m.filename for m in missing)
            raise RuntimeError(
                f"当前模式所需模型尚未就绪，请先下载或导入：{missing_names}"
            )

        configure_ffmpeg_env(self.base_dir)
        auto_register_models(self.models_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        step_labels = describe_pipeline_steps(config)
        total_tracks = len(config.input_files)
        total_steps = len(step_labels)
        total_units = max(total_tracks * total_steps, 1)
        results: List[TrackResult] = []

        mode_spec = WORKFLOW_MODES[config.mode_id]
        seg_text = f"分段={config.segment_size_override}" if config.segment_size_override > 0 else ("分段=512" if config.low_vram_mode else "原生大窗")
        log_cb(f"开始执行工作流：{mode_spec.title} | 共 {total_tracks} 个音频文件")
        log_cb(
            f"输出格式：{config.output_format} | Overlap：{config.overlap} | "
            f"精度：{config.precision} ({'混合精度开' if config.use_autocast else 'FP32'}) | {seg_text}"
            + (" | Other 细拆(弦/管/合成器)：开" if (config.refine_other_stems and config.mode_id in OTHER_REFINE_SUPPORTED_MODES) else "")
            + (" | TTA：开" if (config.refine_other_stems and config.other_refine_tta) else "")
            + (" | 联动转 MIDI：开" if config.enable_midi else "")
        )

        # 用户的有损交付格式不得成为联动转谱、分轨再分离或投影的输入。
        deliver_mp3 = config.enable_midi and config.output_format.upper() == "MP3"
        if deliver_mp3:
            config = replace(config, output_format="WAV")
            log_cb("联动转谱使用临时无损分轨，交付音频仍为 MP3。")

        for track_idx, input_path in enumerate(config.input_files, start=1):
            self._check_cancelled()
            t0 = time.monotonic()
            song_stem = _fit_song_stem(
                config.output_dir,
                input_path.stem,
                reserved_rel_len=36,
                deliver_mp3_temp=deliver_mp3,
            )
            track_dir = config.output_dir / song_stem
            output_dir = track_dir
            stage_dir, tmp_root = _make_stage_dir(config.output_dir)
            if deliver_mp3:
                track_dir = stage_dir / "l"
                track_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            ext = config.output_format.lower()

            log_cb("")
            log_cb(f"=== [{track_idx}/{total_tracks}] 处理文件：{input_path.name} ===")
            if song_stem != input_path.stem:
                log_cb(f"    [路径保护] 文件名较长，输出目录与分轨前缀已安全缩短为：{song_stem}")

            def emit_step(step_no: int) -> None:
                if progress_cb:
                    done_units = (track_idx - 1) * total_steps + (step_no - 1)
                    pct = int((done_units / total_units) * 100)
                    progress_cb(
                        BatchProgress(
                            overall_percent=min(pct, 99),
                            track_index=track_idx,
                            total_tracks=total_tracks,
                            step_index=step_no,
                            total_steps=total_steps,
                            track_name=input_path.name,
                            stage_title=step_labels[step_no - 1],
                        )
                    )

            generated: List[Path] = []
            try:
                effective_input = _prepare_short_input_path(input_path, stage_dir, log_cb)
                if config.mode_id == "vocal_inst":
                    emit_step(1)
                    _, _, exported = self._run_leap_stage(
                        song_stem=song_stem,
                        input_file=effective_input,
                        stage_dir=track_dir,
                        track_dir=track_dir,
                        config=config,
                        vocal_tag="Vocals",
                        lossless_stage=False,
                        log_cb=log_cb,
                    )
                    generated.extend(exported)

                elif config.mode_id == "six_stem_direct":
                    emit_step(1)
                    refine_direct = config.refine_other_stems
                    sw_target_dir = stage_dir if refine_direct else track_dir
                    sw_stage_fmt = "WAV" if (refine_direct and config.output_format == "MP3") else config.output_format
                    direct_roles = (
                        ("vocals", "Vocals"),
                        ("bass", "Bass"),
                        ("drums", "Drums"),
                        ("guitar", "Guitar"),
                        ("piano", "Piano"),
                        ("other", "Other"),
                    )
                    names = (
                        {role: ("sw_vocals" if role == "vocals" else role) for role, _ in direct_roles}
                        if refine_direct
                        else {role: f"{song_stem}_({label})" for role, label in direct_roles}
                    )
                    out_map = self._run_model_step(
                        model_id="sw_fixed",
                        input_file=effective_input,
                        target_dir=sw_target_dir,
                        output_format=sw_stage_fmt,
                        overlap=config.overlap,
                        use_autocast=config.use_autocast,
                        low_vram_mode=config.low_vram_mode,
                        segment_size_override=config.segment_size_override,
                        custom_output_names=names,
                        log_cb=log_cb,
                    )

                    inst_sources = [
                        out_map[names[role]]
                        for role in ("bass", "drums", "guitar", "piano", "other")
                        if names[role] in out_map
                    ]

                    if refine_direct:
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        # 先用 5 条乐器轨合成无损纯伴奏作为弦乐/管乐 In-Domain 满血推理输入
                        in_domain_wav = self._merge_accompaniment(
                            inst_sources,
                            stage_dir / "inst_stage.wav",
                            "WAV",
                            log_cb=log_cb,
                        )
                        step_cursor = 1
                        if config.merge_accompaniment:
                            step_cursor += 1
                            emit_step(step_cursor)
                            if in_domain_wav is not None and in_domain_wav.is_file():
                                merged_dst = track_dir / f"{song_stem}_(Instrumental_Merged).{ext}"
                                if config.output_format.upper() == "WAV":
                                    shutil.copy2(str(in_domain_wav), str(merged_dst))
                                else:
                                    self._export_final_audio(in_domain_wav, merged_dst, config.output_format)
                                generated.append(merged_dst)

                        for role, stem_label in (
                            ("vocals", "Vocals"),
                            ("bass", "Bass"),
                            ("drums", "Drums"),
                            ("guitar", "Guitar"),
                            ("piano", "Piano"),
                        ):
                            key = names[role]
                            if key not in out_map or not out_map[key].is_file():
                                continue
                            if config.symphonic_merge_bass and stem_label == "Bass":
                                continue
                            generated.append(
                                self._export_final_audio(
                                    out_map[key],
                                    track_dir / f"{song_stem}_({stem_label}).{ext}",
                                    config.output_format,
                                )
                            )

                        other_p = out_map.get(names["other"])
                        bass_p = out_map.get(names["bass"]) if config.symphonic_merge_bass else None
                        if other_p is not None and other_p.is_file():
                            refined = self._run_other_refinement_stage(
                                song_stem=song_stem,
                                in_domain_input=in_domain_wav or effective_input,
                                mix_audio_path=effective_input,
                                other_stage_path=other_p,
                                bass_stage_path=bass_p,
                                stage_dir=stage_dir,
                                track_dir=track_dir,
                                output_format=config.output_format,
                                overlap=config.overlap,
                                use_autocast=config.use_autocast,
                                low_vram_mode=config.low_vram_mode,
                                segment_size_override=config.segment_size_override,
                                use_tta=config.other_refine_tta,
                                symphonic_merge_bass=config.symphonic_merge_bass,
                                log_cb=log_cb,
                                on_strings_step=lambda sc=step_cursor + 1: emit_step(sc),
                                on_wind_step=lambda sc=step_cursor + 2: emit_step(sc),
                            )
                            generated.extend(refined.values())
                    else:
                        generated.extend(out_map.values())
                        if config.merge_accompaniment:
                            emit_step(2)
                            merged = self._merge_accompaniment(
                                inst_sources,
                                track_dir / f"{song_stem}_(Instrumental_Merged).{ext}",
                                config.output_format,
                                log_cb=log_cb,
                            )
                            if merged:
                                generated.append(merged)

                elif config.mode_id == "six_stem_hybrid":
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    is_cascade = config.hybrid_strategy == "cascade"
                    emit_step(1)
                    _, inst_stage, exported = self._run_leap_stage(
                        song_stem=song_stem,
                        input_file=effective_input,
                        stage_dir=stage_dir,
                        track_dir=track_dir,
                        config=config,
                        vocal_tag="Vocals",
                        lossless_stage=(is_cascade or config.refine_other_stems),
                        log_cb=log_cb,
                    )
                    generated.extend(exported)

                    emit_step(2)
                    sw_input = inst_stage if is_cascade else effective_input
                    sw_gen, other_stage, bass_stage = self._run_sw_instruments_stage(
                        song_stem=song_stem,
                        input_file=sw_input,
                        stage_dir=stage_dir,
                        track_dir=track_dir,
                        config=config,
                        log_cb=log_cb,
                    )
                    generated.extend(sw_gen)

                    if config.refine_other_stems and other_stage is not None and other_stage.is_file():
                        refined = self._run_other_refinement_stage(
                            song_stem=song_stem,
                            in_domain_input=inst_stage,
                            mix_audio_path=effective_input,
                            other_stage_path=other_stage,
                            bass_stage_path=bass_stage,
                            stage_dir=stage_dir,
                            track_dir=track_dir,
                            output_format=config.output_format,
                            overlap=config.overlap,
                            use_autocast=config.use_autocast,
                            low_vram_mode=config.low_vram_mode,
                            segment_size_override=config.segment_size_override,
                            use_tta=config.other_refine_tta,
                            symphonic_merge_bass=config.symphonic_merge_bass,
                            log_cb=log_cb,
                            on_strings_step=lambda: emit_step(3),
                            on_wind_step=lambda: emit_step(4),
                        )
                        generated.extend(refined.values())

                elif config.mode_id == "lead_backing":
                    if config.skip_vocal_extract:
                        emit_step(1)
                        generated.extend(
                            self._run_karaoke_stage(
                                song_stem=song_stem,
                                input_file=effective_input,
                                track_dir=track_dir,
                                config=config,
                                log_cb=log_cb,
                            )
                        )
                    else:
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        emit_step(1)
                        voc_stage, _, exported = self._run_leap_stage(
                            song_stem=song_stem,
                            input_file=effective_input,
                            stage_dir=stage_dir,
                            track_dir=track_dir,
                            config=config,
                            vocal_tag="Vocals_All",
                            lossless_stage=True,
                            log_cb=log_cb,
                        )
                        generated.extend(exported)

                        emit_step(2)
                        generated.extend(
                            self._run_karaoke_stage(
                                song_stem=song_stem,
                                input_file=voc_stage,
                                track_dir=track_dir,
                                config=config,
                                log_cb=log_cb,
                            )
                        )

                elif config.mode_id == "full_flagship":
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    emit_step(1)
                    voc_stage, inst_stage, exported = self._run_leap_stage(
                        song_stem=song_stem,
                        input_file=effective_input,
                        stage_dir=stage_dir,
                        track_dir=track_dir,
                        config=config,
                        vocal_tag="Vocals_All",
                        lossless_stage=True,
                        log_cb=log_cb,
                    )
                    generated.extend(exported)

                    emit_step(2)
                    generated.extend(
                        self._run_karaoke_stage(
                            song_stem=song_stem,
                            input_file=voc_stage,
                            track_dir=track_dir,
                            config=config,
                            log_cb=log_cb,
                        )
                    )

                    emit_step(3)
                    sw_input = inst_stage if config.hybrid_strategy == "cascade" else effective_input
                    sw_gen, other_stage, bass_stage = self._run_sw_instruments_stage(
                        song_stem=song_stem,
                        input_file=sw_input,
                        stage_dir=stage_dir,
                        track_dir=track_dir,
                        config=config,
                        log_cb=log_cb,
                    )
                    generated.extend(sw_gen)

                    if config.refine_other_stems and other_stage is not None and other_stage.is_file():
                        refined = self._run_other_refinement_stage(
                            song_stem=song_stem,
                            in_domain_input=inst_stage,
                            mix_audio_path=effective_input,
                            other_stage_path=other_stage,
                            bass_stage_path=bass_stage,
                            stage_dir=stage_dir,
                            track_dir=track_dir,
                            output_format=config.output_format,
                            overlap=config.overlap,
                            use_autocast=config.use_autocast,
                            low_vram_mode=config.low_vram_mode,
                            segment_size_override=config.segment_size_override,
                            use_tta=config.other_refine_tta,
                            symphonic_merge_bass=config.symphonic_merge_bass,
                            log_cb=log_cb,
                            on_strings_step=lambda: emit_step(4),
                            on_wind_step=lambda: emit_step(5),
                        )
                        generated.extend(refined.values())

                else:
                    raise ValueError(f"未知的工作流模式: {config.mode_id}")

                if config.enable_midi:
                    inputs = list(generated)
                    if deliver_mp3:
                        # 转谱失败时仍保留已完成的分离成果。
                        generated = []
                        for wav in inputs:
                            self._check_cancelled()
                            generated.append(self._export_final_audio(wav, output_dir / f"{wav.stem}.mp3", "MP3"))
                    emit_step(len(step_labels))
                    midi_files = self._run_midi_transcription_stage(
                        song_stem=song_stem,
                        generated_stems=inputs,
                        track_dir=output_dir,
                        config=config,
                        log_cb=log_cb,
                        source_audio_path=effective_input,
                    )
                    generated.extend(midi_files)

            finally:
                _cleanup_stage_dir(stage_dir, tmp_root)

            elapsed = time.monotonic() - t0
            log_cb(f"[+] 完成《{input_path.name}》，共输出 {len(generated)} 个文件，用时 {elapsed:.1f}s")
            track_res = TrackResult(
                input_file=input_path,
                track_output_dir=output_dir,
                generated_files=tuple(generated),
                elapsed_seconds=elapsed,
            )
            results.append(track_res)
            if track_done_cb:
                track_done_cb(track_res)

        if progress_cb:
            progress_cb(
                BatchProgress(
                    overall_percent=100,
                    track_index=total_tracks,
                    total_tracks=total_tracks,
                    step_index=total_steps,
                    total_steps=total_steps,
                    track_name=config.input_files[-1].name,
                    stage_title="全部作业执行完成",
                )
            )

        return results

    def run_direct_midi_batch(
        self,
        config: DirectMidiConfig,
        log_cb: LogFn,
        progress_cb: Optional[ProgressFn] = None,
        track_done_cb: Optional[TrackDoneFn] = None,
    ) -> List[TrackResult]:
        """一键转 MIDI 引擎：
        - target_profile=='auto' 且未跳过分轨（默认推荐）：先用人声模型与 SW-Fixed 做六轨分离，
          再将各轨分别路由至对应领域唯一最佳 SOTA（人声→GAME、钢琴→Transkun V2、鼓组→Dettato、吉他/贝斯/其他→MuScriptor），
          最后合成多轨对齐总谱 Full_Score_SOTA.mid；
        - 单乐器模式或勾选跳过分轨：直接调用对应 SOTA / 兜底模型转写。
        """
        self._cancel_event.clear()
        if not config.input_files:
            raise ValueError("未提供任何待转写的音频文件。")

        fusion = config.target_profile == "fusion"
        if fusion and config.skip_separation:
            raise ValueError("联合转谱需要分轨，不能同时跳过分轨。")
        missing = get_missing_models_for_direct_midi(
            config.target_profile,
            self.models_dir,
            skip_separation=config.skip_separation,
            refine_other_stems=config.refine_other_stems,
            muscriptor_variant=config.muscriptor_variant,
        )
        if missing:
            missing_names = "、".join(m.filename for m in missing)
            raise RuntimeError(
                f"当前转 MIDI 模式所需模型尚未就绪，请先下载或导入：{missing_names}"
            )

        configure_ffmpeg_env(self.base_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        total = len(config.input_files)
        results: List[TrackResult] = []
        auto_sota_mode = (config.target_profile in STEM_SCORE_PROFILES) and (not config.skip_separation)
        tempo_mode = TEMPO_MODE_FOLLOW if config.follow_beats else TEMPO_MODE_STEADY

        if auto_sota_mode:
            if fusion:
                log_cb("联合转谱 · 先分轨记谱，再用整曲速写复核总谱。")
            auto_register_models(self.models_dir)
            refine_desc = "8 轨全曲风（含弦乐/管乐细拆）" if config.refine_other_stems else "高纯六轨分离"
            log_cb(
                f"开始执行「全曲一键 SOTA 转 MIDI」（{refine_desc} → 各轨最佳专精路由）| "
                f"精度：{config.precision} | 共 {total} 个音频文件"
            )
            if config.refine_other_stems:
                log_cb(
                    "    路由规则：人声→GAME v1.0.3 · 钢琴→Transkun V2 · 鼓组→Dettato / ADTOF · "
                    "吉他/贝斯/弓弦乐/管乐/合成器杂项→MuScriptor 分组锁白名单"
                )
            else:
                log_cb(
                    "    路由规则：人声→GAME v1.0.3 · 钢琴→Transkun V2 · 鼓组→Dettato / ADTOF · 吉他/贝斯/其他→MuScriptor"
                )
        else:
            mode_note = {"auto": "整曲直转 · MuScriptor", "dettato": "整曲速写 · Dettato"}.get(
                config.target_profile, f"单轨专精直转({config.target_profile})"
            )
            log_cb(
                f"开始执行转 MIDI 扒谱 | 模式：{mode_note} | "
                f"精度：{config.precision} | 共 {total} 个音频文件"
            )

        for idx, input_path in enumerate(config.input_files, start=1):
            self._check_cancelled()
            t0 = time.monotonic()
            dir_suffix = "（联合转谱）" if fusion else ""
            song_stem = _fit_song_stem(
                config.output_dir,
                input_path.stem,
                dir_suffix=dir_suffix,
                reserved_rel_len=32,
            )
            track_dir = config.output_dir / f"{song_stem}{dir_suffix}"
            track_dir.mkdir(parents=True, exist_ok=True)
            stage_dir, tmp_root = _make_stage_dir(config.output_dir)
            generated: List[Path] = []

            log_cb("")
            log_cb(f"=== [{idx}/{total}] 转写音频：{input_path.name} ===")
            if song_stem != input_path.stem:
                log_cb(f"    [路径保护] 文件名较长，输出目录与乐谱前缀已安全缩短为：{song_stem}")

            try:
                effective_input = _prepare_short_input_path(input_path, stage_dir, log_cb)
                if auto_sota_mode:
                    total_steps = (5 if config.refine_other_stems else 3) + int(fusion)
                    stems_dir = (track_dir / "stems") if config.keep_separated_stems else (stage_dir / "st")
                    stems_dir.mkdir(parents=True, exist_ok=True)
                    refine_stage_dir = stage_dir / "rf"
                    low_vram_flag = config.segment_size_override == 512

                    leap_names = (
                        {
                            "vocals": f"{song_stem}_(Vocals)",
                            "other": f"{song_stem}_(Instrumental)",
                        }
                        if config.keep_separated_stems
                        else {"vocals": "vocals", "other": "inst"}
                    )
                    sw_names = (
                        {
                            "vocals": f"{song_stem}_(Vocals_SW_Debug)",
                            "bass": f"{song_stem}_(Bass)",
                            "drums": f"{song_stem}_(Drums)",
                            "guitar": f"{song_stem}_(Guitar)",
                            "piano": f"{song_stem}_(Piano)",
                            "other": f"{song_stem}_(Other)",
                        }
                        if config.keep_separated_stems
                        else {
                            "vocals": "sw_vocals",
                            "bass": "bass",
                            "drums": "drums",
                            "guitar": "guitar",
                            "piano": "piano",
                            "other": "other",
                        }
                    )

                    def _emit_auto_step(step_no: int, title: str) -> None:
                        if progress_cb:
                            done_u = (idx - 1) * total_steps + (step_no - 1)
                            pct = int((done_u / max(total * total_steps, 1)) * 100)
                            progress_cb(
                                BatchProgress(
                                    overall_percent=min(pct, 99),
                                    track_index=idx,
                                    total_tracks=total,
                                    step_index=step_no,
                                    total_steps=total_steps,
                                    track_name=input_path.name,
                                    stage_title=title,
                                )
                            )

                    # 两个模型分别读取原曲，伴奏仅作为可选交付文件。
                    _emit_auto_step(1, "第 1 步：提取人声与伴奏")
                    leap_out = self._run_model_step(
                        model_id=vocal_separator_id(self.models_dir, for_midi=True),
                        input_file=effective_input,
                        target_dir=stems_dir,
                        output_format="WAV",
                        overlap=config.overlap,
                        use_autocast=config.use_autocast,
                        low_vram_mode=low_vram_flag,
                        segment_size_override=config.segment_size_override,
                        custom_output_names=leap_names,
                        log_cb=log_cb,
                    )

                    # 第 2 步：SW-Fixed 提取 5 轨纯乐器
                    _emit_auto_step(2, "第 2 步：SW-Fixed 拆分钢琴/鼓/吉他/贝斯/其他")
                    sw_out = self._run_model_step(
                        model_id="sw_fixed",
                        input_file=effective_input,
                        target_dir=stems_dir,
                        output_format="WAV",
                        overlap=config.overlap,
                        use_autocast=config.use_autocast,
                        low_vram_mode=low_vram_flag,
                        segment_size_override=config.segment_size_override,
                        custom_output_names=sw_names,
                        log_cb=log_cb,
                    )

                    stem_route_list: List[Tuple[str, Optional[Path], str]] = [
                        ("vocals", leap_out.get(leap_names["vocals"]), "Vocals_GAME"),
                        ("piano", sw_out.get(sw_names["piano"]), "Piano_Transkun"),
                        ("drums", sw_out.get(sw_names["drums"]), "Drums_Dettato" if get_model_status("dettato_drums", self.models_dir).is_ready else "Drums_ADTOF"),
                        ("guitar", sw_out.get(sw_names["guitar"]), "Guitar_MuScriptor"),
                    ]

                    if config.refine_other_stems and sw_out.get(sw_names["other"]) is not None:
                        refine_stage_dir.mkdir(parents=True, exist_ok=True)
                        inst_for_refine = leap_out.get(leap_names["other"]) or effective_input
                        other_wav = sw_out[sw_names["other"]]
                        bass_wav = sw_out.get(sw_names["bass"])
                        if not config.symphonic_merge_bass:
                            stem_route_list.append(("bass", bass_wav, "Bass_MuScriptor"))
                        refined_map = self._run_other_refinement_stage(
                            song_stem=song_stem,
                            in_domain_input=inst_for_refine,
                            mix_audio_path=effective_input,
                            other_stage_path=other_wav,
                            bass_stage_path=(bass_wav if config.symphonic_merge_bass else None),
                            stage_dir=refine_stage_dir,
                            track_dir=stems_dir,
                            output_format="WAV",
                            overlap=config.overlap,
                            use_autocast=config.use_autocast,
                            low_vram_mode=low_vram_flag,
                            segment_size_override=config.segment_size_override,
                            use_tta=config.other_refine_tta,
                            symphonic_merge_bass=config.symphonic_merge_bass,
                            log_cb=log_cb,
                            on_strings_step=lambda: _emit_auto_step(3, "第 3 步：Bowed Strings V2 提取弓弦乐"),
                            on_wind_step=lambda: _emit_auto_step(4, "第 4 步：Wind Mega-53 提取管乐并复数谱投影"),
                        )
                        stem_route_list.extend(
                            [
                                ("strings", refined_map.get("strings"), "Strings_MuScriptor"),
                                ("wind", refined_map.get("wind"), "Wind_MuScriptor"),
                                ("synth_misc", refined_map.get("synth_misc"), "Synth_Misc_MuScriptor"),
                            ]
                        )
                        # 细拆模式下删除未细拆的冗余 Other（及已归并的 Bass）避免用户保留分轨时重复叠加
                        other_wav.unlink(missing_ok=True)
                        if config.symphonic_merge_bass and bass_wav is not None:
                            bass_wav.unlink(missing_ok=True)
                        shutil.rmtree(refine_stage_dir, ignore_errors=True)
                        _emit_auto_step(5, "第 5 步：各轨分别路由至专属 SOTA 模型转写 MIDI")
                    else:
                        stem_route_list.extend(
                            [
                                ("bass", sw_out.get(sw_names["bass"]), "Bass_MuScriptor"),
                                ("other", sw_out.get(sw_names["other"]), "Other_MuScriptor"),
                            ]
                        )
                        _emit_auto_step(3, "第 3 步：各轨分别路由至专属 SOTA 模型转写 MIDI")

                    debug_sw = sw_out.get(sw_names["vocals"])
                    if debug_sw is not None and debug_sw.is_file():
                        debug_sw.unlink(missing_ok=True)

                    if config.keep_separated_stems:
                        for _, sp, _ in stem_route_list:
                            if sp is not None and sp.is_file():
                                generated.append(sp)
                        inst_p = leap_out.get(leap_names["other"])
                        if inst_p is not None and inst_p.is_file():
                            generated.append(inst_p)

                    # 在原曲混音上统一分析一次主节拍，确保 6 条分轨与总谱共享同一拍速网格且严格对齐
                    reference = MixReference(effective_input, self.base_dir)
                    master_tempo = estimate_audio_master_tempo(
                        effective_input,
                        reference=reference,
                        tempo_mode=tempo_mode,
                        models_dir=self.models_dir,
                        base_dir=self.base_dir,
                        log_cb=log_cb,
                    )

                    with score_directory(track_dir, config.palette) as score_dir:
                        exported_midis: List[Tuple[str, Path]] = []
                        stem_audio_map: Dict[str, Path] = {}
                        for role, stem_wav, tag_name in stem_route_list:
                            self._check_cancelled()
                            if stem_wav is None or not stem_wav.is_file():
                                continue
                            out_mid = score_dir / f"{song_stem}_({tag_name}).mid"
                            try:
                                written = transcribe_stem_to_midi(
                                    audio_path=stem_wav,
                                    stem_role=role,
                                    out_midi_path=out_mid,
                                    models_dir=self.models_dir,
                                    base_dir=self.base_dir,
                                    precision=config.precision,
                                    palette=config.palette,
                                    muscriptor_variant=config.muscriptor_variant,
                                    game_language=config.game_language,
                                    piano_pedal_mode=config.piano_pedal_mode,
                                    tempo_grid=master_tempo,
                                    reference_mix_path=reference,
                                    log_cb=log_cb,
                                )
                                exported_midis.append((role, written))
                                stem_audio_map[role] = stem_wav
                                generated.append(written)
                                log_cb(f"    [MIDI +] {role} -> {written.name}")
                            except MidiCancelledError as exc:
                                raise SeparationCancelledError(str(exc)) from exc

                        if len(exported_midis) >= 2:
                            if fusion:
                                _emit_auto_step(total_steps, f"第 {total_steps} 步：整曲速写与合谱复核")
                            merged_path = score_dir / f"{song_stem}_(Full_Score_SOTA).mid"
                            merged = merge_midi_files(
                                exported_midis,
                                merged_path,
                                tempo_grid=master_tempo,
                                stem_audio_paths=stem_audio_map,
                                mix_audio_path=effective_input,
                                prepared_stems=True,
                                palette=config.palette,
                                score_reviewer=make_score_reviewer(
                                    effective_input, self.models_dir, self.base_dir, log_cb, self._check_cancelled,
                                    reference=reference, fusion=fusion, palette=config.palette,
                                ),
                            )
                            if merged is not None:
                                generated.append(merged)
                                log_cb(f"    [MIDI +] 已合成多轨 SOTA 总谱：{merged.name}")
                        generated = apply_palette(generated, config.palette, log_cb, track_dir)
                else:
                    with score_directory(track_dir, config.palette) as score_dir:
                        out_mid = score_dir / f"{song_stem}_({config.target_profile}).mid"
                        if progress_cb:
                            progress_cb(
                                BatchProgress(
                                    overall_percent=int(((idx - 1) / max(total, 1)) * 100),
                                    track_index=idx,
                                    total_tracks=total,
                                    step_index=1,
                                    total_steps=1,
                                    track_name=input_path.name,
                                    stage_title=f"转写 {config.target_profile} MIDI",
                                )
                            )
                        try:
                            master_tempo = estimate_audio_master_tempo(
                                effective_input,
                                tempo_mode=tempo_mode,
                                models_dir=self.models_dir,
                                base_dir=self.base_dir,
                                log_cb=log_cb,
                            )
                            written = transcribe_stem_to_midi(
                                audio_path=effective_input,
                                stem_role=config.target_profile,
                                out_midi_path=out_mid,
                                models_dir=self.models_dir,
                                base_dir=self.base_dir,
                                precision=config.precision,
                                palette=config.palette,
                                muscriptor_variant=config.muscriptor_variant,
                                game_language=config.game_language,
                                piano_pedal_mode=config.piano_pedal_mode,
                                tempo_grid=master_tempo,
                                log_cb=log_cb,
                            )
                            generated.append(written)
                        except MidiCancelledError as exc:
                            raise SeparationCancelledError(str(exc)) from exc

                        generated = apply_palette(generated, config.palette, log_cb, track_dir)
            finally:
                _cleanup_stage_dir(stage_dir, tmp_root)
            elapsed = time.monotonic() - t0
            log_cb(f"[+] 完成《{input_path.name}》，共输出 {len(generated)} 个文件，用时 {elapsed:.1f}s")
            res = TrackResult(
                input_file=input_path,
                track_output_dir=track_dir,
                generated_files=tuple(generated),
                elapsed_seconds=elapsed,
            )
            results.append(res)
            if track_done_cb:
                track_done_cb(res)

        if progress_cb:
            progress_cb(
                BatchProgress(
                    overall_percent=100,
                    track_index=total,
                    total_tracks=total,
                    step_index=1,
                    total_steps=1,
                    track_name=config.input_files[-1].name,
                    stage_title="全部 MIDI 乐谱转写完成",
                )
            )
        return results
