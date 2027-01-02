"""各轨专精 + 通用多乐器混血转 MIDI 推理引擎（Transkun V2 / ADTOF ONNX / GAME ONNX / MuScriptor）。"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
from functools import cached_property
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
import soundfile as sf
import soxr
import torch

from core.midi import (
    PIANO_PEDAL_BAKE,
    PIANO_PEDAL_PRESERVE,
    TEMPO_MODE_DYNAMIC,
    TEMPO_MODE_STEADY,
    CanonicalCC,
    CanonicalNote,
    CanonicalTrack,
    MasterTempoGrid,
    _has_local_beat_this_ckpt,
    _local_beat_this_guard,
    apply_piano_pedal_policy,
    calibrate_piano_velocities_from_audio,
    consolidate_voice_leading_hops,
    deduplicate_cross_track_overlaps,
    estimate_harmonic_velocities,
    estimate_harmonic_velocities_grouped,
    estimate_master_tempo,
    export_canonical_tracks_to_midi,
    merge_midi_files,
    refine_onsets_to_audio,
    repair_premature_offsets_from_audio,
    sanitize_track_notes,
)
from core.cuda_policy import cuda_precision, cuda_ready, lower_precision_mode, precision_failure
from core.midi.dettato_runtime import dettato_device
from core.midi.guitar import boundary_attacks, stabilize_guitar_tracks
from core.midi.guitar_dynamics import balance_guitar_velocities
from core.model_catalog import (
    GAME_GPU_HEADROOM_GB,
    GAME_VRAM_GB,
    MODEL_SPECS,
    MUSCRIPTOR_VRAM_GB,
    get_best_available_game_model,
    get_best_available_muscriptor_model,
    get_model_status,
    recommend_muscriptor_variant,
)

from core.midi.choir import VOCAL_ROLES
from core.midi.instrumentation import Palette, resolve_groups
from core.midi.instrument_bias import guide_muscriptor
from core.midi.vocal_timbre import DEFAULT_VOICE, match_vocal_program
from core.ort_runtime import ensure_ort_cuda_dlls, suppress_windows_dll_error_dialogs


LogFn = Callable[[str], None]

# ADTOF 标准 5 类打击乐 GM MIDI 音高映射与作者推荐阈值
ADTOF_DRUM_LABELS: Tuple[int, ...] = (35, 38, 47, 42, 49)  # Kick, Snare, Tom, Hi-Hat, Cymbal/Ride
ADTOF_DEFAULT_THRESHOLDS: Tuple[float, ...] = (0.22, 0.24, 0.32, 0.22, 0.30)

# MuScriptor 乐器条件预设映射（严格对应 MT3_FULL_PLUS_GROUP_NAMES 35 组词表）
MUSCRIPTOR_INSTRUMENT_GROUPS: Dict[str, Optional[List[str]]] = {
    "auto": None,
    "full_mix": None,
    "other": None,
    "guitar": ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"],
    "bass": ["acoustic_bass", "electric_bass"],
    "piano": ["acoustic_piano", "electric_piano"],
    "strings": ["violin", "viola", "cello", "contrabass", "string_ensemble"],
    "wind": [
        "trumpet",
        "trombone",
        "tuba",
        "french_horn",
        "brass_section",
        "soprano_and_alto_sax",
        "tenor_sax",
        "baritone_sax",
        "oboe",
        "english_horn",
        "bassoon",
        "clarinet",
        "flutes",
    ],
    "synth_misc": [
        "synth_lead",
        "synth_pad",
        "synth_strings",
        "organ",
        "orchestral_harp",
        "timpani",
        "chromatic_percussion",
        "orchestra_hit",
    ],
    "vocals": ["voice"],
    "lead_vocals": ["voice"],
    "backing_vocals": ["voice"],
    "drums": ["drums"],
}

# 各轨道转写友好名称与默认 GM 音色程序号
STEM_MIDI_META: Dict[str, Tuple[str, int, bool]] = {
    "vocals": ("Vocals", DEFAULT_VOICE, False),
    "lead_vocals": ("Lead Vocals", DEFAULT_VOICE, False),
    "backing_vocals": ("Backing Vocals", DEFAULT_VOICE, False),
    "piano": ("Piano", 0, False),
    "drums": ("Drums", 0, True),
    "guitar": ("Guitar", 25, False),
    "bass": ("Bass", 33, False),
    "strings": ("Strings", 48, False),
    "wind": ("Wind", 61, False),
    "synth_misc": ("Synth & Misc", 81, False),
    "other": ("Other Instruments", 48, False),
    "full_mix": ("Full Mix", 0, False),
}


class MidiCancelledError(RuntimeError):
    """用户在转 MIDI 过程中主动中止任务。"""


def _resolve_ffmpeg(base_dir: Optional[Path] = None) -> Optional[Path]:
    """查找便携目录或 imageio-ffmpeg 提供的 ffmpeg.exe。"""
    candidates: List[Path] = []
    if base_dir is not None:
        candidates.extend([
            base_dir / ".runtime" / "ffmpeg" / "ffmpeg.exe",
            base_dir / "ffmpeg.exe",
        ])
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    try:
        import imageio_ffmpeg

        p = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if p.is_file():
            return p
    except Exception:
        pass
    return None


def load_audio_resampled(
    audio_path: str | Path,
    *,
    target_sr: int,
    mono: bool = True,
    base_dir: Optional[Path] = None,
) -> np.ndarray:
    """读取任意受支持音频并重采样至 target_sr。

    返回 float32 数组：mono=True 时为 [samples]，mono=False 时为 [samples, channels]。
    """
    data, sr = _decode_audio(audio_path, target_sr, mono, base_dir)
    samples = data.mean(axis=1) if mono else data
    return _resample(samples, sr, target_sr)


def _resample(samples, sr, target_sr):
    if sr != target_sr:
        samples = soxr.resample(samples, sr, target_sr)
    return np.asarray(samples, dtype=np.float32)


def _decode_audio(audio_path, target_sr, mono, base_dir):
    src = Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"找不到输入音频文件: {src}")

    data: Optional[np.ndarray] = None
    sr: int = target_sr

    try:
        arr, sr = sf.read(str(src), dtype="float32", always_2d=True)
        data = arr
    except Exception:
        ffmpeg_exe = _resolve_ffmpeg(base_dir)
        if ffmpeg_exe is None:
            raise RuntimeError(f"无法解码音频 {src.name}，且未找到 FFmpeg 运行时。")
        with tempfile.TemporaryDirectory() as tmp:
            wav_tmp = Path(tmp) / "decoded.wav"
            cmd = [
                str(ffmpeg_exe),
                "-y",
                "-i",
                str(src),
                "-ac",
                "1" if mono else "2",
                "-ar",
                str(target_sr),
                "-f",
                "wav",
                str(wav_tmp),
            ]
            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if res.returncode != 0 or not wav_tmp.is_file():
                raise RuntimeError(f"FFmpeg 解码音频失败 ({src.name})")
            data, sr = sf.read(str(wav_tmp), dtype="float32", always_2d=True)

    assert data is not None
    return data, sr


class MixReference:
    """同曲共享原声解码和已计算的分轨证据。先合成中置通道再重采样。"""

    def __init__(self, path, base_dir=None):
        self.path = Path(path)
        self.base_dir = base_dir
        self.guitar_cues = {}

    @cached_property
    def channels(self):
        from core.midi.stereo import mid_side
        data, sr = _decode_audio(self.path, 16000, False, self.base_dir)
        try:
            mid, side = mid_side(data)
        except ValueError:
            return _resample(data.mean(axis=1), sr, 16000), None
        return _resample(mid, sr, 16000), _resample(side, sr, 16000)


def _has_ort_cuda_runtime() -> bool:
    """检测当前进程是否具备 onnxruntime-gpu CUDAExecutionProvider 所需的 CUDA/cuDNN 动态库。"""
    ensure_ort_cuda_dlls()
    if sys.platform != "win32":
        return True
    import ctypes

    with suppress_windows_dll_error_dialogs():
        for pair in (
            ("cublasLt64_12.dll", "cublas64_12.dll"),
            ("cublasLt64_13.dll", "cublas64_13.dll"),
            ("cublasLt64_11.dll", "cublas64_11.dll"),
        ):
            try:
                for dll in pair:
                    ctypes.WinDLL(dll)
                return True
            except OSError:
                continue
    return False


def _create_ort_session(onnx_path: str | Path, *, force_cpu: bool = False):
    """创建 ONNX Runtime 推理会话：优先启用 CUDA GPU 加速；纯 CPU 回退时限流线程避免整机卡死。"""
    import onnxruntime as ort

    try:
        ort.set_default_logger_severity(3)
    except Exception:
        pass

    use_cuda = False
    if not force_cpu:
        ensure_ort_cuda_dlls()
        avail = ort.get_available_providers()
        use_cuda = "CUDAExecutionProvider" in avail and cuda_ready() and _has_ort_cuda_runtime()
    providers: List[str] = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if not use_cuda:
        # 无 GPU 或极轻量索引辅助图时限制 CPU 并发线程，避免 UI 与系统卡死在 100%
        opts.intra_op_num_threads = 1 if force_cpu else max(1, (os.cpu_count() or 4) // 2)
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def _cuda_memory_gb(device: str | int) -> Tuple[Optional[float], Optional[float]]:
    """读取指定设备的实时空闲显存和总显存，探测失败时返回未知。"""
    try:
        index = torch.device(device).index if isinstance(device, str) else device
        free, total = torch.cuda.mem_get_info(index)
        return free / 1024 ** 3, total / 1024 ** 3
    except (RuntimeError, AssertionError):
        return None, None


# ==================== 0. 全曲共享主节拍分析入口 ====================


def estimate_audio_master_tempo(
    audio_path: str | Path,
    *,
    models_dir: str | Path,
    base_dir: Optional[Path] = None,
    tempo_mode: str = TEMPO_MODE_STEADY,
    device: Optional[str] = None,
    log_cb: Optional[LogFn] = None,
    reference: Optional[MixReference] = None,
) -> MasterTempoGrid:
    """对输入音频执行一次鲁棒全局主节拍估计，供整首曲目所有轨道与合并总谱共享。"""
    if _has_local_beat_this_ckpt(models_dir) is None:
        if log_cb:
            log_cb("    [节拍] 缺少 Beat This!，将使用 120 BPM 导出并保留音符原始时刻。")
        return MasterTempoGrid(bpm=120.0, beats_per_bar=4, first_downbeat=0.0, steady=True, source="fallback")
    try:
        wave_16k = reference.channels[0] if reference else load_audio_resampled(
            audio_path, target_sr=16000, mono=True, base_dir=base_dir
        )
    except Exception:
        return MasterTempoGrid(bpm=120.0, beats_per_bar=4, first_downbeat=0.0, steady=True, source="fallback")
    return estimate_master_tempo(
        wave_16k,
        models_dir=models_dir,
        sr=16000,
        tempo_mode=tempo_mode,
        device=device,
        log_cb=log_cb,
    )


# ==================== 1. Transkun V2 (钢琴专精) ====================


def _transcribe_transkun_events(
    model,
    x: torch.Tensor,
    *,
    velocity_criterion: str = "match",
):
    """调用 Transkun 帧级解码并选用最优贝叶斯力度读出准则（默认 'match' 最小风险估计）。

    TransKun.transcribe() 内部硬编码了 velocityCriteron='hamming'（离散众数），
    此处复用其官方分段拼接逻辑并切换为原生支持的 'match' 准则以获得更饱满连贯的动态；
    若上游版本接口变更则自动安全回退至 model.transcribe()。
    """
    try:
        from collections import defaultdict
        import math
        import torch.nn.functional as F
        from transkun.Data import resolveOverlapping
        from transkun.Util import makeFrame

        step_sec = float(model.segmentHopSizeInSecond)
        seg_sec = float(model.segmentSizeInSecond)
        x_in = x.transpose(-1, -2)
        pad_time = seg_sec - step_sec
        x_in = F.pad(x_in, (math.ceil(pad_time * model.fs), math.ceil(pad_time * model.fs)))
        n_sample = x_in.shape[-1]

        events_by_type = defaultdict(list)
        start_frame = math.floor(pad_time * model.fs / model.hopSize)
        start_pos = [start_frame] * len(model.targetMIDIPitch)
        step_size = math.ceil(step_sec * model.fs / model.hopSize) * model.hopSize
        seg_size = math.ceil(seg_sec * model.fs)

        for i in range(0, n_sample, step_size):
            j = min(i + seg_size, n_sample)
            begin_t = float(i) / model.fs - pad_time
            cur_slice = x_in[:, i:j]
            if cur_slice.shape[-1] < seg_size:
                cur_slice = F.pad(cur_slice, (0, seg_size - cur_slice.shape[-1]))
            cur_frames = makeFrame(cur_slice, model.hopSize, model.windowSize)
            last_f = round(seg_size / model.hopSize)
            cur_events, last_p = model.transcribeFrames(
                cur_frames.unsqueeze(0),
                forcedStartPos=start_pos,
                velocityCriteron=velocity_criterion,
                onsetBound=None,
                lastFrameIdx=last_f,
            )
            cur_events = cur_events[0]
            start_pos = [max(k - int(step_size / model.hopSize), 0) for k in last_p]
            for e in cur_events:
                e.start = max(0.0, float(e.start) + begin_t)
                e.end = max(e.start, float(e.end) + begin_t)
                if events_by_type[e.pitch]:
                    last_e = events_by_type[e.pitch][-1]
                    if e.start < last_e.end:
                        if e.hasOnset:
                            events_by_type[e.pitch][-1] = e
                        else:
                            events_by_type[e.pitch][-1].hasOffset = e.hasOffset
                            events_by_type[e.pitch][-1].end = max(e.end, last_e.end)
                        continue
                if e.hasOnset:
                    events_by_type[e.pitch].append(e)

        for ev_list in events_by_type.values():
            if ev_list:
                ev_list[-1].hasOffset = True
        all_events = [n for n in sum(events_by_type.values(), []) if n.hasOffset]
        return resolveOverlapping(all_events)
    except Exception:
        return model.transcribe(
            x,
            stepInSecond=None,
            segmentSizeInSecond=None,
            discardSecondHalf=False,
        )


def transcribe_piano_transkun(
    audio_path: str | Path,
    out_midi_path: str | Path,
    *,
    models_dir: str | Path,
    base_dir: Optional[Path] = None,
    device: Optional[str] = None,
    piano_pedal_mode: str = PIANO_PEDAL_BAKE,
    tempo_grid: Optional[MasterTempoGrid] = None,
    tempo_mode: str = TEMPO_MODE_STEADY,
    log_cb: Optional[LogFn] = None,
) -> Path:
    """使用 Transkun V2 将钢琴音频转写为高精度、带自然力度与统一延音策略的标准 SMF-1 MIDI。"""
    import moduleconf
    from importlib.resources import files

    st = get_model_status("transkun_v2", models_dir)
    if not st.is_ready:
        raise FileNotFoundError("未检测到 Transkun V2 权重，请确认依赖已完整安装。")

    t_pkg = files("transkun")
    override_conf = Path(models_dir) / "midi" / "transkun_2.0.conf"
    conf_path = override_conf if override_conf.is_file() else Path(str(t_pkg.joinpath("pretrained/2.0.conf")))
    weight_path = st.ckpt_path

    if device is None:
        device = "cuda" if cuda_ready() else "cpu"

    if log_cb:
        pedal_label = "通用饱满时值(踏板融合)" if piano_pedal_mode == PIANO_PEDAL_BAKE else "专业分离(保留CC64)"
        log_cb(f"    [Transkun V2] 加载钢琴模型 ({device.upper()} · {pedal_label})...")

    conf_mgr = moduleconf.parseFromFile(str(conf_path))
    TransKun = conf_mgr["Model"].module.TransKun
    conf = conf_mgr["Model"].config

    model = TransKun(conf=conf).to(device)
    checkpoint = torch.load(str(weight_path), map_location=device, weights_only=False)
    state_dict = checkpoint.get("best_state_dict") or checkpoint.get("state_dict")
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    try:
        audio = load_audio_resampled(
            audio_path,
            target_sr=int(model.fs),
            mono=False,
            base_dir=base_dir,
        )
        # 静音保护：纯静音轨道直接输出空轨 MIDI
        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-5:
            empty_track = CanonicalTrack(
                name="Piano (Transkun V2)",
                program=0,
                is_drum=False,
                has_native_velocity=True,
                source_engine="transkun_v2",
                role="piano",
            )
            return export_canonical_tracks_to_midi([empty_track], out_midi_path, tempo_grid=tempo_grid)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*use_reentrant.*", category=UserWarning)
            warnings.filterwarnings("ignore", message=".*requires_grad.*", category=UserWarning)
            warnings.filterwarnings("ignore", message=".*flash attention.*", category=UserWarning)
            with torch.no_grad():
                x = torch.from_numpy(audio).to(device)
                notes_est = _transcribe_transkun_events(model, x, velocity_criterion="match")

        canon_notes: List[CanonicalNote] = []
        canon_ccs: List[CanonicalCC] = []
        for item in notes_est:
            if item.pitch > 0:
                canon_notes.append(
                    CanonicalNote(
                        pitch=int(item.pitch),
                        start=float(item.start),
                        end=float(item.end),
                        velocity=int(round(float(item.velocity))),
                    )
                )
            else:
                cc_num = int(-item.pitch)
                canon_ccs.append(CanonicalCC(number=cc_num, value=int(round(float(item.velocity))), time=float(item.start)))
                canon_ccs.append(CanonicalCC(number=cc_num, value=0, time=float(item.end)))

        mono_audio = audio.mean(axis=1) if audio.ndim == 2 else audio
        grid = tempo_grid
        if grid is None and _has_local_beat_this_ckpt(models_dir) is not None:
            wave_16k = soxr.resample(mono_audio.astype(np.float32), int(model.fs), 16000)
            grid = estimate_master_tempo(
                wave_16k,
                models_dir=models_dir,
                sr=16000,
                tempo_mode=tempo_mode,
                device=device,
                log_cb=log_cb,
            )

        piano_track = CanonicalTrack(
            name="Piano (Transkun V2)",
            program=0,
            is_drum=False,
            notes=canon_notes,
            control_changes=canon_ccs,
            has_native_velocity=True,
            source_engine="transkun_v2",
            role="piano",
        )
        # 复用单次高精 STFT 追踪器完成：踏板防糊烘焙 -> 欠延修复 -> 双尺度声学-神经力度校准
        from core.midi.postprocess import _PitchEnergyTracker

        shared_tracker = _PitchEnergyTracker(mono_audio, int(model.fs))
        piano_track = apply_piano_pedal_policy(
            piano_track,
            mode=piano_pedal_mode,
            waveform=mono_audio,
            sr=int(model.fs),
            _tracker=shared_tracker,
        )
        if piano_pedal_mode == PIANO_PEDAL_BAKE:
            piano_track = repair_premature_offsets_from_audio(
                piano_track,
                mono_audio,
                int(model.fs),
                _tracker=shared_tracker,
            )
        piano_track = calibrate_piano_velocities_from_audio(
            piano_track,
            mono_audio,
            int(model.fs),
            _tracker=shared_tracker,
        )
        return export_canonical_tracks_to_midi(
            [piano_track],
            out_midi_path,
            tempo_grid=grid,
            ticks_per_beat=480,
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==================== 2. ADTOF Frame_RNN ONNX (鼓组专精) ====================


class NotePeakPickingProcessor:
    """madmom NotePeakPickingProcessor 的纯 NumPy 轻量实现（与 ADTOF 论文一致）。"""

    def __init__(
        self,
        threshold: float = 0.5,
        pre_avg: float = 0.1,
        post_avg: float = 0.01,
        pre_max: float = 0.02,
        post_max: float = 0.01,
        combine: float = 0.02,
        fps: int = 100,
    ) -> None:
        self.threshold = float(threshold)
        self.pre_avg = float(pre_avg)
        self.post_avg = float(post_avg)
        self.pre_max = float(pre_max)
        self.post_max = float(post_max)
        self.combine = float(combine)
        self.fps = int(fps)

    @staticmethod
    def _moving_average(x: np.ndarray, win_left: int, win_right: int) -> np.ndarray:
        if win_left <= 0 and win_right <= 0:
            return x
        kernel = np.ones(win_left + 1 + win_right, dtype=np.float32)
        kernel /= kernel.size
        padded = np.pad(x, (win_left, win_right), mode="edge")
        ma = np.convolve(padded, kernel, mode="valid")
        return ma.astype(np.float32, copy=False)

    @staticmethod
    def _local_maxima(x: np.ndarray, w_left: int, w_right: int) -> np.ndarray:
        if w_left <= 0 and w_right <= 0:
            return x
        size = w_left + 1 + w_right
        padded = np.pad(x, (w_left, w_right), mode="edge")
        windows = np.stack([padded[k : k + len(x)] for k in range(size)], axis=0)
        return windows.max(axis=0)

    def process(self, activation: np.ndarray) -> List[Tuple[float, float]]:
        """返回 [(onset_sec, peak_strength), ...] 列表。"""
        act = np.asarray(activation, dtype=np.float32).reshape(-1)
        if act.size == 0:
            return []

        pre_avg_f = int(round(self.pre_avg * self.fps))
        post_avg_f = int(round(self.post_avg * self.fps))
        if pre_avg_f > 0 or post_avg_f > 0:
            avg = self._moving_average(act, pre_avg_f, post_avg_f)
            proc = np.maximum(0.0, act - avg)
        else:
            proc = act

        pre_max_f = int(round(self.pre_max * self.fps))
        post_max_f = int(round(self.post_max * self.fps))
        if pre_max_f > 0 or post_max_f > 0:
            win_max = self._local_maxima(proc, pre_max_f, post_max_f)
            is_peak = (proc >= win_max) & (proc >= self.threshold)
        else:
            is_peak = proc >= self.threshold

        peak_indices = np.where(is_peak)[0]
        if peak_indices.size == 0:
            return []

        combine_frames = max(1, int(round(self.combine * self.fps)))
        kept: List[int] = []
        group: List[int] = [int(peak_indices[0])]
        for idx in peak_indices[1:]:
            if idx - group[-1] <= combine_frames:
                group.append(int(idx))
            else:
                kept.append(int(max(group, key=lambda i: proc[i])))
                group = [int(idx)]
        kept.append(int(max(group, key=lambda i: proc[i])))

        return [(i / float(self.fps), float(act[i])) for i in kept]


def pick_adtof_drum_hits(
    activations: np.ndarray,
    *,
    thresholds: Sequence[float] = ADTOF_DEFAULT_THRESHOLDS,
    labels: Sequence[int] = ADTOF_DRUM_LABELS,
    fps: int = 100,
) -> Dict[int, List[Tuple[float, float]]]:
    """对 ADTOF [1, T, 5] 或 [T, 5] Sigmoid 激活输出执行峰值拾取。"""
    arr = np.asarray(activations, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] != len(labels):
        raise ValueError(f"ADTOF 输出维度异常: {arr.shape}，预期 [T, {len(labels)}]")

    out: Dict[int, List[Tuple[float, float]]] = {}
    for col_idx, (pitch, thr) in enumerate(zip(labels, thresholds)):
        picker = NotePeakPickingProcessor(
            threshold=float(thr),
            pre_avg=0.1,
            post_avg=0.01,
            pre_max=0.02,
            post_max=0.01,
            combine=0.02,
            fps=fps,
        )
        out[int(pitch)] = picker.process(arr[:, col_idx])
    return out


def _estimate_velocity(waveform: np.ndarray, sr: int, onset_s: float, strength: float = 0.6) -> int:
    """结合局部音频 RMS 能量与模型置信度估算自然 MIDI 力度 [48..122]。"""
    center = int(round(onset_s * sr))
    lo = max(0, center - int(0.01 * sr))
    hi = min(len(waveform), center + int(0.06 * sr))
    rms = float(np.sqrt(np.mean(waveform[lo:hi] ** 2))) if hi > lo else 0.1
    loudness_norm = min(1.0, max(0.0, (rms * 3.2) * 0.65 + float(strength) * 0.35))
    return int(round(48 + loudness_norm * 74))


def _detect_adtof(wave: np.ndarray, weights: Path, thresholds=ADTOF_DEFAULT_THRESHOLDS, *, log_cb=None) -> CanonicalTrack:
    """常规架子鼓的五类高精度起音检测，保留原始声学力度标定。"""
    peak_amp = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak_amp < 1e-5:
        return CanonicalTrack("Drums (ADTOF)", is_drum=True, role="drums", source_engine="adtof")
    if peak_amp > 1.0:
        wave = wave / peak_amp

    sess = _create_ort_session(weights)
    if log_cb:
        log_cb(f"    [ADTOF ONNX] 首选执行器 · {sess.get_providers()[0]}")
    acts = sess.run(None, {"waveform": wave[None, :].astype(np.float32)})[0]
    hits = pick_adtof_drum_hits(acts, thresholds=thresholds, labels=ADTOF_DRUM_LABELS, fps=100)

    raw_notes: List[CanonicalNote] = []
    for pitch, events in hits.items():
        for onset_s, score in events:
            raw_notes.append(
                CanonicalNote(
                    pitch=int(pitch),
                    start=float(onset_s),
                    end=float(onset_s + 0.08),
                    velocity=_estimate_velocity(wave, 44100, onset_s, strength=score),
                )
            )

    drum_track = CanonicalTrack(
        name="Drums (ADTOF)",
        program=0,
        is_drum=True,
        notes=raw_notes,
        has_native_velocity=False,
        source_engine="adtof",
        role="drums",
    )
    drum_track = estimate_harmonic_velocities(drum_track, wave, 44100)
    drum_track = sanitize_track_notes(drum_track, min_duration_sec=0.04)

    return drum_track


def transcribe_drums_adtof(
    audio_path: str | Path,
    out_midi_path: str | Path,
    *,
    models_dir: str | Path,
    base_dir: Optional[Path] = None,
    thresholds: Sequence[float] = ADTOF_DEFAULT_THRESHOLDS,
    tempo_grid: Optional[MasterTempoGrid] = None,
    tempo_mode: str = TEMPO_MODE_STEADY,
    log_cb: Optional[LogFn] = None,
) -> Path:
    """使用 ADTOF Frame_RNN ONNX 将鼓组音频转写为标准 GM Channel 10 鼓组 MIDI。"""
    st = get_model_status("adtof_drums", models_dir)
    if not st.is_ready:
        raise FileNotFoundError(f"未检测到 ADTOF 鼓组模型: {st.reason}")

    if log_cb:
        log_cb("    [ADTOF ONNX] 正在识别底鼓 / 军鼓 / 通鼓 / 踩镲 / 吊镲瞬态...")

    wave = load_audio_resampled(audio_path, target_sr=44100, mono=True, base_dir=base_dir)
    drum_track = _detect_adtof(wave, st.ckpt_path, thresholds, log_cb=log_cb)
    grid = tempo_grid
    if grid is None and _has_local_beat_this_ckpt(models_dir) is not None:
        wave_16k = soxr.resample(wave.astype(np.float32), 44100, 16000)
        grid = estimate_master_tempo(wave_16k, models_dir=models_dir, sr=16000, tempo_mode=tempo_mode, log_cb=log_cb)

    return export_canonical_tracks_to_midi([drum_track], out_midi_path, tempo_grid=grid, ticks_per_beat=480)


# ==================== 3. OpenVPI GAME v1.0.3 ONNX (人声专精) ====================


class _AudioSilenceSlicer:
    """按静音谷底智能切分长人声音频（移植自 openvpi/GAME inference/slicer2.py）。"""

    def __init__(
        self,
        sr: int,
        threshold_db: float = -40.0,
        min_length_ms: int = 1000,
        min_interval_ms: int = 200,
        hop_ms: int = 20,
        max_sil_kept_ms: int = 100,
        max_chunk_sec: float = 24.0,
    ) -> None:
        self.sr = int(sr)
        self.threshold = 10.0 ** (threshold_db / 20.0)
        self.hop_size = max(1, round(sr * hop_ms / 1000.0))
        min_interval = sr * min_interval_ms / 1000.0
        self.win_size = max(self.hop_size, min(round(min_interval), 4 * self.hop_size))
        self.min_length = max(1, round(sr * min_length_ms / 1000.0 / self.hop_size))
        self.min_interval = max(1, round(min_interval / self.hop_size))
        self.max_sil_kept = max(1, round(sr * max_sil_kept_ms / 1000.0 / self.hop_size))
        self.max_chunk_samples = int(max_chunk_sec * sr)

    def _compute_rms(self, samples: np.ndarray) -> np.ndarray:
        pad = self.win_size // 2
        y = np.pad(np.asarray(samples, dtype=np.float32), (pad, pad), mode="constant")
        out_frames = max(1, (len(y) - self.win_size) // self.hop_size + 1)
        sq = np.empty(len(y) + 1, dtype=np.float64)
        sq[0] = 0.0
        np.cumsum(y.astype(np.float64) ** 2, out=sq[1:])
        starts = np.arange(out_frames, dtype=np.int64) * int(self.hop_size)
        means = np.maximum(0.0, (sq[starts + self.win_size] - sq[starts]) / float(self.win_size))
        return np.sqrt(means).astype(np.float32)

    def slice(self, waveform: np.ndarray) -> List[Tuple[float, np.ndarray]]:
        """返回 [(offset_seconds, chunk_float32_1d), ...] 列表，并限制最长段防止显存/内存峰值过高。"""
        samples = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
        if len(samples) == 0:
            return []
        if (len(samples) + self.hop_size - 1) // self.hop_size <= self.min_length:
            raw_chunks = [(0.0, samples)]
        else:
            rms_list = self._compute_rms(samples)
            sil_tags: List[Tuple[int, int]] = []
            silence_start: Optional[int] = None
            clip_start = 0
            for i, rms in enumerate(rms_list):
                if rms < self.threshold:
                    if silence_start is None:
                        silence_start = i
                    continue
                if silence_start is None:
                    continue
                is_leading_sil = silence_start == 0 and i > self.max_sil_kept
                need_slice = (i - silence_start >= self.min_interval) and (i - clip_start >= self.min_length)
                if not is_leading_sil and not need_slice:
                    silence_start = None
                    continue
                if i - silence_start <= self.max_sil_kept:
                    pos = int(rms_list[silence_start : i + 1].argmin()) + silence_start
                    sil_tags.append((0, pos) if silence_start == 0 else (pos, pos))
                    clip_start = pos
                elif i - silence_start <= self.max_sil_kept * 2:
                    pos = int(rms_list[i - self.max_sil_kept : silence_start + self.max_sil_kept + 1].argmin()) + (i - self.max_sil_kept)
                    pos_l = int(rms_list[silence_start : silence_start + self.max_sil_kept + 1].argmin()) + silence_start
                    pos_r = int(rms_list[i - self.max_sil_kept : i + 1].argmin()) + (i - self.max_sil_kept)
                    if silence_start == 0:
                        sil_tags.append((0, pos_r))
                        clip_start = pos_r
                    else:
                        sil_tags.append((min(pos_l, pos), max(pos_r, pos)))
                        clip_start = max(pos_r, pos)
                else:
                    pos_l = int(rms_list[silence_start : silence_start + self.max_sil_kept + 1].argmin()) + silence_start
                    pos_r = int(rms_list[i - self.max_sil_kept : i + 1].argmin()) + (i - self.max_sil_kept)
                    sil_tags.append((0, pos_r) if silence_start == 0 else (pos_l, pos_r))
                    clip_start = pos_r
                silence_start = None

            total_frames = len(rms_list)
            if silence_start is not None and total_frames - silence_start >= self.min_interval:
                sil_end = min(total_frames, silence_start + self.max_sil_kept)
                pos = int(rms_list[silence_start : sil_end + 1].argmin()) + silence_start
                sil_tags.append((pos, total_frames + 1))

            if not sil_tags:
                raw_chunks = [(0.0, samples)]
            else:
                raw_chunks = []
                if sil_tags[0][0] > 0:
                    end_s = min(len(samples), sil_tags[0][0] * self.hop_size)
                    raw_chunks.append((0.0, samples[:end_s]))
                for idx in range(len(sil_tags) - 1):
                    b = sil_tags[idx][1] * self.hop_size
                    e = min(len(samples), sil_tags[idx + 1][0] * self.hop_size)
                    if e > b:
                        raw_chunks.append((b / self.sr, samples[b:e]))
                if sil_tags[-1][1] < total_frames:
                    b = sil_tags[-1][1] * self.hop_size
                    if len(samples) > b:
                        raw_chunks.append((b / self.sr, samples[b:]))

        # 安全分段：确保单段不超过 max_chunk_samples
        bounded: List[Tuple[float, np.ndarray]] = []
        for off_s, chunk in raw_chunks:
            if len(chunk) <= self.max_chunk_samples:
                bounded.append((off_s, chunk))
            else:
                for start in range(0, len(chunk), self.max_chunk_samples):
                    sub = chunk[start : start + self.max_chunk_samples]
                    if len(sub) >= int(0.15 * self.sr):
                        bounded.append((off_s + start / self.sr, sub))
        return bounded


def transcribe_vocals_game(
    audio_path: str | Path,
    out_midi_path: str | Path,
    *,
    models_dir: str | Path,
    base_dir: Optional[Path] = None,
    language: str = "auto",
    seg_threshold: float = 0.2,
    seg_radius_sec: float = 0.02,
    est_threshold: float = 0.2,
    d3pm_steps: int = 8,
    track_name: str = "Vocals (GAME)",
    choir_weights: Optional[Path] = None,
    mix_reference: Optional[MixReference] = None,
    tempo_grid: Optional[MasterTempoGrid] = None,
    tempo_mode: str = TEMPO_MODE_STEADY,
    log_cb: Optional[LogFn] = None,
) -> Path:
    """使用 OpenVPI GAME v1.0.3 ONNX 将人声干声转写为高精人声 MIDI。"""
    if cuda_ready():
        # ONNX Runtime 无法使用 PyTorch 分配器保留的空闲缓存。
        torch.cuda.empty_cache()
        free_gb, total_gb = _cuda_memory_gb(0)
    else:
        free_gb, total_gb = None, None
    st = get_best_available_game_model(models_dir, vram_gb=total_gb, free_vram_gb=free_gb)
    if st is None:
        raise FileNotFoundError("本地未就绪 OpenVPI GAME v1.0.3 ONNX 模型，请先前往模型中心下载。")

    game_dir = st.ckpt_path
    cfg = json.loads((game_dir / "config.json").read_text(encoding="utf-8"))
    sr = int(cfg.get("samplerate", 44100))
    timestep = float(cfg.get("timestep", 0.01))
    lang_map: Dict[str, int] = cfg.get("languages") or {}
    loop_enabled = bool(cfg.get("loop", True))

    lang_code = (language or "auto").lower()
    lang_id = int(lang_map.get(lang_code, 0)) if lang_code != "auto" else 0

    if log_cb:
        log_cb(f"    [GAME ONNX] 使用 {st.spec.short_name} (语种={lang_code}) 提取人声旋律与边界...")

    wave = load_audio_resampled(audio_path, target_sr=sr, mono=True, base_dir=base_dir)
    if wave.size == 0 or float(np.max(np.abs(wave))) < 1e-5:
        empty_vocal = CanonicalTrack(
            name=track_name,
            program=DEFAULT_VOICE,
            is_drum=False,
            has_native_velocity=False,
            source_engine="game",
            role="vocals",
        )
        return export_canonical_tracks_to_midi([empty_vocal], out_midi_path, tempo_grid=tempo_grid)

    force_cpu = free_gb is not None and free_gb < GAME_VRAM_GB[st.spec.model_id] + GAME_GPU_HEADROOM_GB
    if force_cpu and log_cb:
        log_cb(f"    [GAME ONNX] 当前空闲显存 {free_gb:.1f} GB，使用 CPU 转写。")
    enc = _create_ort_session(game_dir / "encoder.onnx", force_cpu=force_cpu)
    seg = _create_ort_session(game_dir / "segmenter.onnx", force_cpu=force_cpu)
    est = _create_ort_session(game_dir / "estimator.onnx", force_cpu=force_cpu)
    if log_cb:
        providers = " / ".join(session.get_providers()[0] for session in (enc, seg, est))
        log_cb(f"    [GAME ONNX] 编码、切分、估计首选执行器 · {providers}")
    # dur2bd / bd2dur 为 <10KB 纯索引换算辅助图，含动态 0 维 ReduceSum（CUDA EP 不支持），固定单线程 CPU 仅耗时 <0.1ms
    dur2bd = _create_ort_session(game_dir / "dur2bd.onnx", force_cpu=True)
    bd2dur = _create_ort_session(game_dir / "bd2dur.onnx", force_cpu=True)

    seg_input_names = {inp.name for inp in seg.get_inputs()}
    radius_frames = max(1, int(round(seg_radius_sec / timestep)))

    slicer = _AudioSilenceSlicer(sr=sr, threshold_db=-40.0, min_length_ms=1000, min_interval_ms=200, max_sil_kept_ms=100)
    chunks = slicer.slice(wave)

    raw_notes: List[Tuple[float, float, int, int]] = []
    for chunk_offset_s, chunk_wav in chunks:
        if len(chunk_wav) < int(0.08 * sr):
            continue
        chunk_dur_s = len(chunk_wav) / float(sr)
        x_seg, x_est, mask_t = enc.run(
            None,
            {
                "waveform": chunk_wav[None, :].astype(np.float32),
                "duration": np.array([chunk_dur_s], dtype=np.float32),
            },
        )
        known_bd = dur2bd.run(
            None,
            {
                "durations": np.array([[chunk_dur_s]], dtype=np.float32),
                "maskT": mask_t,
            },
        )[0]

        bd = known_bd
        steps = d3pm_steps if (loop_enabled and "prev_boundaries" in seg_input_names) else 1
        for step_idx in range(steps):
            seg_feed: Dict[str, np.ndarray] = {
                "x_seg": x_seg,
                "known_boundaries": known_bd,
                "maskT": mask_t,
                "threshold": np.array(seg_threshold, dtype=np.float32),
                "radius": np.array(radius_frames, dtype=np.int64),
            }
            if "language" in seg_input_names:
                seg_feed["language"] = np.array([lang_id], dtype=np.int64)
            if "prev_boundaries" in seg_input_names:
                seg_feed["prev_boundaries"] = bd
            if "t" in seg_input_names:
                t_val = float(step_idx) / float(max(steps, 1))
                seg_feed["t"] = np.array([t_val], dtype=np.float32)
            bd = seg.run(None, seg_feed)[0]

        durs, mask_n = bd2dur.run(None, {"boundaries": bd, "maskT": mask_t})
        pres, scores = est.run(
            None,
            {
                "x_est": x_est,
                "boundaries": bd,
                "maskT": mask_t,
                "maskN": mask_n,
                "threshold": np.array(est_threshold, dtype=np.float32),
            },
        )

        # 将帧时长累加为相对起始/结束时刻，遵循 GAME SaveCombinedFileCallback 逻辑
        dur_row = np.asarray(durs[0], dtype=np.float64)
        pres_row = np.asarray(pres[0], dtype=bool)
        score_row = np.asarray(scores[0], dtype=np.float64)
        valid_mask = np.asarray(mask_n[0], dtype=bool)

        cursor = 0.0
        for d_val, is_voiced, pitch_val, is_valid_n in zip(dur_row, pres_row, score_row, valid_mask):
            if not is_valid_n:
                break
            onset_rel = cursor
            offset_rel = min(chunk_dur_s, cursor + max(0.0, float(d_val)))
            cursor = offset_rel
            if not is_voiced or offset_rel - onset_rel <= 0.015:
                continue
            midi_pitch = max(0, min(127, int(round(float(pitch_val)))))
            abs_on = chunk_offset_s + onset_rel
            abs_off = chunk_offset_s + offset_rel
            vel = _estimate_velocity(wave, sr, abs_on, strength=0.65)
            raw_notes.append((abs_on, abs_off, midi_pitch, vel))

    # 单旋律顺序去重与防重叠修正（与 GAME 一致）
    raw_notes.sort(key=lambda item: (item[0], item[1], item[2]))
    clean_notes: List[Tuple[float, float, int, int]] = []
    last_end = 0.0
    for on_s, off_s, pitch, vel in raw_notes:
        adj_on = max(on_s, last_end)
        if off_s <= adj_on + 0.005:
            continue
        clean_notes.append((adj_on, off_s, pitch, vel))
        last_end = off_s

    vocal_track = CanonicalTrack(
        name=track_name,
        program=DEFAULT_VOICE,
        is_drum=False,
        notes=[
            CanonicalNote(pitch=pitch, start=on_s, end=off_s, velocity=vel)
            for on_s, off_s, pitch, vel in clean_notes
        ],
        has_native_velocity=False,
        source_engine="game",
        role="vocals",
    )
    # 先完成 GAME 推理并释放 ONNX 会话，再启动独立复音检测。
    del enc, seg, est, dur2bd, bd2dur
    if choir_weights is not None:
        from core.midi.choir import audible_candidates, lower_harmonies, resolve_vocal_phrases
        from core.midi.mix_evidence import detect_notes

        mono = vocal_track.notes
        wave_16k = soxr.resample(wave, sr, 16000) if sr != 16000 else wave
        candidates = detect_notes(wave_16k, choir_weights)
        if len(mono) < 2 and mix_reference is not None:
            candidates = audible_candidates(candidates, wave_16k, mix_reference.channels[0])
        candidates = list(candidates)
        vocal_track.notes = resolve_vocal_phrases(mono, candidates)
        if vocal_track.notes != mono:
            vocal_track.source_engine = "game+dettato"
            if log_cb:
                log_cb(f"    [合唱复核] {len(mono)} 个单旋律音符 → {len(vocal_track.notes)} 个声部音符")
    vocal_track = estimate_harmonic_velocities(vocal_track, wave, sr, min_vel=48, max_vel=115)
    vocal_track = sanitize_track_notes(vocal_track)
    vocal_track.program = match_vocal_program(vocal_track, wave, sr, log_cb)
    # 先完成单旋律力度和音色匹配，避免双声部触发整轨的合唱音色。
    if choir_weights is not None and vocal_track.source_engine == "game":
        harmony = lower_harmonies(vocal_track, candidates, wave_16k)
        if harmony:
            vocal_track.notes = sorted(vocal_track.notes + harmony, key=lambda n: (n.start, n.pitch))
            vocal_track.source_engine = "game+dettato"
            if log_cb:
                log_cb(f"    [人声] 保留主唱，在双声部乐句中接回 {len(harmony)} 个下方和声音符")
    if vocal_track.source_engine == "game+dettato":
        vocal_track.name = "Vocals (GAME + Dettato)"

    grid = tempo_grid
    if grid is None and _has_local_beat_this_ckpt(models_dir) is not None:
        wave_16k = soxr.resample(wave.astype(np.float32), sr, 16000) if sr != 16000 else wave
        grid = estimate_master_tempo(wave_16k, models_dir=models_dir, sr=16000, tempo_mode=tempo_mode, log_cb=log_cb)

    return export_canonical_tracks_to_midi([vocal_track], out_midi_path, tempo_grid=grid, ticks_per_beat=480)


# ==================== 4. MuScriptor (吉他 / 贝斯 / 其他 / 通用多乐器) ====================


def _prepare_muscriptor_audio_agc(
    wave_16k: np.ndarray,
    *,
    target_profile: str = "auto",
    mix_wave_16k: Optional[np.ndarray] = None,
) -> np.ndarray:
    """面向 MuScriptor（MelSpectrogramConditioner normalize_audio=False）的静音门控 + 混音相对软 AGC。

    核心目的：
    - 独立分离出的弱奏乐段（如交响前奏 -38 dBFS 空灵长笛或弱弦乐）远低于 MuScriptor 训练分布（-14~-18 dBFS），
      直接送入极易丢音、截断尾音或掉八度；
    - 本函数仅对送入模型识别音高/时值的副本做 1.0s 滑窗平滑增益补偿，同时设严格静音门限绝不放大底噪；
    - 当提供原曲混音 `mix_wave_16k` 且当前轨为易串音次级/残余轨（`wind` / `synth_misc` / `other`）时，
      额外启用「混音相对串音抑制」：在真正弱奏独奏段（本轨接近全混）满额托举，而在强全奏高潮下若本轨
      物理能量落后全混 >18~24 dB（纯分轨残余串音区）则平滑压低正向增益至 0 dB，防止把串音强行拉响成假音；
    - 后续频谱谐波力度恢复仍严格基于原始未增益的 `wave_16k`，因此真实强弱动态（pp -> ff）100% 保真。
    """
    if wave_16k.size < 3200:
        return wave_16k
    prof = (target_profile or "auto").lower()
    if prof in ("synth_misc", "other"):
        # 残余轨采用更克制的增益上限与更高静音门，保护真实钢片琴/竖琴前奏而不把高潮微弱混响残余拉响
        target_rms_db = -17.5
        max_gain_db = 14.0
        gate_floor_db = -48.0
    else:
        target_rms_db = -16.0
        max_gain_db = 20.0
        gate_floor_db = -54.0

    hop = 1600  # 0.1s 帧移
    win = 16000  # 1.0s 平滑窗，避免音符内部包络泵浦
    n = wave_16k.size
    pad = np.pad(wave_16k.astype(np.float64), (win // 2, win // 2))
    cs = np.concatenate(([0.0], np.cumsum(pad * pad)))
    centers = np.arange(0, n, hop)
    rms = np.sqrt(np.maximum(0.0, (cs[centers + win] - cs[centers]) / float(win)) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)
    desired_gain_db = np.clip(target_rms_db - db, -6.0, max_gain_db)
    gate = np.clip((db - gate_floor_db) / 8.0, 0.0, 1.0)

    # 混音相对串音抑制：仅作用于易串音的次级/残余轨（前景主干如 strings/bass/guitar 不受抑）
    bleed_suppress = np.ones_like(gate)
    if mix_wave_16k is not None and mix_wave_16k.size >= 3200 and prof in ("wind", "synth_misc", "other"):
        m_aligned = mix_wave_16k[:n]
        if m_aligned.size < n:
            m_aligned = np.pad(m_aligned, (0, n - m_aligned.size))
        pad_m = np.pad(m_aligned.astype(np.float64), (win // 2, win // 2))
        cs_m = np.concatenate(([0.0], np.cumsum(pad_m * pad_m)))
        rms_m = np.sqrt(np.maximum(0.0, (cs_m[centers + win] - cs_m[centers]) / float(win)) + 1e-12)
        db_m = 20.0 * np.log10(rms_m + 1e-9)
        rel_below_mix = db_m - db
        # wind: 低于全混 14~22 dB 时平滑压低正向增益；synth_misc/other: 18~26 dB（温和保护轻柔竖琴/钢片琴）
        hi_rel_db = 22.0 if prof == "wind" else 26.0
        bleed_suppress = np.clip((hi_rel_db - rel_below_mix) / 8.0, 0.0, 1.0)

    gain_db = np.where(desired_gain_db > 0.0, desired_gain_db * gate * bleed_suppress, desired_gain_db)
    gain_lin = np.interp(np.arange(n), centers, 10.0 ** (gain_db / 20.0)).astype(np.float32)
    out = (wave_16k * gain_lin).astype(np.float32)
    # 在相邻 50 ms 块的交界处取两侧最严格的增益，线性插值不会越过任一块的峰值上限。
    # 远处的单个强音不应改变其他乐句的模型输入。
    block = 800
    edges = np.arange(0, n, block)
    peaks = np.maximum.reduceat(np.abs(out), edges)
    if peaks.max() > 0.92:
        limits = 0.92 / np.maximum(peaks, 0.92)
        gains = np.minimum(np.r_[1.0, limits], np.r_[limits, 1.0])
        out *= np.interp(np.arange(n), np.r_[edges, n], gains).astype(np.float32)
    return out


_MUSCRIPTOR_CHUNK_SEC = 5.0


def _stitch_chunk_boundary_ties(
    track: CanonicalTrack,
    *,
    chunk_sec: float = _MUSCRIPTOR_CHUNK_SEC,
    boundary_tol_sec: float = 0.055,
    max_gap_sec: float = 0.075,
    attacks: Optional[set[int]] = None,
) -> CanonicalTrack:
    """缝合 MuScriptor 5.0 秒切片边界处偶发被劈成两段的同音高延续长音（不碰乐段内部真实同音重复弹奏）。"""
    if track.is_drum or len(track.notes) <= 1:
        return track
    by_pitch: Dict[int, List[CanonicalNote]] = {}
    for n in track.notes:
        by_pitch.setdefault(n.pitch, []).append(CanonicalNote(n.pitch, n.start, n.end, n.velocity))

    merged_all: List[CanonicalNote] = []
    for _p, grp in by_pitch.items():
        grp.sort(key=lambda x: (x.start, x.end))
        out_p: List[CanonicalNote] = []
        for n in grp:
            if out_p:
                prev = out_p[-1]
                gap = n.start - prev.end
                nearest_k = round(n.start / chunk_sec)
                bnd_t = nearest_k * chunk_sec
                on_boundary = (
                    nearest_k >= 1
                    and abs(prev.end - bnd_t) <= boundary_tol_sec
                    and abs(n.start - bnd_t) <= boundary_tol_sec
                )
                if on_boundary and -0.04 <= gap <= max_gap_sec and not (attacks and nearest_k in attacks):
                    prev.end = max(prev.end, n.end)
                    prev.velocity = max(prev.velocity, n.velocity)
                    continue
            out_p.append(n)
        merged_all.extend(out_p)

    merged_all.sort(key=lambda x: (x.start, x.pitch))
    return CanonicalTrack(
        name=track.name,
        program=track.program,
        is_drum=track.is_drum,
        notes=merged_all,
        control_changes=list(track.control_changes),
        has_native_velocity=track.has_native_velocity,
        source_engine=track.source_engine,
        role=track.role,
        default_muted=track.default_muted,
        aux_reason=track.aux_reason,
    )


def _iter_muscriptor_events_guarded(
    model,
    wave_agc_16k: np.ndarray,
    wave_raw_16k: np.ndarray,
    *,
    instruments: Optional[List[str]] = None,
    cond_instruments: Optional[List[str]] = None,
    mask_instruments: Optional[List[str]] = None,
    use_prelude_forcing: bool = True,
    batch_size: int = 1,
    log_cb: Optional[LogFn] = None,
    max_gen_len: int = 1024,
    max_tie_notes: int = 18,
    silent_chunk_db: float = -54.0,
):
    """带解耦无偏解码、静音块跳过、EOS 异常熔断与分角色并行策略的安全流式推理。

    关键科学发现（对应 MuScriptor arXiv:2607.08168 条件训练机制与交响/流行对照实验实证）：
    - 将多乐器候选池（如 13 种管乐、8 种残余乐器、5 种弦乐、2 种贝斯）直接塞入正向文本条件
      `model._build_conditions(chunk, inst_group)` 会正向“催眠”模型脑补不存在的乐器（如交响曲中的萨克斯、
      单条电贝斯硬拆两轨），并与跨 5s 切片的 `prelude_forcing` 抢夺控制权造成严重跨轨跳变；
    - 本函数将「正向条件 (`cond_instruments`)」与「词表硬掩码 (`mask_instruments`)」彻底解耦：
      1. 对多乐器候选池（`len(instruments) > 1`），默认设 `cond_instruments=None`（零正向催眠）、
         `mask_instruments=instruments`（仅禁止越出本分轨物理大类的词元，避免模型先验把长笛/竖琴塌缩为 voice/guitar）；
      2. 仅对单一确切乐器轨（`len(instruments) == 1`，如 `["voice"]`、`["drums"]`）同时保留正向条件与掩码；
    - 持续发声类轨（Wind/Strings/Vocals）沿用上窗未结束音，减少切片边界处的突变。
      该策略也可能延续误认的乐器，须独立核对音色和持续时长。
    - 弹拨/残余类轨（Guitar/Bass/Synth_Misc）：启用高速并发 batch + 静音块跳过 + 5s 边界缝合。
    """
    eff_mask = mask_instruments if mask_instruments is not None else instruments
    if cond_instruments is not None:
        eff_cond: Optional[List[str]] = cond_instruments
    elif eff_mask and len(eff_mask) == 1:
        eff_cond = eff_mask
    else:
        eff_cond = None

    # 若上游调用方传入的是单元测试 Mock 对象，透明回退至标准 transcribe 接口
    if not (hasattr(model, "_tokenizer") and hasattr(model, "_model") and hasattr(model, "_build_conditions")):
        audio_tensor = torch.from_numpy(wave_agc_16k).unsqueeze(0)
        yield from model.transcribe(
            (audio_tensor, 16000),
            instruments=eff_mask,
            prelude_forcing=False,
            batch_size=1,
        )
        return

    import math
    import torch.nn.functional as F
    from muscriptor.events import ChunkBoundary, OpenNoteTracker, decode_model_tokens
    from muscriptor.tokenizer.mt3 import instrument_group_from_names

    sr = 16000
    seg_dur = _MUSCRIPTOR_CHUNK_SEC
    seg_samples = int(seg_dur * sr)
    wav_t = torch.from_numpy(wave_agc_16k).float().unsqueeze(0)
    total_samples = int(wav_t.shape[-1])
    num_chunks = max(1, math.ceil(total_samples / seg_samples))

    inst_group = instrument_group_from_names(eff_cond) if eff_cond else None
    forbidden_tokens = None
    if eff_mask:
        forbidden_tokens = torch.tensor(
            model._tokenizer.forbidden_token_ids(eff_mask),
            device=model._device,
            dtype=torch.long,
        )

    eos_id = model._tokenizer.eos_id

    # 先按原始未增益分轨筛出有效非静音 5s 块，静音块 0 ms 直接跳过
    active_flags: List[bool] = []
    for i in range(num_chunks):
        s0 = i * seg_samples
        s1 = min(total_samples, s0 + seg_samples)
        raw_seg = wave_raw_16k[s0:s1]
        chunk_rms_db = (
            float(20.0 * np.log10(np.sqrt(np.mean(raw_seg.astype(np.float64) ** 2)) + 1e-12))
            if raw_seg.size > 0
            else -120.0
        )
        active_flags.append(chunk_rms_db >= silent_chunk_db)

    def _chunk_cond(i: int):
        s0 = i * seg_samples
        s1 = min(total_samples, s0 + seg_samples)
        chunk_t = wav_t[:, s0:s1]
        if chunk_t.shape[-1] < seg_samples:
            chunk_t = F.pad(chunk_t, (0, seg_samples - chunk_t.shape[-1]))
        return model._build_conditions(chunk_t.to(model._device), inst_group)[0]

    def _decode_batch(indices: List[int]) -> List[List[int]]:
        conds = [_chunk_cond(ci) for ci in indices]
        bufs: List[List[int]] = [[] for _ in indices]
        done = [False] * len(indices)
        for step in model._model.generate(
            prompt=None,
            conditions=conds,
            max_gen_len=max_gen_len,
            use_sampling=False,
            temp=1.0,
            top_k=0,
            top_p=0.0,
            cfg_coef=1.0,
            early_stop_on_token=eos_id,
            beam_size=1,
            forbidden_tokens=forbidden_tokens,
        ):
            row = step.tolist()
            for j in range(len(indices)):
                if not done[j]:
                    tok = int(row[j])
                    if tok == eos_id:
                        done[j] = True
                    else:
                        bufs[j].append(tok)
        return bufs

    def _raw_token_stream():
        if not use_prelude_forcing:
            # 批次成功后才接收音符，缩小批量重试时保持窗口顺序且不会重复写入。
            active_indices = [i for i, ok in enumerate(active_flags) if ok]
            chunk_tokens: Dict[int, List[int]] = {}
            offset = 0
            limit = batch_size
            while offset < len(active_indices):
                indices = active_indices[offset : offset + limit]
                try:
                    tokens = _decode_batch(indices)
                except torch.cuda.OutOfMemoryError:
                    if len(indices) == 1:
                        raise
                    limit = len(indices) // 2
                else:
                    chunk_tokens.update(zip(indices, tokens))
                    offset += len(indices)
                    if log_cb:
                        log_cb(f"    [MuScriptor] 解码 {offset}/{len(active_indices)} 个有效窗口")
                    continue
                torch.cuda.empty_cache()
                if log_cb:
                    log_cb(f"    [MuScriptor] 显存不足，批量降到 {limit} 后重试。")
            for i in range(num_chunks):
                next_seek = (i + 1) * seg_dur if (i + 1) < num_chunks else None
                yield ChunkBoundary(i * seg_dur, next_seek)
                for tok in chunk_tokens.get(i, ()):
                    yield tok
            return

        # 持续管弦高精度模式：带 EOS/溢出熔断的 prelude_forcing=True
        tracker = OpenNoteTracker(model._tokenizer._vocab, model._tokenizer.frame_rate)
        prev_clean = True
        for i in range(num_chunks):
            next_seek = (i + 1) * seg_dur if (i + 1) < num_chunks else None
            if log_cb and active_flags[i]:
                log_cb(f"    [MuScriptor] 正在解码第 {i + 1}/{num_chunks} 窗")
            bnd = ChunkBoundary(i * seg_dur, next_seek)

            if not active_flags[i]:
                tracker.feed(bnd)
                yield bnd
                prev_clean = False
                continue

            conds = [_chunk_cond(i)]
            tracker.feed(bnd)
            open_keys = tracker.open_keys()
            prompt = None
            if i > 0 and prev_clean and len(open_keys) <= max_tie_notes:
                prompt = torch.tensor(
                    [model._tokenizer.tie_section_token_ids(open_keys)],
                    device=model._device,
                    dtype=torch.long,
                )
            elif len(open_keys) > max_tie_notes:
                tracker = OpenNoteTracker(model._tokenizer._vocab, model._tokenizer.frame_rate)
                tracker.feed(bnd)

            yield bnd

            hit_eos = False
            for step in model._model.generate(
                prompt=prompt,
                conditions=conds,
                max_gen_len=max_gen_len,
                use_sampling=False,
                temp=1.0,
                top_k=0,
                top_p=0.0,
                cfg_coef=1.0,
                early_stop_on_token=eos_id,
                beam_size=1,
                forbidden_tokens=forbidden_tokens,
            ):
                tok = int(step.item())
                if tok == eos_id:
                    hit_eos = True
                    break
                tracker.feed(tok)
                yield tok

            if not hit_eos:
                warnings.warn(
                    f"chunk {i} (seek={i * seg_dur:.1f}s) did not emit EOS within {max_gen_len} tokens; resetting tie state",
                    RuntimeWarning,
                    stacklevel=2,
                )
                tracker = OpenNoteTracker(model._tokenizer._vocab, model._tokenizer.frame_rate)
                prev_clean = False
            else:
                prev_clean = True

    yield from decode_model_tokens(
        _raw_token_stream(),
        model._tokenizer._vocab,
        model._instrument_for_program,
        frame_rate=model._tokenizer.frame_rate,
    )


def _resolve_muscriptor_dtype(precision: str, device: str) -> torch.dtype:
    """根据计算设备与精度选择 MuScriptor 最优权重类型。"""
    if torch.device(device).type != "cuda":
        return torch.float32
    actual = cuda_precision((precision or "BF16").upper(), device)
    return {"BF16": torch.bfloat16, "FP16": torch.float16, "FP32": torch.float32}[actual]


def _load_muscriptor_model(weights_path: Path, device: str, dtype: torch.dtype):
    """在 CPU 完成权重加载和类型转换，再将单份模型送入 CUDA。"""
    from core.midi.muscriptor_loader import load_cpu

    target = torch.device(device)
    if target.type not in ("cuda", "cpu"):
        from muscriptor import TranscriptionModel
        return TranscriptionModel.load_model(weights_path=weights_path, device=device, dtype=dtype)

    model = load_cpu(weights_path, dtype)
    if target.type == "cpu":
        return model
    model._model.to(target)
    # muscriptor 0.4.0 的条件编码器另外保存设备，Module.to 不会更新这些字段。
    model._device = target
    provider = model._model.condition_provider
    provider.device = target
    for conditioner in provider.conditioners.values():
        conditioner.device = target
    return model


def _muscriptor_batch_size(free_gb: Optional[float], dtype: torch.dtype) -> int:
    """用模型驻留后的空闲显存给解码批次留余量。"""
    budget = (free_gb or 0.0) / (2 if dtype == torch.float32 else 1)
    for threshold, batch in ((8, 8), (5, 4), (3, 2)):
        if budget >= threshold:
            return batch
    return 1


def _discard_padded_onsets(grouped: Dict[Tuple[int, bool], CanonicalTrack], duration: float) -> None:
    """原地移除末窗补零区内的起音，保留录音内开始、跨出终点的延音。"""
    for key, track in list(grouped.items()):
        track.notes = [note for note in track.notes if note.start < duration]
        if not track.notes:
            del grouped[key]


def _retry_muscriptor(infer):
    """每次重新构建独立的解码状态。写出前的单窗显存不足才重启 CPU 推理。"""
    from functools import wraps

    @wraps(infer)
    def run(audio_path, out_midi_path, **options):
        device = options.get("device")
        if device is None:
            device = "cuda" if cuda_ready() else "cpu"
        if torch.device(device).type != "cuda":
            options["device"] = device
            return infer(audio_path, out_midi_path, **options)
        log = options.get("log_cb") or (lambda _: None)
        precision = cuda_precision((options.get("precision") or "BF16").upper(), device)
        while True:
            options.update(device=device, precision=precision)
            try:
                return infer(audio_path, out_midi_path, **options)
            except torch.cuda.OutOfMemoryError:
                if device == "cpu":
                    raise
                log("    [MuScriptor] CUDA 加载或单窗解码显存不足，使用 CPU 重新转写。")
                device, precision = "cpu", "FP32"
            except RuntimeError as exc:
                if precision == "FP32" or not precision_failure(exc):
                    raise
                precision = lower_precision_mode(precision)
                log(f"    [MuScriptor] {exc}，改用 CUDA {precision} 重试。")
            gc.collect()
            torch.cuda.empty_cache()
    return run


@_retry_muscriptor
def transcribe_muscriptor(
    audio_path: str | Path,
    out_midi_path: str | Path,
    *,
    models_dir: str | Path,
    base_dir: Optional[Path] = None,
    preferred_variant: str = "auto",
    precision: str = "BF16",
    target_profile: str = "auto",
    device: Optional[str] = None,
    tempo_grid: Optional[MasterTempoGrid] = None,
    tempo_mode: str = TEMPO_MODE_STEADY,
    recover_velocity: bool = True,
    refine_onsets: bool = True,
    reference_mix_path: Optional[str | Path | MixReference] = None,
    palette: Palette = Palette(),
    log_cb: Optional[LogFn] = None,
) -> Path:
    """使用 MuScriptor（本地 safetensors + 解耦无偏解码 + 统一后处理管线）转写多乐器至标准 SMF-1 MIDI。

    相比上游原生导出，本函数直接读取纯净秒数音符流，将多乐器正向条件与家族词表掩码彻底解耦以减少
    跨轨漂移与幻觉乐器，绕过双轨重复 set_tempo 与隐式 bar_offset 偏移，并补全频谱谐波力度与起音精修。
    """
    from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
    from muscriptor.models.lm import TorchAutocast

    dtype = _resolve_muscriptor_dtype(precision, device)
    is_cuda = torch.device(device).type == "cuda"
    free_gb, total_gb = _cuda_memory_gb(device) if is_cuda else (None, None)
    capacity = total_gb or 0.0
    if free_gb is not None:
        capacity = min(capacity, free_gb + 1.0)
    recommended = recommend_muscriptor_variant(capacity, "FP32" if dtype == torch.float32 else "FP16")
    st = get_best_available_muscriptor_model(
        models_dir, preferred_variant=preferred_variant, recommended_variant=recommended,
    )
    if st is None:
        raise FileNotFoundError("本地没有符合所选档位的 MuScriptor 权重，请先前往组件下载。")
    instruments = MUSCRIPTOR_INSTRUMENT_GROUPS.get(target_profile.lower())

    # 先转为 16kHz mono float32 tensor，确保 mp3/m4a/aac/opus/flac 均可靠解码
    wave_16k = load_audio_resampled(audio_path, target_sr=16000, mono=True, base_dir=base_dir)
    is_silent_stem = wave_16k.size == 0 or float(np.max(np.abs(wave_16k))) < 1e-5
    if not is_silent_stem:
        rms_db = float(20.0 * np.log10(np.sqrt(np.mean(wave_16k.astype(np.float64) ** 2)) + 1e-12))
        win_len = 8000  # 0.5 秒滑窗统计活跃帧 P95，避免纯分轨残余底噪触发幻觉音符
        if wave_16k.size >= win_len:
            n_win = wave_16k.size // win_len
            frames = wave_16k[: n_win * win_len].reshape(n_win, win_len)
            frms_db = 20.0 * np.log10(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-12)
            p95_db = float(np.percentile(frms_db, 95))
        else:
            p95_db = rms_db
        if rms_db < -50.0 and p95_db < -46.0:
            is_silent_stem = True
            if log_cb:
                log_cb(
                    f"    [MuScriptor 跳过] 音轨能量低于有效乐器阈值（RMS {rms_db:.1f} dBFS / P95 {p95_db:.1f} dBFS），"
                    "判定为空轨/残余串音，跳过转写以避免幻觉音符。"
                )

    if is_silent_stem:
        empty_track = CanonicalTrack(
            name="MuScriptor (Empty)",
            program=0,
            is_drum=False,
            has_native_velocity=False,
            source_engine="muscriptor",
            role=target_profile,
        )
        return export_canonical_tracks_to_midi([empty_track], out_midi_path, tempo_grid=tempo_grid)

    total_dur_s = len(wave_16k) / 16000.0
    register_plans = []
    model = None
    tight_memory = False
    bias_hook = None
    try:
        if is_cuda:
            torch.cuda.empty_cache()
            free_gb, _ = _cuda_memory_gb(device)
            variant = st.spec.model_id.removeprefix("muscriptor_")
            # Large 用单批次预算判断能否启动，界面仍展示高并发保守峰值。
            half_gb, fp32_gb = (5.0, 9.0) if variant == "large" else MUSCRIPTOR_VRAM_GB[variant]
            single_batch_gb = fp32_gb if dtype == torch.float32 else half_gb
            tight_memory = free_gb is not None and free_gb < single_batch_gb + 0.5
            if tight_memory and log_cb:
                log_cb(f"    [MuScriptor] 当前空闲显存 {free_gb:.1f} GB，优先尝试 CUDA 单窗推理。")

        model = _load_muscriptor_model(st.ckpt_path, device, dtype)
        if log_cb:
            log_cb(f"    [MuScriptor] 使用 {st.spec.short_name}（{device.upper()} · {str(dtype).split('.')[-1]}）")
        # 严格对齐 LMModel.autocast 与权重 dtype，避免 BF16 权重在 CUDA 上被误设为 FP16 autocast
        if is_cuda and dtype in (torch.bfloat16, torch.float16):
            model._model.autocast = TorchAutocast(enabled=True, device_type="cuda", dtype=dtype)
        else:
            model._model.autocast = TorchAutocast(enabled=False)

        instruments, bias_hook = guide_muscriptor(model, instruments, palette)
        model_groups = (tuple(model._tokenizer.group_program_map.values())
                        if palette.mode == "exact" else ())
        prof_key = (target_profile or "auto").lower()
        mix_wave_16k: Optional[np.ndarray] = None
        if reference_mix_path is not None and prof_key in ("wind", "synth_misc", "other"):
            try:
                ref = (reference_mix_path if isinstance(reference_mix_path, MixReference)
                       else MixReference(reference_mix_path, base_dir))
                if ref.path.is_file() and ref.path.resolve() != Path(audio_path).resolve():
                    mix_wave_16k = ref.channels[0]
            except Exception:
                mix_wave_16k = None

        wave_for_model = _prepare_muscriptor_audio_agc(
            wave_16k,
            target_profile=target_profile,
            mix_wave_16k=mix_wave_16k,
        )
        # 持续发声管弦/人声轨启用防熔断 prelude_forcing=True 缓解 5s 截断与跨轨乱跳；
        # 弹拨/残余轨启用高速并发 batch + 静音跳过 + 5s 边界缝合，兼顾质量与 3~5 倍推理速度。
        use_pf = prof_key in ("wind", "strings", "vocals", "lead_vocals", "backing_vocals", "auto", "full_mix")
        fast_batch = 1
        if not use_pf and is_cuda and not tight_memory:
            free_after_load, _ = _cuda_memory_gb(device)
            fast_batch = _muscriptor_batch_size(free_after_load, dtype)

        # 直接采集音频零点对齐（t=0.0s）的纯净 NoteStart/NoteEnd 事件流
        open_notes: Dict[int, Tuple[int, bool, str, int, float]] = {}
        grouped: Dict[Tuple[int, bool], CanonicalTrack] = {}
        for ev in _iter_muscriptor_events_guarded(
            model,
            wave_for_model,
            wave_16k,
            instruments=instruments,
            use_prelude_forcing=use_pf,
            batch_size=fast_batch,
            log_cb=log_cb,
        ):
            if isinstance(ev, ProgressEvent):
                continue
            if isinstance(ev, NoteStartEvent):
                is_drum = ev.instrument == "drums"
                program = 0 if is_drum else int(model._program_for_instrument(ev.instrument))
                name = ev.instrument.replace("_", " ")
                open_notes[ev.index] = (program, is_drum, name, int(ev.pitch), float(ev.start_time))
            elif isinstance(ev, NoteEndEvent):
                started = open_notes.pop(ev.start_event_index, None)
                if started is None:
                    continue
                program, is_drum, name, pitch, start_s = started
                if not is_drum and (pitch < 21 or pitch > 108):
                    continue
                end_s = max(start_s + 0.025, min(float(ev.end_time), start_s + 8.0))
                key = (program, is_drum)
                if key not in grouped:
                    grouped[key] = CanonicalTrack(
                        name=name,
                        program=program,
                        is_drum=is_drum,
                        has_native_velocity=False,
                        source_engine="muscriptor",
                        role=target_profile,
                    )
                grouped[key].notes.append(CanonicalNote(pitch=pitch, start=start_s, end=end_s, velocity=80))

        # 优雅收口曲尾或异常未闭合音符（封顶最长 4.0s，防止丢 EOS 产生百秒长滞留音）
        for program, is_drum, name, pitch, start_s in open_notes.values():
            if not is_drum and (pitch < 21 or pitch > 108):
                continue
            key = (program, is_drum)
            if key not in grouped:
                grouped[key] = CanonicalTrack(
                    name=name,
                    program=program,
                    is_drum=is_drum,
                    has_native_velocity=False,
                    source_engine="muscriptor",
                    role=target_profile,
                )
            capped_end = min(total_dur_s, start_s + 4.0)
            grouped[key].notes.append(
                CanonicalNote(pitch=pitch, start=start_s, end=max(start_s + 0.08, capped_end), velocity=80)
            )

        _discard_padded_onsets(grouped, total_dur_s)
        if prof_key == "wind":
            from core.midi.wind_register import apply_shifted, review_register, shifted_assignments

            def listen(starts, offset=0.0):
                # 只重解疑似错轨乐句所在的窗，不增加并行批量和权重副本。
                for k in sorted({int((t - offset) // 5) for t in starts if t >= offset}):
                    begin = k * 5 + offset
                    first = int(begin * 16000)
                    region = slice(first, first + 80000)
                    for event in _iter_muscriptor_events_guarded(
                        model, wave_for_model[region], wave_16k[region],
                        instruments=instruments, use_prelude_forcing=False,
                    ):
                        if isinstance(event, NoteStartEvent) and event.instrument != "drums":
                            yield (begin + float(event.start_time), int(event.pitch),
                                   int(model._program_for_instrument(event.instrument)))

            reassigned = review_register(grouped, listen)
            register_plans = shifted_assignments(grouped, listen)
            if reassigned and log_cb:
                log_cb(f"    [MuScriptor] 独立分窗复核越界管乐，调整 {reassigned} 个音的归属")
    finally:
        if bias_hook is not None:
            bias_hook.remove()
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 合理校准 MuScriptor 少数偏尖锐/违和的默认 GM 音色映射：
    # 1. flutes 默认组首项是 72 (Piccolo 短笛，比长笛高八度且极刺耳)，仅当全轨纯处极高音短笛域才保留 72，否则改用标准 73 (Flute 长笛)；
    # 2. synth_pad 默认 88 (New Age Pad，带高频金属铃铛攻击声)，在残余/通用轨中改用温和顺耳的 89 (Warm Pad)。
    for tr in grouped.values():
        if tr.is_drum or not tr.notes:
            continue
        low_name = tr.name.lower()
        if tr.program == 72 and "flute" in low_name:
            pitches = [n.pitch for n in tr.notes]
            if min(pitches) < 74 or float(np.median(pitches)) < 86.0:
                tr.program = 73
        elif tr.program == 88 and "synth pad" in low_name:
            tr.program = 89

    # 统一音乐化后处理：
    # 1. 有界瞬态精修（保护起音精度）；
    # 2. 声学欠延修补仅用于拨弦/击弦类（吉他/贝斯/钢琴/竖琴），严禁对拉弦/管乐/合唱强行拉长，
    #    完整保留交响弦乐跳弓（Spiccato）与管乐吐音的颗粒感；
    # 3. 跨子轨同音重影去重（彻底消灭 4 种管乐同时叠吹同一音符变走调风琴墙）；
    # 4. 同分轨统一等响 dB 标尺双尺度协同力度恢复。
    prof_low = (target_profile or "other").lower()
    cleaned_tracks: List[CanonicalTrack] = []
    decoded_tracks = list(grouped.values())
    attacks = None
    shared_tracker = None
    if prof_low == "guitar":
        # 在缝合及按声部延音之前归轨，避免同一把吉他的重拨被前一轨尾音覆盖。
        decoded_tracks = stabilize_guitar_tracks(decoded_tracks, wave_16k)
        attacks = boundary_attacks(wave_16k)
        if len(decoded_tracks) > 1:
            from core.midi.postprocess import _PitchEnergyTracker

            # 各把吉他在同一分轨中，延音证据只需计算一次。
            shared_tracker = _PitchEnergyTracker(wave_16k, 16000)
    for tr in decoded_tracks:
        cur = _stitch_chunk_boundary_ties(tr, attacks=attacks)
        cur = sanitize_track_notes(cur)
        if refine_onsets:
            cur = refine_onsets_to_audio(cur, wave_16k, 16000)
        is_plucked_or_struck = (
            prof_low in ("guitar", "bass", "piano")
            or cur.program in (0, 1, 2, 4, 5, 6, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 46, 47)
        )
        if not cur.is_drum and is_plucked_or_struck:
            cur = repair_premature_offsets_from_audio(cur, wave_16k, 16000, _tracker=shared_tracker)
        cur = sanitize_track_notes(cur)
        if cur.notes:
            cleaned_tracks.append(cur)
    del shared_tracker

    if len(cleaned_tracks) > 1:
        cleaned_tracks = deduplicate_cross_track_overlaps(cleaned_tracks, stem_role=prof_low)
    if len(cleaned_tracks) > 1 or prof_low in ("strings", "wind", "bass", "synth_misc"):
        cleaned_tracks = consolidate_voice_leading_hops(
            cleaned_tracks, stem_role=prof_low, wave_16k=wave_16k
        )

    if register_plans:
        moved = apply_shifted(cleaned_tracks, register_plans)
        if moved and log_cb:
            log_cb(f"    [MuScriptor] 错位复听调整了 {moved} 个管乐音符的归属")

    # 拨弦分轨在归轨与去重完成后再校准释放时间，避免旧的延音规则二次覆盖。
    if prof_low in ("guitar", "bass") and cleaned_tracks and is_cuda and dettato_device() == "cuda":
        from core.midi.mix_evidence import detect_candidates
        from core.midi.plucked import align_offsets, join_bass_ties, restore_bass_gaps, restore_guitar_repeats

        evidence = get_model_status("dettato_notes", models_dir)
        if evidence.is_ready:
            try:
                candidates = list(detect_candidates(wave_16k, evidence.ckpt_path))
                cleaned_tracks, count = align_offsets(cleaned_tracks, candidates, guitar=prof_low == "guitar")
                if log_cb:
                    log_cb(f"    [Dettato] {prof_low} 分轨校准 {count} 个音尾")
                if prof_low == "guitar":
                    cleaned_tracks, added = restore_guitar_repeats(cleaned_tracks, candidates)
                    if isinstance(reference_mix_path, MixReference):
                        reference_mix_path.guitar_cues[Path(audio_path)] = tuple(candidates)
                    if added and log_cb:
                        log_cb(f"    [吉他] 补回 {added} 个重拨或扫弦漏音")
                else:
                    cleaned_tracks, added = restore_bass_gaps(
                        cleaned_tracks, candidates, chunk_sec=_MUSCRIPTOR_CHUNK_SEC
                    )
                    if added and log_cb:
                        log_cb(f"    [贝斯] 补回切窗处 {added} 个漏音")
                    cleaned_tracks, joined = join_bass_ties(cleaned_tracks, candidates, wave_16k)
                    if joined and log_cb:
                        log_cb(f"    [贝斯] 接回 {joined} 处被拆开的持续音")
            except (OSError, ImportError, RuntimeError, ValueError) as exc:
                if log_cb:
                    log_cb(f"    [Dettato] 保留原有拨弦音尾：{exc}")

    if recover_velocity and cleaned_tracks:
        drum_part = [
            estimate_harmonic_velocities(tr, wave_16k, 16000) if tr.is_drum else tr
            for tr in cleaned_tracks
        ]
        processed_tracks = estimate_harmonic_velocities_grouped(drum_part, wave_16k, 16000)
    else:
        processed_tracks = cleaned_tracks

    if model_groups and prof_low not in VOCAL_ROLES:
        resolve_groups(processed_tracks, palette, model_groups)
    # 配器锁定可能把组首的净音、过载改为其他奏法，按最终音色决定是否补表情。
    if prof_low == "guitar" and recover_velocity and processed_tracks:
        processed_tracks = balance_guitar_velocities(processed_tracks, wave_16k)
    if prof_low in VOCAL_ROLES:
        for track in processed_tracks:
            if track.notes and not track.is_drum:
                track.program = match_vocal_program(track, wave_16k, 16000, log_cb)

    grid = tempo_grid
    if grid is None:
        grid = estimate_master_tempo(
            wave_16k,
            models_dir=models_dir,
            sr=16000,
            tempo_mode=tempo_mode,
            device=device,
            log_cb=log_cb,
        )

    return export_canonical_tracks_to_midi(
        processed_tracks,
        out_midi_path,
        tempo_grid=grid,
        ticks_per_beat=480,
    )


# ==================== 5. 统一路由与多轨总谱合并 ====================


def make_score_reviewer(audio_path, models_dir, base_dir=None, log_cb=None, check_cancelled=None, *,
                        reference=None, fusion=False, palette=Palette()):
    """合谱时复用混音起音，主谱与待试听的补音参考分开保存。"""
    from core.midi.accompaniment import align_accompaniment
    from core.midi.ensemble import has_ensemble, review_ensemble
    from core.midi.mix_evidence import detect_candidates, load_detector
    from core.midi.ownership import resolve_brass
    from core.midi.held import HeldReview
    from core.midi.residual_piano import review_chords, review_piano
    from core.midi.recovery import recover_missing
    from core.midi.review import ReviewedScore
    from core.midi.stereo import stereo_candidates
    from core.midi.sustain import reconcile_sustains
    from core.midi.woodwind import separate_inner_voice

    if not audio_path or not Path(audio_path).is_file():
        return None
    status = get_model_status("dettato_notes", models_dir)
    if not status.is_ready:
        return None

    def load(path):
        if check_cancelled:
            check_cancelled()
        if log_cb:
            log_cb(f"    [Dettato] 复核起音与音尾：{Path(path).name}")
        return load_audio_resampled(path, target_sr=16000, mono=True, base_dir=base_dir)

    def review(original, merged, paths):
        from functools import cache

        @cache
        def detector():
            return load_detector(status.ckpt_path)

        ensemble = has_ensemble(merged) and all(
            paths.get(k) and Path(paths[k]).is_file() for k in ("wind", "strings")
        )
        held = HeldReview(merged) if ensemble else None

        def detect(wave, role=None):
            observer = held.observer(role) if held and role else None
            return list(detect_candidates(
                wave, status.ckpt_path, check_cancelled, detector=detector, observe=observer,
            ))

        # 多个有调声部可用时再比对侧声道，鼓组与单轨独奏不触发额外推理。
        stereo = sum(bool(t.notes) and not t.is_drum and not t.default_muted for t in merged) >= 2

        @cache
        def mixture():
            if check_cancelled:
                check_cancelled()
            if log_cb:
                log_cb(f"    [Dettato] 复核原声起音与音尾：{Path(audio_path).name}")
            mid, side = (reference or MixReference(audio_path, base_dir)).channels
            return detect(mid, "mix"), side if stereo else None

        def events():
            return ((n.pitch, n.start) for n in mixture()[0])

        tracks = recover_missing(original, merged, events)
        changes, notes = [], []
        side_hits = []
        if stereo:
            mix, side = mixture()
            if mix and side is not None:
                if log_cb:
                    log_cb("    [Dettato] 核对侧声道的持续音与独立起音…")
                side_hits = detect(side)
        if held and mixture()[0]:
            mix = mixture()[0]
            wind_wave = load(paths["wind"])
            wind = detect(wind_wave, "wind")
            if wind:
                strings_wave = load(paths["strings"])
                stems = {"wind": wind, "strings": detect(strings_wave, "strings")}
                restored = review_ensemble(tracks, mix, stems, wind_wave)
                if side_hits:
                    restored = reconcile_sustains(restored, mix, side_hits, stems)
                tracks_after, changes = resolve_brass(
                    restored, wind_wave, strings_wave, stems, mix, baseline=tracks,
                    observe_double=held.observe_double,
                )
                if log_cb:
                    count = sum(len(t.notes) for t in restored) - sum(len(t.notes) for t in tracks)
                    moved = sum(bool(c["target"]) for c in changes)
                    log_cb(f"    [MIDI] 管弦复核音符净变化 {count:+d}，调整归属 {moved} 音，柔化 {len(changes)-moved} 音")
                tracks = tracks_after
                del wind_wave, strings_wave

        before_fusion = tracks
        if fusion:
            from core.midi.dettato import transcribe_mix
            from core.midi.score_fusion import fuse_score

            if check_cancelled:
                check_cancelled()
            detector.cache_clear()
            log = log_cb or (lambda _: None)
            log("    [联合转谱] 正在用整曲速写复核乐器归属与遗漏的长音…")
            sketch = transcribe_mix(audio_path, models_dir, log, palette=palette)
            if check_cancelled:
                check_cancelled()
            tracks = fuse_score(tracks, mixture()[0], lambda: sketch, palette, log)
        if stereo and not ensemble:
            tracks = align_accompaniment(tracks, mix)
            if fusion:
                from core.midi.guitar_fusion import (
                    complete_guitar_chords, reconnect_guitar, recover_short_chords, restore_short_guitar,
                )
                from core.midi.wind_fusion import extend_alto_solo, recover_missing_woodwinds

                revised = reconnect_guitar(tracks, mix, sketch, palette)
                if log_cb and revised is not tracks:
                    log_cb("    [吉他] 接回其他伴奏中跨窗转到键盘的电吉他乐句")
                tracks = revised
                revised = restore_short_guitar(tracks, mix, sketch, palette)
                if log_cb and revised is not tracks:
                    log_cb(f"    [吉他] 从键盘短音与混音接回 {len(revised[-1].notes)} 个拨弦音")
                tracks = revised
                revised = recover_missing_woodwinds(tracks, mix, sketch, palette)
                if log_cb and revised is not tracks:
                    count = sum(len(t.notes) for t in revised) - sum(len(t.notes) for t in tracks)
                    log_cb(f"    [管乐] 依据原声起音和速写乐句补回 {count} 个木管音")
                tracks = revised
                revised = extend_alto_solo(tracks, mix, sketch, palette)
                if log_cb and revised is not tracks:
                    log_cb("    [管乐] 接回合奏中中断的中音萨克斯独奏")
                tracks = revised
                revised = complete_guitar_chords(tracks, mix, sketch, palette)
                if log_cb and revised is not tracks:
                    count = sum(len(t.notes) for t in revised) - sum(len(t.notes) for t in tracks)
                    log_cb(f"    [吉他] 从反复扫弦中补回 {count} 个和弦低音")
                tracks = revised
                revised = recover_short_chords(tracks, mix, sketch, palette)
                if log_cb and revised is not tracks:
                    count = sum(len(t.notes) for t in revised) - sum(len(t.notes) for t in tracks)
                    log_cb(f"    [吉他] 从重复的电吉他短奏中补回 {count} 个音")
                tracks = revised
        if side_hits:
            stereo_candidates(tracks, mix, side_hits, observations=notes)
            if log_cb:
                log_cb(f"    [MIDI] 另存 {len(notes)} 个补音参考，默认不发声")
        # 补音检索先看未暂存的完整谱面，避免同一音同时列为补音和原轨暂存。
        records = {"notes": notes, "changes": changes}
        piano_sustains = None
        if held:
            tracks, parked = held.apply(tracks)
            tracks = separate_inner_voice(tracks)
            if parked:
                records["held"] = parked
                if log_cb:
                    log_cb(f"    [MIDI] 证据较弱或疑似加倍的短音 {len(parked)} 个已静默保留，可在钢琴窗恢复原轨")
        if stereo and not ensemble and paths.get("piano") and paths.get("other"):
            tracks, residual = review_piano(tracks, mix, side_hits, before_fusion=before_fusion)
            if residual:
                records.setdefault("held", []).extend(residual)
                if log_cb:
                    log_cb(f"    [MIDI] 其他伴奏里有 {len(residual)} 个钢琴音在原曲中没找到对应起音，已暂存，可试听恢复。")
        if stereo and not ensemble and paths.get("other") and palette.mode == "auto":
            tracks, chords = review_chords(tracks, mix, side_hits)
            if chords:
                records.setdefault("held", []).extend(chords)
                if log_cb:
                    log_cb(f"    [MIDI] 其他伴奏中有 {len(chords)} 个密集和弦音缺少原声依据，已暂存，可试听恢复。")
        if fusion and stereo and not ensemble:
            from core.midi.guitar_fusion import restore_high_guitar, restore_upper_guitar, tighten_short_strums
            from core.midi.piano_release import prepare_piano_releases
            from core.midi.synth_fusion import restore_synth_parts
            from core.midi.wind_fusion import complete_brass, restore_woodwind_phrases

            revised = restore_woodwind_phrases(tracks, mix, sketch, palette, original=original)
            if log_cb and revised is not tracks:
                log_cb(f"    [管乐] 归并分散的木管乐句，{revised[-1].name}共 {len(revised[-1].notes)} 个音")
            tracks = revised
            tracks, doubles = restore_high_guitar(tracks, mix, sketch, palette)
            if doubles:
                records.setdefault("held", []).extend(doubles)
                if log_cb:
                    log_cb(f"    [吉他] 从贝斯分轨接回电吉他，暂存 {len(doubles)} 个疑似重复的合成器音")
            revised = tighten_short_strums(tracks, mix, sketch, palette)
            if log_cb and revised is not tracks:
                log_cb("    [吉他] 按反复短奏和混音音尾收短拖音")
            tracks = revised
            revised = complete_brass(tracks, mix, sketch, palette)
            if log_cb and revised is not tracks:
                added = sum(len(t.notes) for t in revised) - sum(len(t.notes) for t in tracks)
                log_cb(f"    [铜管] 在已有铜管乐句中接回 {added} 个音")
            tracks = revised
            piano_path = paths.get("piano")
            if piano_path and Path(piano_path).is_file():
                revised, piano_sustains = prepare_piano_releases(tracks, mix, sketch, palette, lambda: load(piano_path))
                if log_cb and (revised is not tracks or piano_sustains):
                    log_cb("    [钢琴] 根据分轨谐波修复提前松键或短奏拖尾")
                tracks = revised
            revised = restore_synth_parts(tracks, mix, sketch, palette)
            if log_cb and revised is not tracks:
                log_cb("    [合成器] 将伴奏中误归合唱的主奏与铺底分轨")
            tracks = revised
            if palette.mode == "auto":
                from core.midi.score_fusion import restore_string_line, restore_string_unisons
                from core.midi.voice_review import review as review_voices
                from core.midi.wind_fusion import restore_brass_chords, restore_sax_descent

                guitar = paths.get("guitar")
                cues = (reference.guitar_cues.get(Path(guitar), ())
                        if guitar and isinstance(reference, MixReference) else ())
                tracks = review_voices(
                    tracks, mix, sketch, audio_path, paths, models_dir, log, check_cancelled,
                    guitar_cues=cues,
                )
                revised = restore_string_unisons(tracks, original, merged, sketch)
                if log_cb and revised is not tracks:
                    count = sum(len(t.notes) for t in revised) - sum(len(t.notes) for t in tracks)
                    log_cb(f"    [弦乐] 接回合谱时与钢琴或吉他同音的 {count} 个弦乐音")
                tracks = revised
                other_path = paths.get("other")
                if other_path and Path(other_path).is_file():
                    revised = restore_string_line(tracks, mix, sketch, lambda: load(other_path))
                    if log_cb and revised is not tracks:
                        count = sum(len(t.notes) for t in revised) - sum(len(t.notes) for t in tracks)
                        log_cb(f"    [弦乐] 根据伴奏分轨的持续谐波接回 {count} 个长音")
                    tracks = revised
                revised = restore_brass_chords(tracks, original, sketch, records.get("held", ()))
                if log_cb and revised is not tracks:
                    log_cb("    [铜管] 将错分到键盘的短句并回原有铜管轨")
                tracks = revised
                # 先完成声部补音，再归并下行独奏，避免速写的邻近半音也被补进单声部。
                revised = restore_sax_descent(tracks, mix, sketch)
                if log_cb and revised is not tracks:
                    log_cb("    [管乐] 将跨窗变成合成器的下行乐句接回中音萨克斯")
                tracks = revised
                revised = restore_upper_guitar(tracks, sketch, cues)
                if log_cb and revised is not tracks:
                    log_cb("    [吉他] 接回速写与分轨共同支持的高声部")
                tracks = revised
        if any(records.values()) or piano_sustains:
            return ReviewedScore(tracks, records, piano_sustains)
        return tracks

    return review


def classify_stem_role(stem_filename: str) -> str:
    """根据分离输出的音轨文件名识别其对应的标准乐器角色。"""
    # 只认末尾的分轨标签，歌曲名可能本身含有乐器名。
    lower = "_(" + Path(stem_filename).stem.lower().rsplit("_(", 1)[-1]
    if lower in ("_(残余人声对照)", "_(sw人声参考)", "_(vocals_sw_debug)"):
        return "diagnostic"
    if "_(piano)" in lower:
        return "piano"
    if "_(drums)" in lower:
        return "drums"
    if "_(主唱干声_lead)" in lower or "_(lead" in lower:
        return "lead_vocals"
    if "_(和声_backing)" in lower or "_(backing" in lower:
        return "backing_vocals"
    if "_(vocals_all)" in lower or "_(vocals)" in lower:
        return "vocals"
    if "_(guitar)" in lower:
        return "guitar"
    if "_(bass)" in lower:
        return "bass"
    if "_(strings)" in lower:
        return "strings"
    if "_(wind)" in lower:
        return "wind"
    if "_(synth_misc)" in lower:
        return "synth_misc"
    if "_(other)" in lower:
        return "other"
    if "_(instrumental" in lower:
        return "full_mix"
    return "other"


def transcribe_stem_to_midi(
    *,
    audio_path: str | Path,
    stem_role: str,
    out_midi_path: str | Path,
    models_dir: str | Path,
    base_dir: Optional[Path] = None,
    precision: str = "BF16",
    muscriptor_variant: str = "auto",
    game_language: str = "auto",
    piano_pedal_mode: str = PIANO_PEDAL_BAKE,
    tempo_grid: Optional[MasterTempoGrid] = None,
    tempo_mode: str = TEMPO_MODE_STEADY,
    reference_mix_path: Optional[str | Path | MixReference] = None,
    palette: Palette = Palette(),
    log_cb: Optional[LogFn] = None,
) -> Path:
    """按 3 专精 + 1 通用混血路由自动分派对应 SOTA 模型执行音频转 MIDI。"""
    role = stem_role.lower()

    if role == "dettato":
        from core.midi.dettato import transcribe_mix

        tracks = transcribe_mix(audio_path, models_dir, log_cb or (lambda _: None), palette=palette)
        return export_canonical_tracks_to_midi(tracks, out_midi_path, tempo_grid=tempo_grid)

    if role == "piano":
        return transcribe_piano_transkun(
            audio_path,
            out_midi_path,
            models_dir=models_dir,
            base_dir=base_dir,
            piano_pedal_mode=piano_pedal_mode,
            tempo_grid=tempo_grid,
            tempo_mode=tempo_mode,
            log_cb=log_cb,
        )

    if role == "drums":
        enhanced = get_model_status("dettato_drums", models_dir)
        if enhanced.is_ready:
            from core.midi.percussion import detect_percussion

            try:
                rate = sf.info(str(audio_path)).samplerate
            except sf.LibsndfileError:
                rate = None  # 其余格式由现有 FFmpeg 解码器处理
            narrow = rate is not None and rate < 40000
            if narrow and log_cb:
                log_cb("    [打击乐] 输入低于 40 kHz，高频鼓件的识别率可能下降。")
            kit = get_model_status("adtof_drums", models_dir)
            if not narrow or not kit.is_ready:
                wave = load_audio_resampled(audio_path, target_sr=44100, mono=True, base_dir=base_dir)
                tracks = detect_percussion(
                    wave, enhanced.ckpt_path, log_cb,
                    kit_detector=(lambda samples: _detect_adtof(samples, kit.ckpt_path)) if kit.is_ready else None,
                )
                grid = tempo_grid
                if grid is None and len(wave) >= 44100:
                    grid = estimate_master_tempo(
                        soxr.resample(wave, 44100, 16000), models_dir=models_dir,
                        sr=16000, tempo_mode=tempo_mode, log_cb=log_cb,
                    )
                return export_canonical_tracks_to_midi(tracks, out_midi_path, tempo_grid=grid)
        return transcribe_drums_adtof(
            audio_path,
            out_midi_path,
            models_dir=models_dir,
            base_dir=base_dir,
            tempo_grid=tempo_grid,
            tempo_mode=tempo_mode,
            log_cb=log_cb,
        )

    if role in VOCAL_ROLES:
        has_game = get_best_available_game_model(models_dir) is not None
        has_musc = get_best_available_muscriptor_model(models_dir, preferred_variant=muscriptor_variant) is not None

        # 和声轨天生偏多声部，直接交给支持复音人声的 MuScriptor；
        # 主唱/总人声优先使用专精单声部 GAME，并在转写后做音频活跃覆盖率自检：
        # 若音频存在长段宏大合唱/多声部人声而单声部 GAME 漏音严重（覆盖率 < 42%），自动无缝切换至 MuScriptor (Choir) 补全！
        if role == "backing_vocals" and has_musc:
            if log_cb:
                log_cb("    [人声路由] 和声轨启用多声部 MuScriptor (voice) 保留完整复音和声...")
            return transcribe_muscriptor(
                audio_path,
                out_midi_path,
                models_dir=models_dir,
                base_dir=base_dir,
                preferred_variant=muscriptor_variant,
                precision=precision,
                target_profile="vocals",
                tempo_grid=tempo_grid,
                tempo_mode=tempo_mode,
                log_cb=log_cb,
            )

        if has_game:
            track_title = STEM_MIDI_META[role][0] + " (GAME)"
            detector = get_model_status("dettato_notes", models_dir)
            choir_weights = detector.ckpt_path if role == "vocals" and detector.is_ready else None
            game_out = transcribe_vocals_game(
                audio_path,
                out_midi_path,
                models_dir=models_dir,
                base_dir=base_dir,
                language=game_language,
                track_name=track_title,
                choir_weights=choir_weights,
                mix_reference=reference_mix_path if isinstance(reference_mix_path, MixReference) else None,
                tempo_grid=tempo_grid,
                tempo_mode=tempo_mode,
                log_cb=log_cb,
            )
            # 自检单声部 GAME 对多声部交响合唱的漏音情况：对比音频真实歌声活跃时长 vs MIDI 音符覆盖时长
            if has_musc and role == "vocals" and choir_weights is None:
                try:
                    w_chk = load_audio_resampled(audio_path, target_sr=16000, mono=True, base_dir=base_dir)
                    win = int(0.5 * 16000)
                    n_fr = len(w_chk) // win
                    if n_fr >= 20:
                        frames = w_chk[: n_fr * win].reshape(n_fr, win)
                        fr_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12) + 1e-9)
                        p95_db = float(np.percentile(fr_db, 95))
                        if p95_db > -40.0:
                            active_sec = float(np.sum(fr_db > max(-44.0, p95_db - 20.0))) * 0.5
                            if active_sec >= 14.0:
                                from core.midi.exporter import read_midi_to_canonical_tracks

                                g_trs = read_midi_to_canonical_tracks(game_out)
                                covered_slots = set()
                                for gtr in g_trs:
                                    for gn in gtr.notes:
                                        for sl in range(int(gn.start / 0.5), int(np.ceil(gn.end / 0.5))):
                                            covered_slots.add(sl)
                                cov_ratio = (len(covered_slots) * 0.5) / max(1.0, active_sec)
                                if cov_ratio < 0.42:
                                    if log_cb:
                                        log_cb(
                                            f"    [人声路由] 检测到多声部合唱/厚和声特征（单声部 GAME 覆盖率仅 {cov_ratio*100:.0f}%），"
                                            "自动切换多声部 MuScriptor (Choir) 完整还原合唱..."
                                        )
                                    return transcribe_muscriptor(
                                        audio_path,
                                        out_midi_path,
                                        models_dir=models_dir,
                                        base_dir=base_dir,
                                        preferred_variant=muscriptor_variant,
                                        precision=precision,
                                        target_profile="vocals",
                                        tempo_grid=tempo_grid,
                                        tempo_mode=tempo_mode,
                                        log_cb=log_cb,
                                    )
                except Exception:
                    pass
            return game_out
        if has_musc:
            if log_cb:
                log_cb("    [提示] 未检测到 GAME 人声模型，临时回退至 MuScriptor (voice) 转写人声。")
            return transcribe_muscriptor(
                audio_path,
                out_midi_path,
                models_dir=models_dir,
                base_dir=base_dir,
                preferred_variant=muscriptor_variant,
                precision=precision,
                target_profile="vocals",
                tempo_grid=tempo_grid,
                tempo_mode=tempo_mode,
                log_cb=log_cb,
            )
        raise FileNotFoundError("未找到人声转 MIDI 模型，请前往模型下载馆获取 OpenVPI GAME v1.0.3 ONNX。")

    # 吉他 / 贝斯 / 其他 / 全曲混音 -> MuScriptor（解耦无偏解码 + 混音相对软 AGC + 统一主拍速）
    return transcribe_muscriptor(
        audio_path,
        out_midi_path,
        models_dir=models_dir,
        base_dir=base_dir,
        preferred_variant=muscriptor_variant,
        precision=precision,
        target_profile=role,
        palette=palette,
        tempo_grid=tempo_grid,
        tempo_mode=tempo_mode,
        reference_mix_path=reference_mix_path,
        log_cb=log_cb,
    )
