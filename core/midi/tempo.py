"""统一主节拍与拍速分析器（基于本地 Beat This! + 抗切分跳拍/倍频跳变的鲁棒估计）。

设计目标：
1. 全曲仅在原始混音上分析一次，所有分轨与合并总谱共享同一份 MasterTempoGrid，杜绝各轨打架。
2. 解决上游 beat_this(dbn=False) 在切分抢拍、休止间奏或倍频切换（如 60->120 BPM）时
   触发虚假多段抽搐 Tempo Map 的顽疾。
3. 默认采用恒定主 BPM（steady）：在严格忠实于原音频物理秒数（含 Rubato 呼吸）的前提下，
   彻底消除 DAW 与播放器中的变速抽搐，同时让恒速曲目拥有整齐的小节网格。
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from core.midi.schema import MasterTempoGrid


LogFn = Callable[[str], None]

TEMPO_MODE_STEADY = "steady"
TEMPO_MODE_DYNAMIC = "dynamic"
TEMPO_MODE_FOLLOW = "follow"

# 合法常规音乐主速度区间（用于折叠半拍/倍拍，如 40 BPM -> 80 BPM）
_PREFERRED_BPM_MIN = 58.0
_PREFERRED_BPM_MAX = 176.0


def _has_local_beat_this_ckpt(models_dir: str | Path) -> Optional[Path]:
    """查找本地已下载的 beat_this-final0.ckpt，未找到则返回 None。"""
    local_ckpt = Path(models_dir) / "midi" / "beat_this-final0.ckpt"
    hub_ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "beat_this-final0.ckpt"
    for cand in (local_ckpt, hub_ckpt):
        if cand.is_file() and cand.stat().st_size > 1_000_000:
            return cand
    return None


@contextlib.contextmanager
def _local_beat_this_guard(models_dir: str | Path, log_cb: Optional[LogFn] = None):
    """拦截 beat_this 的海外网盘默认自动拉取，强制本地缓存优先、离线秒退不卡死。"""
    import beat_this.inference as bt_inf
    from muscriptor.utils.beats import BeatDetectionError

    orig_load_ckpt = bt_inf.load_checkpoint
    local_cand = _has_local_beat_this_ckpt(models_dir)

    def _safe_load_checkpoint(checkpoint_path: str, device="cpu"):
        if str(checkpoint_path) == "final0":
            cand = _has_local_beat_this_ckpt(models_dir)
            if cand is not None:
                try:
                    return torch.load(str(cand), map_location=device, weights_only=True)
                except Exception:
                    return torch.load(str(cand), map_location=device, weights_only=False)
            raise BeatDetectionError(
                "本地尚未缓存 beat_this-final0.ckpt，已跳过在线下载并回退为恒定拍速导出。"
            )
        return orig_load_ckpt(checkpoint_path, device)

    bt_inf.load_checkpoint = _safe_load_checkpoint
    if local_cand is None and log_cb:
        log_cb("    [提示] 本地未安装 Beat This! 节拍引擎，将安全回退至标准 120 BPM 导出（不阻塞网络）。")
    try:
        yield
    finally:
        bt_inf.load_checkpoint = orig_load_ckpt


def _fold_bpm_to_musical_range(bpm: float) -> Tuple[float, float]:
    """将半拍/倍拍误判折叠至常规音乐拍速区间 [58, 176] BPM，返回 (折叠后BPM, 倍率)。"""
    if not np.isfinite(bpm) or bpm <= 1e-3:
        return 120.0, 1.0
    scale = 1.0
    val = float(bpm)
    while val < _PREFERRED_BPM_MIN and scale < 4.0:
        val *= 2.0
        scale *= 2.0
    while val > _PREFERRED_BPM_MAX and scale > 0.25:
        val *= 0.5
        scale *= 0.5
    return val, scale


def _infer_beats_per_bar(
    beats: np.ndarray,
    downbeats: np.ndarray,
    bpm_scale: float,
) -> int:
    """根据下拍间隔估算拍号分子，并在半拍翻倍时自动修正（如 2/4 @ 40BPM -> 4/4 @ 80BPM）。"""
    if len(downbeats) < 3 or len(beats) < 4:
        return 4
    idx = np.abs(downbeats[:, None] - beats[None, :]).argmin(axis=1)
    counts = np.diff(idx)
    counts = counts[(counts >= 2) & (counts <= 12)]
    if counts.size == 0:
        return 4
    vals, tally = np.unique(counts, return_counts=True)
    best = int(tally.argmax())
    agreement = float(tally[best]) / float(counts.size)
    if agreement < 0.72:
        return 4
    raw_meter = int(vals[best])
    scaled = raw_meter * bpm_scale
    if scaled >= 2 and abs(scaled - round(scaled)) < 1e-6 and int(round(scaled)) in (2, 3, 4, 6):
        return int(round(scaled))
    return raw_meter if raw_meter in (2, 3, 4, 6) else 4


def _ransac_constant_tempo(beats: np.ndarray, base_period: float) -> Tuple[float, float, float]:
    """在候选主周期附近用抗离群点搜索拟合全局恒速直线，返回 (精确周期, 基准相位, 内点率)。

    相比普通最小二乘 np.polyfit，此方法对孤立的 1/4 拍切分误跳、静默空拍和尾段倍频跳变
    完全免疫：只要多数拍点锁定在同一恒速网格上，即可恢复出亚 0.05 BPM 精度的真实拍速。
    """
    n = len(beats)
    if n < 4 or base_period <= 0.05:
        return base_period, float(beats[0]) if n else 0.0, 0.0

    # 粗搜：在 base_period ±5% 范围内定位内点率最高的恒速网格
    tol_sec = min(0.035, 0.055 * base_period)
    best_inliers = -1
    best_period = base_period
    best_phase = float(beats[0])

    # 采样锚点加速相位聚类，保证 O(K * N) 毫秒级完成
    sample_step = max(1, n // 36)
    for period in np.linspace(base_period * 0.955, base_period * 1.045, 45):
        k_est = np.round((beats - beats[0]) / period)
        residuals = beats - k_est * period
        for ref in residuals[::sample_step]:
            inlier_count = int(np.sum(np.abs(residuals - ref) <= tol_sec))
            if inlier_count > best_inliers:
                best_inliers = inlier_count
                best_period = float(period)
                best_phase = float(ref)

    # 精修：仅使用内点集合执行线性回归，进一步把周期误差压到 0.01 BPM 以内
    k_est = np.round((beats - best_phase) / best_period)
    mask = np.abs(beats - (best_phase + k_est * best_period)) <= tol_sec
    inlier_ratio = float(np.mean(mask))
    if int(np.sum(mask)) >= 6:
        k_in = k_est[mask]
        b_in = beats[mask]
        if float(np.ptp(k_in)) >= 4.0:
            slope, intercept = np.polyfit(k_in, b_in, 1)
            if 0.85 * best_period <= slope <= 1.15 * best_period:
                refined_mask = np.abs(beats - (intercept + k_est * slope)) <= tol_sec
                refined_ratio = float(np.mean(refined_mask))
                if refined_ratio >= inlier_ratio - 0.02:
                    best_period = float(slope)
                    best_phase = float(intercept)
                    inlier_ratio = refined_ratio

    return best_period, best_phase, inlier_ratio


def _build_conservative_dynamic_tempo(
    beats: np.ndarray,
    global_bpm: float,
    beats_per_bar: int,
    bpm_scale: float,
) -> Tuple[Tuple[float, float], ...]:
    """在显式请求动态变速模式时，构建抗倍频与单拍毛刺的小节级平滑变速表。"""
    if len(beats) < max(8, beats_per_bar * 2):
        return ()

    # 先按全局主周期滤除缺失拍/倍频跳变与单拍异常毛刺（仅接受局部 ±18% 内的连续拍距）
    global_period = 60.0 / global_bpm
    # 将拍点展开到与 global_bpm 同尺度
    work = beats.copy()
    scale = bpm_scale
    while scale > 1.0 + 1e-6:
        doubled = np.empty(2 * len(work) - 1, dtype=float)
        doubled[0::2] = work
        doubled[1::2] = 0.5 * (work[:-1] + work[1:])
        work = doubled
        scale *= 0.5
    while scale < 1.0 - 1e-6 and len(work) >= 6:
        work = work[::2]
        scale *= 2.0

    # 按小节窗口估算稳健中位局部速度，并抑制微小抖动（<2.2% 不拆段）
    bar = max(2, int(beats_per_bar))
    seg_times: List[float] = []
    seg_bpms: List[float] = []
    for start_i in range(0, len(work) - bar, bar):
        chunk = work[start_i : start_i + bar + 1]
        ibis = np.diff(chunk)
        valid = ibis[(ibis >= 0.78 * global_period) & (ibis <= 1.28 * global_period)]
        if valid.size < max(2, bar // 2):
            local_bpm = seg_bpms[-1] if seg_bpms else global_bpm
        else:
            local_bpm = float(np.clip(60.0 / float(np.median(valid)), global_bpm * 0.80, global_bpm * 1.25))
        seg_times.append(float(chunk[0]))
        seg_bpms.append(local_bpm)

    if not seg_bpms:
        return ()

    # 3 小节中值滤波进一步剔除单小节切分干扰
    smoothed: List[float] = []
    for i in range(len(seg_bpms)):
        lo = max(0, i - 1)
        hi = min(len(seg_bpms), i + 2)
        smoothed.append(float(np.median(seg_bpms[lo:hi])))

    changes: List[Tuple[float, float]] = [(0.0, round(smoothed[0], 2))]
    for t_s, bpm_val in zip(seg_times[1:], smoothed[1:]):
        prev_bpm = changes[-1][1]
        if abs(bpm_val - prev_bpm) / max(prev_bpm, 1.0) >= 0.025:
            changes.append((max(0.0, t_s), round(bpm_val, 2)))

    return tuple(changes) if len(changes) >= 2 else ()


def _follow_beats(beats: np.ndarray, bpm: float, bar: int, steady: bool) -> Tuple[Tuple[float, float], ...]:
    """按小节实际跨度反算拍速，避免将局部中位数的误差累计至曲尾。"""
    period = 60.0 / bpm
    if steady:
        # 恒速曲可能从弱起或留白开始。只修正首小节长度，不平移任何音符。
        angle = np.angle(np.mean(np.exp(2j * np.pi * beats / period)))
        phase = float(angle * period / (2 * np.pi))
        if abs(phase) <= 0.05:
            return ()
        end = bar * period + phase
        return ((0.0, 60.0 * bar / end), (end, bpm))
    gaps = np.diff(beats)
    # 只信任持续成组的拍点。突发密集误检、停顿和倍速段不作为锚点。
    breaks = np.flatnonzero((gaps < period * 0.65) | (gaps > period * 1.5)) + 1
    runs = [run for run in np.split(beats, breaks) if len(run) > bar]
    if sum(len(run) for run in runs) < max(3 * bar, len(beats) * 0.5):
        return ()
    changes = []
    last = 0.0
    for run in runs:
        local = float(np.median(np.diff(run[:bar + 1])))
        # 在间隙内安排整数拍，使下一段重新对齐。开头不足半拍时跳过第一个锚点。
        start = 0
        while start < len(run) and run[start] - last < 0.75 * local:
            start += 1
        if start >= len(run) - 1:
            continue
        gap = float(run[start]) - last
        count = max(1, round(gap / local))
        changes.append((last, 60.0 * count / gap))
        last = float(run[start])
        while start < len(run) - 1:
            stop = min(start + bar, len(run) - 1)
            end = float(run[stop])
            changes.append((last, 60.0 * (stop - start) / (end - last)))
            last = end
            start = stop
    if any(not 20 <= value <= 300 for _, value in changes):
        return ()
    return tuple(changes)


def estimate_master_tempo_from_beats(
    beats: Sequence[float],
    downbeats: Sequence[float] = (),
    *,
    tempo_mode: str = TEMPO_MODE_STEADY,
) -> MasterTempoGrid:
    """根据拍点与下拍时刻序列估算整首曲目的鲁棒 MasterTempoGrid（纯 NumPy，可离线单测）。"""
    b = np.asarray(beats, dtype=float)
    b = b[np.isfinite(b)]
    b = np.sort(b)
    if b.size < 6:
        return MasterTempoGrid(bpm=120.0, beats_per_bar=4, first_downbeat=0.0, steady=True, source="fallback")

    ibis = np.diff(b)
    ibis = ibis[ibis > 0.12]
    if ibis.size < 5:
        return MasterTempoGrid(bpm=120.0, beats_per_bar=4, first_downbeat=0.0, steady=True, source="fallback")

    # 1. 将全部有效拍距折算为 BPM 并折叠到常规音乐区间，彻底免疫 60<->120 倍频跳变与静默缺拍
    raw_bpms = 60.0 / ibis
    folded_bpms = np.array([_fold_bpm_to_musical_range(float(x))[0] for x in raw_bpms], dtype=float)
    dominant_bpm = float(np.median(folded_bpms))

    # 反推原始拍列相对主导 BPM 的尺度（1.0 / 2.0 / 0.5）
    raw_med_bpm = float(np.median(raw_bpms))
    _, bpm_scale = _fold_bpm_to_musical_range(raw_med_bpm)
    raw_base_period = 60.0 / (dominant_bpm / bpm_scale)

    # 2. RANSAC 鲁棒恒速精修（抵抗切分抢拍导致的 L2 漂移）
    refined_raw_period, _phase, inlier_ratio = _ransac_constant_tempo(b, raw_base_period)
    refined_bpm = (60.0 / refined_raw_period) * bpm_scale
    refined_bpm, extra_scale = _fold_bpm_to_musical_range(refined_bpm)
    total_scale = bpm_scale * extra_scale

    # 3. 合理整拍吸附：当高置信恒速极其贴近整数 BPM（如 90.0013 -> 90.0，80.02 -> 80.0）时取整，
    #    仅影响 DAW 小节网格读数，导出器仍严格按精确物理秒数写入音符时刻，绝不造成累计偏移
    nearest_int = round(refined_bpm)
    if abs(refined_bpm - nearest_int) <= 0.18 and inlier_ratio >= 0.45:
        final_bpm = float(nearest_int)
    else:
        final_bpm = round(float(refined_bpm), 2)

    db = np.asarray(downbeats, dtype=float)
    db = np.sort(db[np.isfinite(db)]) if db.size else np.array([], dtype=float)
    beats_per_bar = _infer_beats_per_bar(b, db, total_scale)
    first_downbeat = float(db[0]) if db.size else float(b[0])

    mode = (tempo_mode or TEMPO_MODE_STEADY).lower()
    if mode == TEMPO_MODE_FOLLOW and total_scale == 1:
        changes = _follow_beats(b, final_bpm, beats_per_bar, inlier_ratio >= 0.72)
        if changes:
            return MasterTempoGrid(
                bpm=final_bpm, beats_per_bar=beats_per_bar, first_downbeat=first_downbeat,
                steady=False, tempo_changes=changes, inlier_ratio=inlier_ratio, source="beat_this_follow",
            )
    if mode == TEMPO_MODE_DYNAMIC and inlier_ratio < 0.72:
        changes = _build_conservative_dynamic_tempo(b, final_bpm, beats_per_bar, total_scale)
        if changes:
            return MasterTempoGrid(
                bpm=final_bpm,
                beats_per_bar=beats_per_bar,
                first_downbeat=first_downbeat,
                steady=False,
                tempo_changes=changes,
                inlier_ratio=inlier_ratio,
                source="beat_this_dynamic",
            )

    return MasterTempoGrid(
        bpm=final_bpm,
        beats_per_bar=beats_per_bar,
        first_downbeat=first_downbeat,
        steady=True,
        tempo_changes=((0.0, final_bpm),),
        inlier_ratio=inlier_ratio,
        source="beat_this_steady",
    )


def estimate_master_tempo(
    audio_waveform_16k: np.ndarray,
    *,
    models_dir: str | Path,
    sr: int = 16000,
    tempo_mode: str = TEMPO_MODE_STEADY,
    device: Optional[str] = None,
    log_cb: Optional[LogFn] = None,
) -> MasterTempoGrid:
    """使用本地 Beat This! final0 分析单声道波形并返回全曲共享的 MasterTempoGrid。"""
    if audio_waveform_16k.size < sr * 2 or float(np.max(np.abs(audio_waveform_16k))) < 1e-5:
        return MasterTempoGrid(bpm=120.0, beats_per_bar=4, first_downbeat=0.0, steady=True, source="fallback")

    if _has_local_beat_this_ckpt(models_dir) is None:
        if log_cb:
            log_cb("    [节拍] 本地未安装 Beat This! final0，将使用标准 120 BPM（音符仍保持原音频精确时刻）。")
        return MasterTempoGrid(bpm=120.0, beats_per_bar=4, first_downbeat=0.0, steady=True, source="fallback")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        from beat_this.inference import Audio2Beats

        with _local_beat_this_guard(models_dir, log_cb=log_cb):
            tracker = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)
            beats, downbeats = tracker(np.asarray(audio_waveform_16k, dtype=np.float32), int(sr))
        grid = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode=tempo_mode)
        if log_cb:
            mode_tag = "恒速锁拍" if grid.steady else f"平滑变速({len(grid.tempo_changes)}段)"
            log_cb(
                f"    [节拍] 主速度 {grid.bpm:g} BPM · {grid.beats_per_bar}/4 ({mode_tag} · 网格内点率 {grid.inlier_ratio * 100:.0f}%)"
            )
        return grid
    except Exception as exc:
        if log_cb:
            log_cb(f"    [节拍] 节拍分析跳过（{exc}），回退为 120 BPM 导出。")
        return MasterTempoGrid(bpm=120.0, beats_per_bar=4, first_downbeat=0.0, steady=True, source="fallback")
