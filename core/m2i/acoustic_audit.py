"""文本大模型「代理听觉（Proxy Ears）」确定性声学质检引擎。

核心原理（结合 MIR 领域 `mir_eval`、`librosa` CQT Chroma / Onset 对齐与 Sethares 心理声学粗糙度）：
在文本大模型缺乏真实听力的约束下，利用项目天然同时拥有的「原曲/分轨音频」与「MIDI 工程」，
逐小节计算 5 维客观声学-符号保真度指标，将“听感准不准”转化为无歧义的结构化诊断证据：
1. 和声色度对齐（CQT Chroma Cosine Similarity + 漏音/多检音级清单）；
2. 瞬态起音对齐（±50ms 容差 Onset Precision / Recall / F1 + 中位时间偏移 ms）；
3. 动态能量包络相关度（RMS vs 踏板感知 MIDI 能量曲线 + 漏空小节 / 静音鬼音小节检测）；
4. 频段能量分布对照（Low / Low-Mid / Mid / High 四频带对比）；
5. 心理声学粗糙度（Plomp-Levelt / Sethares 简化模型，即使无参考音频也能对 AI 变奏草稿做听觉刺耳度体检）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.m2i.theory import (
    apply_pedal_to_note,
    bar_beat_to_time,
    compute_pedal_intervals,
    estimate_key,
    pc_to_name,
    meter_sections, time_to_bar_beat,
)
from core.midi.schema import CanonicalTrack, MasterTempoGrid


@dataclass(frozen=True)
class BarAuditRow:
    """单个小节的声学-MIDI 对照体检结果。"""

    bar: int
    grade: str  # "A" | "B" | "C" | "D"
    chroma_sim: Optional[float]
    onset_f1: Optional[float]
    audio_rms_norm: float
    midi_energy_norm: float
    roughness: float
    audio_only_pcs: Tuple[str, ...]
    midi_only_pcs: Tuple[str, ...]
    flags: Tuple[str, ...]


def _load_audio_segment(
    audio_path: Path,
    *,
    sr: int = 22050,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """加载音频片段为单声道 float32 波形（优先 soundfile，兼容 librosa 全格式解码）。"""
    import librosa

    offset = max(0.0, float(start_sec))
    y, out_sr = librosa.load(
        str(audio_path),
        sr=sr,
        mono=True,
        offset=offset,
        duration=duration_sec,
    )
    return np.asarray(y, dtype=np.float32), int(out_sr)


def _build_symbolic_frames(
    tracks: Sequence[CanonicalTrack],
    frame_times: np.ndarray,
    *,
    time_offset: float = 0.0,
    include_drums_in_energy: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """将 MIDI 多轨工程按精确帧时刻栅格化为：
    - `midi_chroma`: (12, T) 踏板感知音级能量矩阵（仅非鼓轨）
    - `midi_energy`: (T,) 归一化活跃能量包络
    - `midi_band_energy`: (4,) [Low<180Hz, LowMid 180-500Hz, Mid 500-2kHz, High>=2kHz]
    - `midi_onsets`: 去重聚类（30ms 窗口）后的起音时间列表（相对 time_offset）
    """
    n_frames = len(frame_times)
    chroma = np.zeros((12, n_frames), dtype=np.float64)
    energy = np.zeros(n_frames, dtype=np.float64)
    bands = np.zeros(4, dtype=np.float64)
    raw_onsets: List[float] = []

    if n_frames == 0:
        return chroma, energy, bands, []

    t_min = float(frame_times[0])
    t_max = float(frame_times[-1]) + 0.05

    for tr in tracks:
        pedal_ivs = compute_pedal_intervals(tr.control_changes)
        for n in tr.notes:
            # 过滤极短低力度毛刺
            dur = max(0.0, float(n.end) - float(n.start))
            if not tr.is_drum and dur < 0.025 and int(n.velocity) < 28:
                continue
            eff_end, _ = apply_pedal_to_note(n, pedal_ivs)
            s_rel = float(n.start) - time_offset
            e_rel = eff_end - time_offset
            if e_rel < t_min or s_rel > t_max:
                continue

            vel_w = (max(1, min(127, int(n.velocity))) / 127.0) ** 1.2
            if t_min <= s_rel <= t_max:
                raw_onsets.append(s_rel)

            i0 = int(np.searchsorted(frame_times, max(t_min, s_rel), side="left"))
            i1 = int(np.searchsorted(frame_times, min(t_max, e_rel), side="right"))
            i0 = max(0, min(n_frames - 1, i0))
            i1 = max(i0 + 1, min(n_frames, i1))

            if not tr.is_drum:
                pc = int(n.pitch) % 12
                # 采用符合真实乐器（钢琴/吉他等）物理衰减特征的包络，避免平顶矩形与真实 RMS 失配
                rel_dt = np.maximum(0.0, frame_times[i0:i1] - s_rel)
                decay = np.exp(-rel_dt * 1.15)
                chroma[pc, i0:i1] += vel_w * (0.35 + 0.65 * decay)
                energy[i0:i1] += vel_w * decay
                freq = 440.0 * (2.0 ** ((int(n.pitch) - 69) / 12.0))
                dur_w = max(0.02, min(t_max, e_rel) - max(t_min, s_rel)) * vel_w
                if freq < 180.0:
                    bands[0] += dur_w
                elif freq < 500.0:
                    bands[1] += dur_w
                elif freq < 2000.0:
                    bands[2] += dur_w
                else:
                    bands[3] += dur_w
            elif include_drums_in_energy:
                # 鼓组以短瞬态脉冲计入能量包络
                hit_end = min(n_frames, i0 + 3)
                energy[i0:hit_end] += vel_w * 0.85

    # 将 30ms 内同时按下的和弦音聚合并为 1 个起音事件，与音频瞬态检测对齐
    raw_onsets.sort()
    clustered_onsets: List[float] = []
    for t in raw_onsets:
        if not clustered_onsets or (t - clustered_onsets[-1]) >= 0.032:
            clustered_onsets.append(t)

    return chroma, energy, bands, clustered_onsets


def _match_onsets(
    ref_onsets: Sequence[float],
    est_onsets: Sequence[float],
    *,
    tolerance_sec: float = 0.055,
) -> Tuple[float, float, float, Optional[float], int]:
    """贪心一对一匹配起音事件（参考 mir_eval.onset 容差 ±55ms），返回 (Precision, Recall, F1, median_offset_ms, matched)。"""
    if not ref_onsets and not est_onsets:
        return 1.0, 1.0, 1.0, 0.0, 0
    if not ref_onsets or not est_onsets:
        return 0.0, 0.0, 0.0, None, 0

    used_ref = set()
    offsets_ms: List[float] = []
    j = 0
    n_ref = len(ref_onsets)
    for est_t in est_onsets:
        while j < n_ref and ref_onsets[j] < est_t - tolerance_sec:
            j += 1
        best_idx = -1
        best_abs = tolerance_sec + 1.0
        k = j
        while k < n_ref and ref_onsets[k] <= est_t + tolerance_sec:
            if k not in used_ref:
                diff = abs(est_t - ref_onsets[k])
                if diff < best_abs:
                    best_abs = diff
                    best_idx = k
            k += 1
        if best_idx >= 0:
            used_ref.add(best_idx)
            offsets_ms.append((est_t - ref_onsets[best_idx]) * 1000.0)

    matched = len(offsets_ms)
    prec = matched / len(est_onsets)
    rec = matched / len(ref_onsets)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-9 else 0.0
    med_ms = float(np.median(offsets_ms)) if offsets_ms else None
    return round(prec, 3), round(rec, 3), round(f1, 3), (round(med_ms, 1) if med_ms is not None else None), matched


def _plomp_levelt_pair_roughness(f1: float, f2: float, a1: float, a2: float) -> float:
    """Sethares/Plomp-Levelt 两纯音临界频带粗糙度近似。"""
    f_min = min(f1, f2)
    f_max = max(f1, f2)
    if f_min <= 20.0:
        return 0.0
    s = 0.24 / (0.021 * f_min + 19.0)
    x = s * (f_max - f_min)
    return min(a1, a2) * (math.exp(-3.5 * x) - math.exp(-5.75 * x))


def compute_bar_roughness(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    bar_start: int,
    bar_end: int,
) -> Dict[int, float]:
    """计算指定小节范围内每小节的心理声学粗糙度（0=清澈，>0.35=明显摩擦/低频发糊）。"""
    # 收集非鼓轨音符及其有效踏板时长
    notes_flat: List[Tuple[float, float, int, float]] = []
    for tr in tracks:
        if tr.is_drum:
            continue
        pedal_ivs = compute_pedal_intervals(tr.control_changes)
        for n in tr.notes:
            dur = max(0.0, float(n.end) - float(n.start))
            if dur < 0.03 and int(n.velocity) < 28:
                continue
            eff_end, _ = apply_pedal_to_note(n, pedal_ivs)
            notes_flat.append((float(n.start), eff_end, int(n.pitch), max(0.1, int(n.velocity) / 127.0)))

    bpb = max(1, int(grid.beats_per_bar or 4))
    out: Dict[int, float] = {}
    for b in range(bar_start, bar_end + 1):
        # 在每小节内按半拍采样瞬时纵向音群计算粗糙度均值
        samples: List[float] = []
        bpb = next(s[2] for s in reversed(list(meter_sections(grid))) if s[0] <= b)
        for sub in range(bpb * 2):
            t_q = bar_beat_to_time(b, 1.0 + sub * 0.5 + 0.1, grid)
            active = [(p, v) for s, e, p, v in notes_flat if s <= t_q < e]
            if len(active) < 2:
                samples.append(0.0)
                continue
            # 取前 8 个最强音，展开基频+2次谐波估算 Plomp-Levelt 粗糙度
            active.sort(key=lambda item: item[1], reverse=True)
            active = active[:8]
            partials: List[Tuple[float, float]] = []
            for p, v in active:
                f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
                partials.append((f0, v))
                partials.append((f0 * 2.0, v * 0.55))
                partials.append((f0 * 3.0, v * 0.28))
            r_sum = 0.0
            for i in range(len(partials)):
                f1, a1 = partials[i]
                for j in range(i + 1, len(partials)):
                    f2, a2 = partials[j]
                    if abs(f2 - f1) < 1.5:
                        continue
                    r_sum += _plomp_levelt_pair_roughness(f1, f2, a1, a2)
            # 归一化到直观 0..1 区间
            samples.append(min(1.0, r_sum / max(1.0, len(active) * 1.4)))
        out[b] = round(float(np.mean(samples)) if samples else 0.0, 3)
    return out


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return None
    return float(np.dot(a, b) / (na * nb))


def _compute_audio_band_distribution(y: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    """计算音频在 [Low<180Hz, LowMid 180-500Hz, Mid 500-2kHz, High>=2kHz] 的归一化能量占比。"""
    import librosa

    if len(y) == 0:
        return np.zeros(4, dtype=np.float64)
    mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    bands = np.array(
        [
            float(np.sum(mag[(freqs >= 30.0) & (freqs < 180.0)])),
            float(np.sum(mag[(freqs >= 180.0) & (freqs < 500.0)])),
            float(np.sum(mag[(freqs >= 500.0) & (freqs < 2000.0)])),
            float(np.sum(mag[(freqs >= 2000.0) & (freqs < 8000.0)])),
        ],
        dtype=np.float64,
    )
    tot = float(np.sum(bands))
    return (bands / tot) if tot > 1e-12 else bands


def audit_midi_against_audio(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    *,
    audio_path: Optional[Path] = None,
    bar_start: Optional[int] = None,
    bar_end: Optional[int] = None,
    compare_scope: str = "auto",  # "auto" | "full_mix" | "matched_stem"
) -> Dict[str, Any]:
    """执行完整的「代理听觉」质量审计（有原声时跑全 5 维对照，无原声时跑心理声学粗糙度与频段体检）。"""
    key = estimate_key(tracks)
    max(1, int(grid.beats_per_bar or 4))

    max_note_end = max(
        (float(n.end) for tr in tracks for n in tr.notes),
        default=0.0,
    )
    total_bars_midi = time_to_bar_beat(max(0,max_note_end-.001),grid)[0] if max_note_end > 0 else 1
    b_start = max(1, int(bar_start or 1))
    b_end = min(max(total_bars_midi, b_start), int(bar_end or total_bars_midi))
    roughness_by_bar = compute_bar_roughness(tracks, grid, b_start, b_end)

    # 无参考音频时的纯符号心理声学体检模式（适用于原创变奏草稿）
    if audio_path is None or not Path(audio_path).is_file():
        avg_r = round(float(np.mean(list(roughness_by_bar.values()))) if roughness_by_bar else 0.0, 3)
        rough_bars = [
            {"bar": b, "roughness": val}
            for b, val in sorted(roughness_by_bar.items(), key=lambda x: x[1], reverse=True)
            if val >= 0.35
        ][:5]
        return {
            "mode": "symbolic_psychoacoustic_only",
            "audio_path": "",
            "key": key.name,
            "bar_range": f"B{b_start}-B{b_end}",
            "overall": {
                "avg_roughness": avg_r,
                "high_roughness_bar_count": len(rough_bars),
            },
            "worst_bars": rough_bars,
            "notes": "未关联参考音频，仅完成心理声学粗糙度检查。若需对照原曲验证扒谱准确度，请传入 `--audio <原声路径>`。",
        }

    import librosa

    seg_start = bar_beat_to_time(b_start, 1.0, grid)
    seg_end = bar_beat_to_time(b_end + 1, 1.0, grid)
    seg_dur = max(0.5, seg_end - seg_start)
    sr = 22050
    hop_length = 512

    y, sr = _load_audio_segment(Path(audio_path), sr=sr, start_sec=seg_start, duration_sec=seg_dur)
    if len(y) < hop_length * 2:
        raise ValueError(f"参考音频在区间 B{b_start}-B{b_end} 内无有效采样数据。")

    # 1. 音频特征：CQT Chroma + RMS + Onset + 4 频段分布
    audio_chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    n_frames = audio_chroma.shape[1]
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length)
    audio_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0][:n_frames]
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    audio_onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        backtrack=False,
        delta=0.14,
        wait=3,
    )
    audio_onsets = [float(t) for t in librosa.frames_to_time(audio_onset_frames, sr=sr, hop_length=hop_length)]
    # 边界补检：若第 0 帧即存在强起音（无前置静音导致 onset_detect 跳过 t=0），补入 0.0s 起音点
    if len(audio_rms) >= 2 and float(audio_rms[0]) > 0.35 * float(np.max(audio_rms)) and (not audio_onsets or audio_onsets[0] > 0.08):
        audio_onsets.insert(0, 0.0)
    audio_bands = _compute_audio_band_distribution(y, sr, hop_length)

    # 2. MIDI 同步栅格化特征
    midi_chroma, midi_energy, midi_bands_raw, midi_onsets = _build_symbolic_frames(
        tracks, frame_times, time_offset=seg_start
    )
    mb_sum = float(np.sum(midi_bands_raw))
    midi_bands = (midi_bands_raw / mb_sum) if mb_sum > 1e-9 else midi_bands_raw

    # 自动判断对照场景：单轨 MIDI 对比整曲混音时，Recall 天然偏低，提示 Agent 重点看 Precision 与色度覆盖
    non_drum_tracks = [t for t in tracks if not t.is_drum and t.notes]
    scope = compare_scope
    if scope == "auto":
        audio_name_l = Path(audio_path).stem.lower()
        is_stem_audio = any(k in audio_name_l for k in ("(piano)", "(vocals)", "(bass)", "(guitar)", "(drums)", "stem"))
        if len(non_drum_tracks) <= 1 and not is_stem_audio:
            scope = "single_track_vs_full_mix"
        elif is_stem_audio:
            scope = "matched_stem"
        else:
            scope = "full_score_vs_full_mix"

    # 3. 整体指标：Chroma 帧均值、Onset P/R/F1、RMS 能量相关度
    rms_max = float(np.max(audio_rms)) if len(audio_rms) else 1.0
    midi_e_max = float(np.max(midi_energy)) if len(midi_energy) else 1.0
    a_rms_norm = audio_rms / max(rms_max, 1e-8)
    m_e_norm = midi_energy / max(midi_e_max, 1e-8)

    if len(a_rms_norm) >= 4 and float(np.std(a_rms_norm)) > 1e-6 and float(np.std(m_e_norm)) > 1e-6:
        energy_corr = round(float(np.corrcoef(a_rms_norm, m_e_norm)[0, 1]), 3)
    else:
        energy_corr = 0.0

    prec, rec, f1, med_offset_ms, matched_cnt = _match_onsets(audio_onsets, midi_onsets)

    # 4. 逐小节精细体检
    bar_rows: List[BarAuditRow] = []
    valid_chroma_sims: List[float] = []
    dropout_bars: List[int] = []
    bleed_bars: List[int] = []

    for b in range(b_start, b_end + 1):
        b_t0 = bar_beat_to_time(b, 1.0, grid) - seg_start
        b_t1 = bar_beat_to_time(b + 1, 1.0, grid) - seg_start
        mask = (frame_times >= b_t0) & (frame_times < b_t1)
        if not np.any(mask):
            continue

        a_rms_bar = float(np.mean(a_rms_norm[mask]))
        m_e_bar = float(np.mean(m_e_norm[mask]))

        a_c_bar = np.mean(audio_chroma[:, mask], axis=1)
        m_c_bar = np.mean(midi_chroma[:, mask], axis=1)
        csim = _cosine_sim(a_c_bar, m_c_bar)
        if csim is not None:
            valid_chroma_sims.append(csim)

        # 找出该小节「原声很强但 MIDI 缺失」与「MIDI 很强但原声极弱」的音级
        a_norm_c = a_c_bar / max(float(np.max(a_c_bar)), 1e-8)
        m_norm_c = m_c_bar / max(float(np.max(m_c_bar)), 1e-8)
        audio_only: List[str] = []
        midi_only: List[str] = []
        if a_rms_bar > 0.14 and m_e_bar > 0.05:
            for pc in range(12):
                if a_norm_c[pc] >= 0.65 and m_norm_c[pc] < 0.12:
                    audio_only.append(pc_to_name(pc, prefer_flats=key.prefer_flats))
                elif m_norm_c[pc] >= 0.65 and a_norm_c[pc] < 0.18:
                    midi_only.append(pc_to_name(pc, prefer_flats=key.prefer_flats))

        a_on_b = [t for t in audio_onsets if b_t0 <= t < b_t1]
        m_on_b = [t for t in midi_onsets if b_t0 <= t < b_t1]
        _, _, b_f1, _, _ = _match_onsets(a_on_b, m_on_b)

        flags: List[str] = []
        if a_rms_bar >= 0.25 and m_e_bar < 0.02:
            flags.append("midi_dropout")
            dropout_bars.append(b)
        elif a_rms_bar < 0.06 and m_e_bar >= 0.12:
            flags.append("silent_audio_bleed")
            bleed_bars.append(b)
        if csim is not None and csim < 0.52 and a_rms_bar >= 0.15:
            flags.append("chroma_mismatch")
        if roughness_by_bar.get(b, 0.0) >= 0.40:
            flags.append("high_roughness")

        # 单小节健康评级 A/B/C/D
        if "midi_dropout" in flags or "silent_audio_bleed" in flags or (csim is not None and csim < 0.40):
            grade = "D"
        elif "chroma_mismatch" in flags or (csim is not None and csim < 0.60):
            grade = "C"
        elif (csim is None or csim >= 0.78) and b_f1 >= 0.60:
            grade = "A"
        else:
            grade = "B"

        bar_rows.append(
            BarAuditRow(
                bar=b,
                grade=grade,
                chroma_sim=round(csim, 3) if csim is not None else None,
                onset_f1=b_f1,
                audio_rms_norm=round(a_rms_bar, 3),
                midi_energy_norm=round(m_e_bar, 3),
                roughness=roughness_by_bar.get(b, 0.0),
                audio_only_pcs=tuple(audio_only[:4]),
                midi_only_pcs=tuple(midi_only[:4]),
                flags=tuple(flags),
            )
        )

    avg_chroma = round(float(np.mean(valid_chroma_sims)), 3) if valid_chroma_sims else 0.0
    avg_rough = round(float(np.mean([r.roughness for r in bar_rows])), 3) if bar_rows else 0.0

    # 综合保真评分 (0..100)
    if scope == "single_track_vs_full_mix":
        # 单轨对比整曲混音时，以 Chroma + Precision 为主，不对 Recall 过度惩罚
        composite = 100.0 * (0.55 * avg_chroma + 0.30 * prec + 0.15 * max(0.0, energy_corr))
    else:
        composite = 100.0 * (0.45 * avg_chroma + 0.35 * f1 + 0.20 * max(0.0, energy_corr))
    composite = round(max(0.0, min(100.0, composite)), 1)

    # 筛出最需要人耳/Agent 复核的 Top 6 异常小节
    severity_rank = {"D": 0, "C": 1, "B": 2, "A": 3}
    worst = sorted(
        [r for r in bar_rows if r.grade in ("C", "D") or r.flags],
        key=lambda r: (severity_rank[r.grade], r.chroma_sim if r.chroma_sim is not None else 1.0),
    )[:6]

    return {
        "mode": "audio_vs_midi_audit",
        "compare_scope": scope,
        "audio_path": str(Path(audio_path).resolve()),
        "audio_name": Path(audio_path).name,
        "key": key.name,
        "bar_range": f"B{b_start}-B{b_end}",
        "overall": {
            "fidelity_score": composite,
            "chroma_similarity": avg_chroma,
            "onset_precision": prec,
            "onset_recall": rec,
            "onset_f1": f1,
            "onset_matched_count": matched_cnt,
            "median_timing_offset_ms": med_offset_ms,
            "energy_correlation": energy_corr,
            "avg_roughness": avg_rough,
            "dropout_bars": dropout_bars[:10],
            "bleed_bars": bleed_bars[:10],
        },
        "spectral_bands": {
            "labels": ["Low(<180Hz)", "LowMid(180-500)", "Mid(500-2k)", "High(2k+)"],
            "audio": [round(float(x), 3) for x in audio_bands],
            "midi": [round(float(x), 3) for x in midi_bands],
        },
        "worst_bars": [
            {
                "bar": r.bar,
                "grade": r.grade,
                "chroma_sim": r.chroma_sim,
                "onset_f1": r.onset_f1,
                "audio_rms": r.audio_rms_norm,
                "midi_energy": r.midi_energy_norm,
                "roughness": r.roughness,
                "audio_only_pcs": list(r.audio_only_pcs),
                "midi_only_pcs": list(r.midi_only_pcs),
                "flags": list(r.flags),
            }
            for r in worst
        ],
        "bars": [
            {
                "bar": r.bar,
                "grade": r.grade,
                "chroma_sim": r.chroma_sim,
                "onset_f1": r.onset_f1,
                "flags": list(r.flags),
            }
            for r in bar_rows
        ],
    }
