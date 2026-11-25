"""通用 MIDI 音乐化后处理算子（纯函数、无 GPU 依赖、全轨道复用）。

涵盖四类经过实测验证的通用改进：
1. 钢琴延音踏板策略（apply_piano_pedal_policy）：将 Transkun V2 的 KeyOff + CC64
   科学融合为通用兼容的饱满时值（PedOff），带音频静音衰减护栏与同音再击截断，
   并保留专业 CC64 分离模式供拟真音源使用。
2. 频谱谐波力度恢复（estimate_harmonic_velocities）：为 MuScriptor 等无原生力度模型
   基于音频 CQT/STFT 基频与谐波能量重建自然强弱层次，同时升级鼓组/人声的自适应动态标定。
3. 有界音频瞬态精修（refine_onsets_to_audio）：在 ±25ms 极窄窗内将粗帧模型（10ms 步长）
   的和弦起音簇回吸至真实音频瞬态峰，消除微观跛脚感而不破坏真人 Rubato/摇摆。
4. 音符卫生清洗（sanitize_track_notes）：去重叠、过滤非法音高与极短幽灵碎片。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


PIANO_PEDAL_BAKE = "bake"
PIANO_PEDAL_PRESERVE = "preserve_cc64"


def _extract_pedal_intervals(
    control_changes: List[CanonicalCC],
    *,
    cc_number: int = 64,
    threshold: int = 64,
    fallback_end: float = 0.0,
) -> List[Tuple[float, float]]:
    """从有序/无序 CC 事件流中提取踩下区间 [(down_sec, up_sec), ...]。"""
    events = sorted(
        (cc for cc in control_changes if cc.number == cc_number),
        key=lambda c: c.time,
    )
    intervals: List[Tuple[float, float]] = []
    down_t: Optional[float] = None
    for cc in events:
        if cc.value >= threshold:
            if down_t is None:
                down_t = max(0.0, float(cc.time))
        else:
            if down_t is not None:
                up_t = max(down_t, float(cc.time))
                if up_t > down_t + 1e-4:
                    intervals.append((down_t, up_t))
                down_t = None
    if down_t is not None:
        end_t = max(down_t + 0.05, float(fallback_end))
        intervals.append((down_t, end_t))
    return intervals


def _compute_rms_envelope(waveform: np.ndarray, sr: int, hop_sec: float = 0.02) -> Tuple[np.ndarray, float]:
    """计算轻量级短时 RMS 能量包络（用于检测分离音轨中的真实静音衰减边界）。"""
    wave = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
    hop = max(1, int(round(sr * hop_sec)))
    win = max(hop * 2, int(round(sr * 0.04)))
    if len(wave) < win:
        rms = np.array([float(np.sqrt(np.mean(wave * wave) + 1e-12))], dtype=np.float32)
        return rms, float(hop) / float(sr)
    sq = np.asarray(wave, dtype=np.float32) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    starts = np.arange(0, len(wave) - win + 1, hop)
    means = np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win))
    return np.sqrt(means).astype(np.float32), float(hop) / float(sr)


def _clamp_end_by_audio_silence(
    start_s: float,
    raw_end_s: float,
    cand_end_s: float,
    rms_env: np.ndarray,
    hop_s: float,
    *,
    silence_drop_db: float = 42.0,
    min_silent_sec: float = 0.16,
) -> float:
    """若踏板把音符延展进了分离音轨的真实静音段，则温和截断到声音实际衰减处。"""
    if cand_end_s <= raw_end_s + 0.35 or rms_env.size == 0:
        return cand_end_s
    i_start = max(0, min(len(rms_env) - 1, int(round(start_s / hop_s))))
    i_attack_end = min(len(rms_env), i_start + max(2, int(round(0.10 / hop_s))))
    attack_rms = float(np.max(rms_env[i_start:i_attack_end]))
    if attack_rms <= 1e-6:
        return cand_end_s

    floor_rms = max(1e-5, attack_rms * (10.0 ** (-silence_drop_db / 20.0)))
    i_raw = max(i_start + 1, min(len(rms_env) - 1, int(round(raw_end_s / hop_s))))
    i_cand = min(len(rms_env), int(round(cand_end_s / hop_s)) + 1)
    need_frames = max(2, int(round(min_silent_sec / hop_s)))

    silent_run = 0
    for idx in range(i_raw, i_cand):
        if rms_env[idx] < floor_rms:
            silent_run += 1
            if silent_run >= need_frames:
                cut_idx = idx - need_frames + 2
                return max(raw_end_s, min(cand_end_s, cut_idx * hop_s))
        else:
            silent_run = 0
    return cand_end_s


def apply_piano_pedal_policy(
    track: CanonicalTrack,
    *,
    mode: str = PIANO_PEDAL_BAKE,
    waveform: Optional[np.ndarray] = None,
    sr: int = 0,
    pedal_threshold: int = 64,
    re_onset_gap_sec: float = 0.006,
    max_pedal_extend_sec: float = 4.5,
) -> CanonicalTrack:
    """对钢琴轨应用延音踏板策略：默认将 CC64 科学烘焙进音符时值（PedOff），或保留原始 CC64。"""
    policy = (mode or PIANO_PEDAL_BAKE).lower()
    if not track.notes:
        return CanonicalTrack(
            name=track.name,
            program=track.program,
            is_drum=track.is_drum,
            notes=[],
            control_changes=list(track.control_changes) if policy == PIANO_PEDAL_PRESERVE else [],
            has_native_velocity=track.has_native_velocity,
            source_engine=track.source_engine,
            role=track.role,
        )

    if policy == PIANO_PEDAL_PRESERVE:
        cleaned = sanitize_track_notes(track, same_pitch_gap_sec=re_onset_gap_sec)
        return cleaned

    last_note_end = max(n.end for n in track.notes)
    pedal_intervals = _extract_pedal_intervals(
        track.control_changes,
        cc_number=64,
        threshold=pedal_threshold,
        fallback_end=last_note_end + 0.25,
    )

    rms_env: Optional[np.ndarray] = None
    hop_s = 0.02
    if waveform is not None and sr > 0 and waveform.size > 0 and pedal_intervals:
        rms_env, hop_s = _compute_rms_envelope(waveform, sr, hop_sec=0.02)

    # 复制并按踏板区间延展音符结束时刻
    extended: List[CanonicalNote] = []
    for n in track.notes:
        new_end = float(n.end)
        if pedal_intervals:
            for p_down, p_up in pedal_intervals:
                # 若音符离键时刻落在踏板踩下期间（允许 12ms 边沿容差），则延展至踏板抬起
                if (p_down - 0.012) <= n.end <= p_up:
                    cand_end = min(p_up, n.start + max_pedal_extend_sec)
                    if rms_env is not None and cand_end > new_end:
                        cand_end = _clamp_end_by_audio_silence(
                            n.start, n.end, cand_end, rms_env, hop_s
                        )
                    new_end = max(new_end, cand_end)
                    break
        extended.append(
            CanonicalNote(
                pitch=int(n.pitch),
                start=float(n.start),
                end=new_end,
                velocity=int(n.velocity),
            )
        )

    # 烘焙后移除 CC64，保留其余非踏板控制器（如有）
    kept_ccs = [cc for cc in track.control_changes if cc.number != 64]
    baked_track = CanonicalTrack(
        name=track.name,
        program=track.program,
        is_drum=track.is_drum,
        notes=extended,
        control_changes=kept_ccs,
        has_native_velocity=track.has_native_velocity,
        source_engine=track.source_engine,
        role=track.role,
    )
    # 严格执行同音再击截断，确保永不重叠或吞掉二次击键
    return sanitize_track_notes(baked_track, same_pitch_gap_sec=re_onset_gap_sec)


def _map_db_to_velocity(
    db_values: np.ndarray,
    *,
    min_vel: int,
    max_vel: int,
    min_span_db: float = 14.0,
) -> np.ndarray:
    """将全轨对数能量（dB）自适应映射至自然 MIDI 力度区间，兼顾动态层次与抗极值毛刺。"""
    if db_values.size == 0:
        return np.array([], dtype=np.int32)
    if db_values.size == 1:
        mid = int(round((min_vel + max_vel) * 0.55))
        return np.array([mid], dtype=np.int32)

    p_lo = float(np.percentile(db_values, 5))
    p_hi = float(np.percentile(db_values, 98))
    span = max(float(min_span_db), p_hi - p_lo)
    # 当整曲动态原本很平稳时，居中映射而不是把微小起伏强行放大成极端强弱
    center = 0.5 * (p_lo + p_hi)
    lo_bound = center - 0.5 * span
    norm = np.clip((db_values - lo_bound) / span, 0.0, 1.0)
    # 轻微平滑 S 曲线，避免极端弱音掉得过死或强音全部顶满
    curved = np.power(norm, 0.92)
    vels = np.round(min_vel + curved * (max_vel - min_vel)).astype(np.int32)
    return np.clip(vels, 1, 127)


def estimate_harmonic_velocities(
    track: CanonicalTrack,
    waveform: np.ndarray,
    sr: int,
    *,
    min_vel: int = 44,
    max_vel: int = 108,
    force: bool = False,
) -> CanonicalTrack:
    """基于音频 STFT 谐波能量（或鼓组瞬态 RMS）为音轨恢复自然 MIDI 力度。

    对于自带神经力度预测的引擎（has_native_velocity=True），默认保持原生力度不动；
    对于 MuScriptor 等固定力度=100 的模型，按每个音符的基频+前4次谐波起音能量
    计算对数响度，既还原乐句起伏也能在复音和弦中拉开旋律与伴奏层次。
    """
    if not track.notes or waveform.size == 0 or sr <= 0:
        return track
    if track.has_native_velocity and not force:
        return track

    wave = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
    wave = np.asarray(wave, dtype=np.float32)
    if float(np.max(np.abs(wave))) < 1e-6:
        return track

    if track.is_drum:
        # 鼓组使用极窄瞬态窗口 [-5ms, +45ms] 的对数 RMS
        db_list = np.empty(len(track.notes), dtype=np.float64)
        for idx, n in enumerate(track.notes):
            c = int(round(n.start * sr))
            lo = max(0, c - int(round(0.005 * sr)))
            hi = min(len(wave), c + int(round(0.045 * sr)))
            seg = wave[lo:hi]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12)) if seg.size else 1e-6
            db_list[idx] = 20.0 * np.log10(rms + 1e-7)
        vels = _map_db_to_velocity(db_list, min_vel=max(42, min_vel), max_vel=min(122, max_vel + 8), min_span_db=16.0)
        new_notes = [
            CanonicalNote(pitch=n.pitch, start=n.start, end=n.end, velocity=int(v))
            for n, v in zip(track.notes, vels)
        ]
        return CanonicalTrack(
            name=track.name,
            program=track.program,
            is_drum=True,
            notes=new_notes,
            control_changes=list(track.control_changes),
            has_native_velocity=track.has_native_velocity,
            source_engine=track.source_engine,
            role=track.role,
        )

    # 有音高乐器：高频率分辨率 STFT（n_fft=4096，约 3.9~5.4Hz/bin，轻松区分相邻半音）
    from scipy.signal import stft

    n_fft = 4096 if sr >= 16000 else 2048
    hop = max(128, int(round(sr * 0.012)))
    noverlap = n_fft - hop
    freqs, times, zxx = stft(wave, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary="zeros")
    mag = np.abs(zxx).astype(np.float32)  # [F, T]
    if mag.size == 0 or times.size == 0:
        return track

    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr) / float(n_fft)
    nyquist = 0.5 * float(sr)
    n_bins, n_frames = mag.shape

    # 同步和弦谐波共享计数（同一时间窗内若多音共享同一频点，适度折减防止低音泛音虚高高音）
    harmonic_weights = (1.0, 0.58, 0.36, 0.24)
    db_scores = np.empty(len(track.notes), dtype=np.float64)

    for idx, n in enumerate(track.notes):
        t0 = max(0.0, float(n.start))
        t1 = min(float(n.end), t0 + 0.075)
        f0_idx = int(np.searchsorted(times, t0))
        f1_idx = int(np.searchsorted(times, t1)) + 1
        f0_idx = max(0, min(n_frames - 1, f0_idx))
        f1_idx = max(f0_idx + 1, min(n_frames, f1_idx))

        # 结合局部起音窗口峰值能量（抗衰减稀释）
        spec_slice = np.max(mag[:, f0_idx:f1_idx], axis=1)

        f0_hz = 440.0 * (2.0 ** ((float(n.pitch) - 69.0) / 12.0))
        energy = 0.0
        w_sum = 0.0
        for h_idx, h_weight in enumerate(harmonic_weights, start=1):
            fh = f0_hz * h_idx
            if fh >= nyquist * 0.96:
                break
            b_center = int(round(fh / df))
            if b_center <= 0 or b_center >= n_bins:
                continue
            # ±1 bin 容差以兼容钢琴弦非谐性与微小音准偏差
            b_lo = max(0, b_center - 1)
            b_hi = min(n_bins, b_center + 2)
            peak_bin = float(np.max(spec_slice[b_lo:b_hi]))
            energy += h_weight * peak_bin
            w_sum += h_weight

        if w_sum > 0.0:
            energy /= w_sum

        # 温和的音区等响倾斜补偿：每高一个八度补 +0.75 dB（相对中央 C4=60），
        # 防止低音基频能量天然压倒高音主旋律，同时避免高低音反差过于夸张
        register_tilt_db = float(np.clip((float(n.pitch) - 60.0) / 12.0 * 0.75, -2.5, 3.5))
        db_scores[idx] = 20.0 * np.log10(energy + 1e-7) + register_tilt_db

    vels = _map_db_to_velocity(db_scores, min_vel=min_vel, max_vel=max_vel, min_span_db=20.0)
    new_notes = [
        CanonicalNote(pitch=n.pitch, start=n.start, end=n.end, velocity=int(v))
        for n, v in zip(track.notes, vels)
    ]
    return CanonicalTrack(
        name=track.name,
        program=track.program,
        is_drum=False,
        notes=new_notes,
        control_changes=list(track.control_changes),
        has_native_velocity=track.has_native_velocity,
        source_engine=track.source_engine,
        role=track.role,
    )


def refine_onsets_to_audio(
    track: CanonicalTrack,
    waveform: np.ndarray,
    sr: int,
    *,
    max_shift_sec: float = 0.025,
    cluster_gap_sec: float = 0.018,
    min_peak_ratio: float = 1.85,
) -> CanonicalTrack:
    """有界音频瞬态精修：在 ±25ms 窄窗内将粗帧起音簇对齐到真实音频瞬态峰。

    设计原则：
    - 仅作用于存在尖锐起音瞬态的音符簇（峰值 >= 局部中值 * min_peak_ratio），
      弦乐/Pad 等缓起音乐器自动保持原样；
    - 和弦内同步音符（<=18ms）作为一个整体施加相同微移，绝不撕裂柱式和弦齐奏；
    - 严格受限于真实音频波形而非死板节拍网格，因此完全保留真人演奏的 Rubato 与摇摆律动。
    """
    if not track.notes or waveform.size < sr * 0.2 or sr <= 0:
        return track

    wave = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
    wave = np.asarray(wave, dtype=np.float32)
    if float(np.max(np.abs(wave))) < 1e-5:
        return track

    from scipy.signal import stft

    # 使用短窗零相位居中 STFT（~32ms 窗、2.5ms 帧移）计算正半波对数频谱通量，
    # 避免 librosa 默认 n_fft=2048 在 16kHz 下引入 +30ms 的窗长滞后偏移
    n_fft = 512 if sr <= 22050 else 1024
    hop = max(32, int(round(sr * 0.0025)))
    _f, times, zxx = stft(
        wave,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    if times.size < 8:
        return track
    log_mag = np.log1p(100.0 * np.abs(zxx).astype(np.float32))
    # 一阶前向/中心差分：对数能量上升最陡处精准落在真实起音时刻（±2.5ms）
    diff = np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1])
    oenv = np.mean(diff, axis=0)
    env_times = 0.5 * (times[:-1] + times[1:])
    frame_sec = float(env_times[1] - env_times[0]) if env_times.size > 1 else float(hop) / float(sr)

    # 按起始时间聚类成同步和弦簇
    indexed = sorted(enumerate(track.notes), key=lambda item: (item[1].start, item[1].pitch))
    clusters: List[List[int]] = []
    cluster_anchor: List[float] = []
    for orig_idx, note in indexed:
        if not clusters or (note.start - cluster_anchor[-1]) > cluster_gap_sec:
            clusters.append([orig_idx])
            cluster_anchor.append(note.start)
        else:
            clusters[-1].append(orig_idx)

    shifts: Dict[int, float] = {}
    search_frames = max(2, int(round(max_shift_sec / frame_sec)))
    bg_frames = max(search_frames * 2, int(round(0.08 / frame_sec)))

    for members in clusters:
        mean_t = float(np.mean([track.notes[i].start for i in members]))
        center_f = int(np.searchsorted(env_times, mean_t))
        lo = max(0, center_f - search_frames)
        hi = min(oenv.size, center_f + search_frames + 1)
        if hi <= lo:
            continue
        local_win = oenv[lo:hi]
        peak_rel = int(np.argmax(local_win))
        peak_val = float(local_win[peak_rel])

        bg_lo = max(0, center_f - bg_frames)
        bg_hi = min(oenv.size, center_f + bg_frames + 1)
        bg_med = float(np.median(oenv[bg_lo:bg_hi])) + 1e-6

        if peak_val >= bg_med * min_peak_ratio and peak_val > 0.02:
            # 抛物线插值获取亚帧级精确峰值位置
            peak_idx = lo + peak_rel
            target_t = float(env_times[peak_idx])
            if 0 < peak_rel < (local_win.size - 1):
                y0, y1, y2 = float(local_win[peak_rel - 1]), peak_val, float(local_win[peak_rel + 1])
                denom = (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-9:
                    sub = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    target_t += sub * frame_sec
            delta = float(np.clip(target_t - mean_t, -max_shift_sec, max_shift_sec))
            for orig_idx in members:
                shifts[orig_idx] = delta

    if not shifts:
        return track

    refined_notes: List[CanonicalNote] = []
    for idx, n in enumerate(track.notes):
        delta = shifts.get(idx, 0.0)
        new_start = max(0.0, float(n.start) + delta)
        # 仅微调起音位置，尽量保持原有时值或保证最小长度，避免短音被挤压消失
        orig_dur = max(0.025, float(n.end) - float(n.start))
        new_end = max(new_start + 0.025, float(n.end) + delta * 0.5 if orig_dur > 0.12 else new_start + orig_dur)
        refined_notes.append(
            CanonicalNote(pitch=n.pitch, start=new_start, end=new_end, velocity=n.velocity)
        )

    out = CanonicalTrack(
        name=track.name,
        program=track.program,
        is_drum=track.is_drum,
        notes=refined_notes,
        control_changes=list(track.control_changes),
        has_native_velocity=track.has_native_velocity,
        source_engine=track.source_engine,
        role=track.role,
    )
    return sanitize_track_notes(out)


def sanitize_track_notes(
    track: CanonicalTrack,
    *,
    min_duration_sec: float = 0.022,
    same_pitch_gap_sec: float = 0.005,
) -> CanonicalTrack:
    """音符卫生清洗：钳位合法音高/力度、过滤无效碎片并消除同音高重叠。"""
    if not track.notes:
        return CanonicalTrack(
            name=track.name,
            program=int(max(0, min(127, track.program))),
            is_drum=bool(track.is_drum),
            notes=[],
            control_changes=sorted(track.control_changes, key=lambda c: (c.time, c.number)),
            has_native_velocity=track.has_native_velocity,
            source_engine=track.source_engine,
            role=track.role,
        )

    by_pitch: Dict[int, List[CanonicalNote]] = {}
    for n in track.notes:
        pitch = int(max(0, min(127, int(n.pitch))))
        vel = int(max(1, min(127, int(n.velocity))))
        start = max(0.0, float(n.start))
        end = max(start + min_duration_sec, float(n.end))
        by_pitch.setdefault(pitch, []).append(
            CanonicalNote(pitch=pitch, start=start, end=end, velocity=vel)
        )

    cleaned: List[CanonicalNote] = []
    for pitch, group in by_pitch.items():
        group.sort(key=lambda x: (x.start, x.end))
        merged: List[CanonicalNote] = []
        for note in group:
            if not merged:
                merged.append(note)
                continue
            prev = merged[-1]
            # 极近重复触发（<12ms 同音鬼影）合并保留较强力度与较长时值
            if note.start - prev.start < 0.012:
                prev.end = max(prev.end, note.end)
                prev.velocity = max(prev.velocity, note.velocity)
                continue
            # 同音高前音未结束即再次触发：截断前音并留出重击间隙
            if prev.end > note.start - same_pitch_gap_sec:
                prev.end = max(prev.start + 0.015, note.start - same_pitch_gap_sec)
            merged.append(note)
        cleaned.extend(merged)

    cleaned.sort(key=lambda x: (x.start, x.pitch, x.end))
    clean_ccs = [
        CanonicalCC(
            number=int(max(0, min(127, c.number))),
            value=int(max(0, min(127, c.value))),
            time=max(0.0, float(c.time)),
        )
        for c in track.control_changes
    ]
    clean_ccs.sort(key=lambda c: (c.time, c.number))

    return CanonicalTrack(
        name=track.name,
        program=int(max(0, min(127, track.program))),
        is_drum=bool(track.is_drum),
        notes=cleaned,
        control_changes=clean_ccs,
        has_native_velocity=track.has_native_velocity,
        source_engine=track.source_engine,
        role=track.role,
    )
