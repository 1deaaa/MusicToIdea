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

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.cuda_policy import cuda_ready
from core.midi.choir import VOCAL_ROLES, vocal_bleed_anchors
from core.midi.guitar import limit_chord_extension
from core.midi.instrumentation import Palette
from core.midi.solo_dynamics import match_bass_dynamics
from core.midi.vocal_dynamics import balance_vocal_velocities, match_solo_dynamics
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


PIANO_PEDAL_BAKE = "bake"
PIANO_PEDAL_PRESERVE = "preserve_cc64"


class _PitchEnergyTracker:
    """基于高频率分辨率 STFT 的单音高声学能量衰减追踪器（约 5Hz/bin，~12ms 步长）。

    用于在完全不微调模型权重的前提下，依据真实音频物理衰减特征判定：
    1. 音符在预测 KeyOff 处是否仍在全音量共鸣（说明是音后踏板漏捕或半踏板/内声部误截断）；
    2. 琴弦何时遇到真正的制音器落弦断崖（-6 dB / 35ms）或自然衰减至 -13 dB 以下，
       从而既能精准修补柱式/分解和弦里的异常短音，又绝不误拉长真正的跳音（Staccato）。
    """

    def __init__(self, waveform: np.ndarray, sr: int) -> None:
        from scipy.signal import stft

        wave = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
        wave = np.asarray(wave, dtype=np.float32)
        self.sr = int(sr)
        self.valid = wave.size > 0 and self.sr > 0 and float(np.max(np.abs(wave))) >= 1e-6
        if not self.valid:
            self.freqs = np.array([], dtype=np.float32)
            self.times = np.array([], dtype=np.float32)
            self.mag = np.zeros((0, 0), dtype=np.float32)
            self.df = 1.0
            self.hop_s = 0.012
            return

        # 保证在 16kHz / 22.05kHz / 44.1kHz 下均拥有 ~3.9~5.4 Hz/bin 的半音分辨能力
        n_fft = 8192 if self.sr >= 32000 else (4096 if self.sr >= 14000 else 2048)
        hop = max(128, int(round(self.sr * 0.012)))
        freqs, times, zxx = stft(
            wave,
            fs=self.sr,
            window="hann",
            nperseg=n_fft,
            noverlap=n_fft - hop,
            boundary="zeros",
        )
        self.freqs = freqs.astype(np.float32)
        self.times = times.astype(np.float32)
        self.mag = np.abs(zxx).astype(np.float32)
        self.df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(self.sr) / float(n_fft)
        self.hop_s = float(times[1] - times[0]) if len(times) > 1 else float(hop) / float(self.sr)
        self.valid = self.mag.size > 0 and self.times.size >= 4

    def pitch_curve_db(
        self,
        pitch: int,
        t0: float,
        t1: float,
        *,
        harmonics: Tuple[Tuple[int, float], ...] = ((1, 1.0), (2, 0.55)),
    ) -> Tuple[np.ndarray, np.ndarray]:
        """提取指定 MIDI 音高在 [t0, t1] 区间内的加权谐波对数能量曲线 (dB)。"""
        if not self.valid:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        i0 = max(0, min(self.times.size - 1, int(np.searchsorted(self.times, max(0.0, t0)))))
        i1 = max(i0 + 1, min(self.times.size, int(np.searchsorted(self.times, max(t0 + 0.02, t1))) + 1))
        f0 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
        nyquist = 0.5 * float(self.sr)
        n_bins = self.mag.shape[0]

        curve = np.zeros(i1 - i0, dtype=np.float32)
        w_sum = 0.0
        for k, wk in harmonics:
            fh = f0 * k
            if fh >= nyquist * 0.96:
                break
            bc = int(round(fh / self.df))
            if bc <= 0 or bc >= n_bins:
                continue
            b_lo = max(0, bc - 1)
            b_hi = min(n_bins, bc + 2)
            curve += wk * np.max(self.mag[b_lo:b_hi, i0:i1], axis=0)
            w_sum += wk

        if w_sum <= 0.0:
            return self.times[i0:i1], np.full(i1 - i0, -120.0, dtype=np.float32)
        db = 20.0 * np.log10(curve / w_sum + 1e-7)
        return self.times[i0:i1], db.astype(np.float32)

    def is_ringing_across_gap(
        self,
        pitch: int,
        start_s: float,
        raw_end_s: float,
        target_s: float,
        *,
        max_drop_db: float = 9.0,
    ) -> bool:
        """校验音符在 [raw_end_s, target_s] 缝隙期间是否保持发声共鸣（未发生制音断崖）。"""
        if not self.valid:
            return False
        tt, db = self.pitch_curve_db(pitch, start_s, target_s + 0.03)
        if db.size < 3:
            return False
        atk_frames = min(db.size, max(2, int(round(0.06 / self.hop_s))))
        atk_db = float(np.max(db[:atk_frames]))
        i_lo = max(0, min(db.size - 1, int(np.searchsorted(tt, raw_end_s))))
        i_hi = max(i_lo + 1, min(db.size, int(np.searchsorted(tt, target_s)) + 1))
        gap_min_db = float(np.min(db[i_lo:i_hi]))
        return gap_min_db >= (atk_db - max_drop_db)

    def track_acoustic_end(
        self,
        pitch: int,
        start_s: float,
        raw_end_s: float,
        ceiling_s: float,
        *,
        entry_drop_db: float = 9.0,
        decay_drop_db: float = 13.0,
        damper_cliff_db: float = 6.0,
        fallback_on_low_snr: str = "keep_raw",
    ) -> float:
        """从 raw_end_s 向前追踪真实音频衰减边界（含低信噪比保护与制音断崖检测）。"""
        if not self.valid or ceiling_s <= raw_end_s + 0.025:
            return raw_end_s

        tt, db = self.pitch_curve_db(pitch, start_s, ceiling_s + 0.05)
        if tt.size < 4:
            return ceiling_s if fallback_on_low_snr == "keep_ceiling" else raw_end_s

        atk_frames = min(db.size, max(2, int(round(0.06 / self.hop_s))))
        atk_db = float(np.max(db[:atk_frames]))
        if atk_db < -62.0:
            return ceiling_s if fallback_on_low_snr == "keep_ceiling" else raw_end_s

        i_end = max(0, min(db.size - 1, int(np.searchsorted(tt, raw_end_s))))
        step35 = max(2, int(round(0.035 / self.hop_s)))
        i_chk = min(db.size - 1, i_end + step35)
        # 若 raw_end 后 35ms 能量已明显跌落（真实跳音已制音），严禁延展
        if float(db[i_chk]) < (atk_db - entry_drop_db):
            return raw_end_s

        i_ceil = max(i_end, min(db.size - 1, int(np.searchsorted(tt, ceiling_s))))
        best_t = raw_end_s
        for idx in range(max(i_end, 1), i_ceil + 1):
            cur_db = float(db[idx])
            if cur_db < (atk_db - decay_drop_db):
                best_t = float(tt[idx])
                break
            if (
                idx >= step35
                and (float(db[idx - step35]) - cur_db) >= damper_cliff_db
                and cur_db < (atk_db - 4.0)
            ):
                best_t = float(tt[idx])
                break
            best_t = float(tt[idx])

        return max(raw_end_s, min(ceiling_s, best_t))

    def find_sustained_dead_tail(
        self,
        pitch: int,
        start_s: float,
        scan_from_s: float,
        ceiling_s: float,
        *,
        confirm_drop_db: float = 24.0,
        cut_drop_db: float = 20.0,
        hold_sec: float = 0.12,
    ) -> float:
        """防抖持续死尾确认与平滑回溯收口。

        仅当音高能量在 scan_from_s 之后连续 hold_sec 低于 atk - confirm_drop_db 时，
        才认定已进入无声死尾（彻底免疫 RoFormer 提取轨的短暂能量呼吸抖动），
        随后回溯至刚越过 atk - cut_drop_db 处干净收口。
        """
        if not self.valid or ceiling_s <= scan_from_s + 0.15:
            return ceiling_s
        tt, db = self.pitch_curve_db(pitch, start_s, ceiling_s + 0.03)
        if db.size < 6:
            return ceiling_s
        atk_frames = min(db.size, max(2, int(round(0.06 / self.hop_s))))
        atk_db = float(np.max(db[:atk_frames]))
        if atk_db < -62.0:
            return ceiling_s

        confirm_th = atk_db - confirm_drop_db
        cut_th = atk_db - cut_drop_db
        need = max(3, int(round(hold_sec / self.hop_s)))
        i_start = max(atk_frames, int(np.searchsorted(tt, scan_from_s)))
        i_end = min(db.size, int(np.searchsorted(tt, ceiling_s)) + 1)

        run = 0
        for idx in range(i_start, i_end):
            if float(db[idx]) < confirm_th:
                run += 1
                if run >= need:
                    cut_idx = max(i_start, idx - need + 1)
                    while cut_idx > i_start and float(db[cut_idx - 1]) < cut_th:
                        cut_idx -= 1
                    return max(scan_from_s, min(ceiling_s, float(tt[cut_idx])))
            else:
                run = 0
        return ceiling_s


def _find_dissonance_ceiling(
    note: CanonicalNote,
    raw_end: float,
    cand_end: float,
    sorted_notes: List[CanonicalNote],
    *,
    bass_max_semitone: int = 3,
    min_body_dur: float = 0.20,
) -> float:
    """基于心理声学临界频带（Low-Interval Limit）计算踏板/延音尾段的不协和换位收口上限。

    严格遵守两条零回退保护：
    - 绝不缩短手指原生按住的 raw_end（仅修剪延音多拖进下一和声的尾音）；
    - 收口后必须保留至少 min_body_dur (200ms) 完整音头，防止早期经过音破坏和弦完整性。
    """
    if cand_end <= raw_end + 0.05:
        return cand_end
    for nxt in sorted_notes:
        if nxt.start >= cand_end - 0.03:
            break
        if nxt.start <= note.start + 0.08:
            continue
        # 仅在旧音符手指已经松开（或即将松开）时才截断其延音尾，保护有意手按的叠音/挂留
        if nxt.start < raw_end - 0.04:
            continue
        p_diff = abs(nxt.pitch - note.pitch)
        # 低音区 (<C3) 小于四度 (1..3 半音) 落入同一 Bark 临界频带，换根后 25ms 内收口防低频发糊
        if note.pitch < 48 and nxt.pitch < 48 and 1 <= p_diff <= bass_max_semitone:
            target = max(raw_end, nxt.start + 0.025)
            if (target - note.start) >= min_body_dur:
                return min(cand_end, target)
        # 任意音区出现新进场的小二度半音碰撞，在经过音起音后 35ms 内收口
        if p_diff == 1:
            target = max(raw_end, nxt.start + 0.035)
            if (target - note.start) >= min_body_dur:
                return min(cand_end, target)
    return cand_end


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


def _detached_chord_repeats(notes: List[CanonicalNote]) -> set[int]:
    """只保护同步快速重奏的短和弦。单键颤音和每串末音仍可延长。"""
    by_pitch: Dict[int, List[int]] = {}
    for i, note in enumerate(notes):
        by_pitch.setdefault(note.pitch, []).append(i)

    # 同一键至少连打五次，且每次再击前都有明显空隙。排除相邻的重复检测。
    short = set()
    for group in by_pitch.values():
        start = 0
        for j, i in enumerate(group):
            if j + 1 < len(group):
                gap = notes[group[j + 1]].start - notes[i].start
                if .055 <= gap <= .18 and notes[i].end - notes[i].start <= min(.08, gap * .65):
                    continue
            if j - start >= 4:
                short.update(group[start:j])
            start = j + 1
    if len(short) < 3:
        return set()
    indices = np.array(sorted(short))
    times = np.array([notes[i].start for i in indices])
    simultaneous = np.searchsorted(times, times + .025) - np.searchsorted(times, times - .025)
    return set(indices[simultaneous >= 3].tolist())


def apply_piano_pedal_policy(
    track: CanonicalTrack,
    *,
    mode: str = PIANO_PEDAL_BAKE,
    waveform: Optional[np.ndarray] = None,
    sr: int = 0,
    pedal_threshold: int = 64,
    re_onset_gap_sec: float = 0.006,
    max_pedal_extend_sec: float = 4.5,
    _tracker: Optional[_PitchEnergyTracker] = None,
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
            default_muted=bool(track.default_muted),
            aux_reason=str(track.aux_reason or ""),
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
    pitch_tracker: Optional[_PitchEnergyTracker] = _tracker
    if waveform is not None and sr > 0 and waveform.size > 0 and pedal_intervals:
        rms_env, hop_s = _compute_rms_envelope(waveform, sr, hop_sec=0.02)
        if pitch_tracker is None:
            pitch_tracker = _PitchEnergyTracker(waveform, sr)

    # 按起音排序，便于检索后续新进场的低音/小二度冲突音符
    sorted_raw = sorted(track.notes, key=lambda x: (x.start, x.pitch, x.end))
    detached = _detached_chord_repeats(sorted_raw) if pedal_intervals and track.source_engine == "transkun_v2" else set()

    def _refine_pedal_tail(note: CanonicalNote, raw_end: float, cand_end: float) -> float:
        """对踏板拉出的延音尾段做对称防糊保护：防抖持续死尾回溯 + 临界频带不协和收口（零回退）。"""
        out_end = cand_end
        if rms_env is not None and out_end > raw_end:
            out_end = _clamp_end_by_audio_silence(note.start, raw_end, out_end, rms_env, hop_s)

        # 1. 防抖持续死尾截断：仅从击键后 450ms 起介入，需连续 120ms 低于 -24 dB 才确认进入死尾，
        #    并回溯至刚越过 -20 dB 处平滑收口（免疫提取轨呼吸抖动，不误砍柔美长延音）
        min_body_end = max(raw_end, note.start + 0.45)
        if pitch_tracker is not None and pitch_tracker.valid and out_end > min_body_end + 0.15:
            acoustic_cap = pitch_tracker.find_sustained_dead_tail(
                note.pitch,
                note.start,
                min_body_end,
                out_end,
                confirm_drop_db=24.0,
                cut_drop_db=20.0,
                hold_sec=0.12,
            )
            out_end = max(min_body_end, min(out_end, acoustic_cap))

        # 2. 心理声学临界频带不协和尾音收口（低音 <C3 间距 1..3 半音 + 全音区小二度）
        out_end = _find_dissonance_ceiling(
            note,
            raw_end,
            out_end,
            sorted_raw,
            bass_max_semitone=3,
            min_body_dur=0.20,
        )
        return max(raw_end, out_end)

    # 复制并按踏板区间延展音符结束时刻（含音频验证的“音后踏板/切分踏板回捕”与对称防糊截断）
    extended: List[CanonicalNote] = []
    for i, n in enumerate(sorted_raw):
        new_end = float(n.end)
        caught = False
        if pedal_intervals and i not in detached:
            for p_down, p_up in pedal_intervals:
                # 1. 标准命中：音符离键时刻落在踏板踩下区间内（允许 12ms 边沿容差）
                if (p_down - 0.012) <= n.end <= p_up:
                    cand_end = min(p_up, n.start + max_pedal_extend_sec)
                    cand_end = _refine_pedal_tail(n, float(n.end), cand_end)
                    new_end = max(new_end, cand_end)
                    caught = True
                    break

            # 2. 音后踏板回捕（Syncopated Pedal Re-Catch）：
            #    钢琴换和弦常在击键后 100~320ms 才完成踏板抬放重踩，若模型预测的 KeyOff
            #    刚好落在换踩缝隙里，仅当音频中该音高跨过缝隙仍持续共鸣（未发生跳音制音）
            #    时，才判定其已被紧随其后的新踏板接住并顺延至该踏板抬起。
            if not caught and pitch_tracker is not None and pitch_tracker.valid:
                for p_down, p_up in pedal_intervals:
                    if n.end < p_down <= (n.start + 0.48) and (p_down - n.end) <= 0.32:
                        if pitch_tracker.is_ringing_across_gap(n.pitch, n.start, n.end, p_down):
                            cand_end = min(p_up, n.start + max_pedal_extend_sec)
                            cand_end = _refine_pedal_tail(n, float(n.end), cand_end)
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
        default_muted=bool(track.default_muted),
        aux_reason=str(track.aux_reason or ""),
    )
    # 严格执行同音再击截断，确保永不重叠或吞掉二次击键
    return sanitize_track_notes(baked_track, same_pitch_gap_sec=re_onset_gap_sec)


def repair_premature_offsets_from_audio(
    track: CanonicalTrack,
    waveform: Optional[np.ndarray],
    sr: int,
    *,
    chord_window_sec: float = 0.025,
    re_onset_gap_sec: float = 0.006,
    max_arpeggio_duration_sec: float = 0.70,
    chord_repair_max_dur: float = 0.36,
    arpeggio_repair_max_dur: float = 0.32,
    _tracker: Optional[_PitchEnergyTracker] = None,
) -> CanonicalTrack:
    """基于音频声学衰减与和弦一致性的异常欠延通用修复（同步遵守临界频带不协和收口上限）。

    钢琴只复核同起和弦内异常短促且持续共鸣的音，保留独立短音和断奏。
    其他拨弦及打击弦乐还复核分解和弦与独立短音。吉他和弦同时收弦时额外检查短窗衰减。
    延长受同音重击、声学衰减和不协和换位边界限制。
    """
    if track.is_drum or not track.notes or waveform is None or sr <= 0 or waveform.size == 0:
        return track

    tracker = _tracker if _tracker is not None else _PitchEnergyTracker(waveform, sr)
    if not tracker.valid:
        return track

    notes = [
        CanonicalNote(pitch=n.pitch, start=n.start, end=n.end, velocity=n.velocity)
        for n in sorted(track.notes, key=lambda x: (x.start, x.pitch, x.end))
    ]

    # 构建每个音符的同音高下一次起音上限（若已被同音再击正常截断则绝不触碰）
    next_same_limit: Dict[int, float] = {}
    by_pitch: Dict[int, List[Tuple[int, float]]] = {}
    for idx, n in enumerate(notes):
        by_pitch.setdefault(n.pitch, []).append((idx, n.start))
    for group in by_pitch.values():
        for k in range(len(group) - 1):
            next_same_limit[group[k][0]] = group[k + 1][1] - re_onset_gap_sec

    # 按起音时刻聚合为柱式和弦簇（<= 25ms）
    clusters: List[List[int]] = []
    for idx, n in enumerate(notes):
        if not clusters or (n.start - notes[clusters[-1][0]].start) > chord_window_sec:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)

    for cl in clusters:
        if len(cl) >= 2:
            durs = [notes[i].end - notes[i].start for i in cl]
            ends = [notes[i].end for i in cl]
            if len(cl) == 2:
                # 二音和程/八度：以较长声部作为声学追踪上限（实际截断点仍由音频制音断崖决定）
                ref_dur = float(max(durs))
                ref_end = float(max(ends))
            else:
                sustained = [notes[i] for i in cl if (notes[i].end - notes[i].start) >= 0.22]
                if sustained:
                    ref_dur = float(np.median([x.end - x.start for x in sustained]))
                    ref_end = float(np.median([x.end for x in sustained]))
                else:
                    ref_dur = float(np.percentile(durs, 75))
                    ref_end = float(np.percentile(ends, 75))
        else:
            ref_dur = 0.0
            ref_end = 0.0

        for i in cl:
            n = notes[i]
            d = n.end - n.start
            same_lim = next_same_limit.get(i, n.start + 4.5)
            # 已被同音再击紧贴截断的音符属于正常连击，跳过
            if same_lim - n.end <= 0.04:
                continue

            ceiling_s: Optional[float] = None
            if len(cl) >= 2 and ref_dur >= 0.18 and d < chord_repair_max_dur and d < (0.65 * ref_dur):
                ceiling_s = min(ref_end, same_lim)
            elif d < arpeggio_repair_max_dur:
                ceiling_s = min(n.start + max_arpeggio_duration_sec, same_lim)

            if ceiling_s is not None and ceiling_s > n.end + 0.025:
                # 钢琴离键后的自然释音也能持续数百毫秒。仅凭短时余响补长会吞掉
                # 断奏和快速跑句。要求和弦内极短的异常截断，并确认
                # 离键后仍有一段接近击键强度的持续音。
                if track.role == "piano":
                    if len(cl) < 2 or d > 0.09 or d >= 0.3 * ref_dur:
                        continue
                    probe = n.end + 0.12
                    if probe > ceiling_s or not tracker.is_ringing_across_gap(
                        n.pitch, n.start, n.end, probe, max_drop_db=5.0,
                    ):
                        continue
                # 延展上限同步遵守临界频带与小二度不协和收口，避免补齐欠延音时拉出新串扰
                ceiling_s = _find_dissonance_ceiling(
                    n,
                    n.end,
                    ceiling_s,
                    notes,
                    bass_max_semitone=3,
                    min_body_dur=0.20,
                )
                if ceiling_s > n.end + 0.025:
                    repaired_end = tracker.track_acoustic_end(n.pitch, n.start, n.end, ceiling_s)
                    if repaired_end > n.end + 0.025:
                        # 用整组原始音尾判断，避免先延长的弦改变后面各弦的判断。
                        if track.role == "guitar" and len(cl) >= 2 and any(
                            notes[j].pitch != n.pitch and abs(end - n.end) < .035
                            for j, end in zip(cl, ends)
                        ):
                            repaired_end = limit_chord_extension(waveform, sr, n, repaired_end)
                        n.end = repaired_end

    out = CanonicalTrack(
        name=track.name,
        program=track.program,
        is_drum=False,
        notes=notes,
        control_changes=list(track.control_changes),
        has_native_velocity=track.has_native_velocity,
        source_engine=track.source_engine,
        role=track.role,
        default_muted=bool(track.default_muted),
        aux_reason=str(track.aux_reason or ""),
    )
    return sanitize_track_notes(out, same_pitch_gap_sec=re_onset_gap_sec)


def _restore_piano_accent(pitches, native, calibrated, floor):
    """只在原本突出的最高音被校准压到内声部之下或打平时，部分恢复其重音。"""
    top = int(np.argmax(pitches))
    others = np.arange(len(pitches)) != top
    margin = native[top] - native[others].max()
    if margin < 6:
        return calibrated
    current = calibrated[top] - calibrated[others].max()
    if current > 0 or native[top] - native.mean() <= calibrated[top] - calibrated.mean():
        return calibrated

    # 只补回差距的四分之三。按力度平方估计振幅，维持和弦总功率和内声部比例。
    values = calibrated.astype(float)
    power = np.sum(values ** 4)
    values[top] += min(12, .75 * (margin - current))
    values *= (power / np.sum(values ** 4)) ** .25
    return np.clip(np.rint(values), floor, 122).astype(int)


def calibrate_piano_velocities_from_audio(
    track: CanonicalTrack,
    waveform: Optional[np.ndarray],
    sr: int,
    *,
    blend_alpha: float = 0.70,
    macro_weight: float = 0.58,
    chord_rel_keep: float = 0.20,
    poly_gamma: float = 0.55,
    span_scale: float = 1.40,
    min_vel_bounds: Tuple[int, int] = (28, 46),
    max_vel: int = 115,
    _tracker: Optional[_PitchEnergyTracker] = None,
) -> CanonicalTrack:
    """双尺度声学-神经协同钢琴力度校准（带复音并发能量补偿与曲目真实 dB 动态自适应底线）。

    原理与实证依据：
    - 神经转谱模型（如 Transkun V2）因前端特征归一化具备局部增益不变性，能准确捕捉同和弦内部
      各声部的相对触键层次，但在跨乐段宏观动态（pp vs ff）以及 RoFormer 提取钢琴轨（3-8 kHz
      高频锤击亮度受损）上易出现动态压平或力度漂移；
    - 复音并发能量补偿（依据声学非相干叠加定律）：从时域局部起音 RMS 中扣除同期活跃发声音数
      K_eff 带来的叠加红利（poly_gamma * 10*log10(K_eff)），防止前奏稀疏单音相对密集和弦被压虚；
    - 自适应物理底线：按原音频活跃演奏帧真实物理跨度（Orig_Span dB）经标准 MIDI RP-012 平方
      响应公式（40*log10(max_vel/min_vel)）自适应决定底线，避免对紧凑流行曲过度拉伸弱音。
    """
    if (
        track.is_drum
        or not track.notes
        or waveform is None
        or sr <= 0
        or waveform.size == 0
        or blend_alpha <= 0.0
    ):
        return track

    wave = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
    wave = np.asarray(wave, dtype=np.float32)
    if float(np.max(np.abs(wave))) < 1e-6:
        return track

    tracker = _tracker if _tracker is not None else _PitchEnergyTracker(wave, sr)
    if not tracker.valid:
        return track

    # 1. 测量原音频活跃演奏帧的真实物理动态跨度 (dB)，自适应推导合理 min_vel 底线
    hop_rms = max(1, int(round(sr * 0.10)))
    win_rms = max(hop_rms * 2, int(round(sr * 0.20)))
    if len(wave) >= win_rms:
        sq = wave.astype(np.float32) ** 2
        csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
        starts_r = np.arange(0, len(wave) - win_rms + 1, hop_rms)
        rms_fr = np.sqrt(np.maximum(0.0, (csum[starts_r + win_rms] - csum[starts_r]) / float(win_rms)))
        db_fr = 20.0 * np.log10(rms_fr + 1e-6)
        pk_db = float(np.percentile(db_fr, 98)) if db_fr.size else -10.0
        act_db = db_fr[db_fr > (pk_db - 32.0)]
        orig_span_db = float(np.percentile(act_db, 95) - np.percentile(act_db, 10)) if act_db.size >= 8 else 14.0
    else:
        orig_span_db = 14.0

    eff_span_db = float(np.clip(orig_span_db * span_scale, 10.5, 22.0))
    adapt_min_vel = int(round(max_vel * (10.0 ** (-eff_span_db / 40.0))))
    adapt_min_vel = int(np.clip(adapt_min_vel, min_vel_bounds[0], min_vel_bounds[1]))

    # 2. 逐音计算单音高前 3 次谐波起音 dB + 扣除复音叠加红利的等效单音宏观起音 dB
    notes = sorted(track.notes, key=lambda x: (x.start, x.pitch, x.end))
    n_cnt = len(notes)
    pitch_db = np.empty(n_cnt, dtype=np.float64)
    macro_db = np.empty(n_cnt, dtype=np.float64)
    v_nn = np.array([float(n.velocity) for n in notes], dtype=np.float64)

    for idx, n in enumerate(notes):
        _, db_c = tracker.pitch_curve_db(
            n.pitch,
            n.start,
            min(n.end, n.start + 0.075),
            harmonics=((1, 1.0), (2, 0.55), (3, 0.30)),
        )
        p_pk = float(np.max(db_c)) if db_c.size else -60.0
        tilt = float(np.clip((float(n.pitch) - 60.0) / 12.0 * 0.55, -1.8, 3.0))
        pitch_db[idx] = p_pk + tilt

        # 统计当前起音时刻的等效并发发声音数 K_eff（新起音权重=1.0，持续余韵按自然衰减加权）
        k_eff = 0.0
        t_cur = n.start
        j = idx
        while j >= 0 and (t_cur - notes[j].start) <= 3.5:
            q = notes[j]
            if q.end > t_cur + 0.015:
                age = max(0.0, t_cur - q.start)
                k_eff += 1.0 if age <= 0.04 else float(np.exp(-age / 0.75))
            j -= 1
        j = idx + 1
        while j < n_cnt and (notes[j].start - t_cur) <= 0.045:
            k_eff += 1.0
            j += 1
        k_eff = max(1.0, k_eff)

        i0 = max(0, int(round(n.start * sr)))
        i1 = min(len(wave), int(round((n.start + 0.065) * sr)))
        seg = wave[i0:i1]
        rms_loc = float(np.sqrt(np.mean(seg * seg) + 1e-12)) if seg.size else 1e-6
        raw_macro = 20.0 * np.log10(rms_loc + 1e-7)
        macro_db[idx] = raw_macro - poly_gamma * 10.0 * np.log10(k_eff)

    v_macro = _map_db_to_velocity(
        macro_db, min_vel=adapt_min_vel, max_vel=max_vel, min_span_db=max(14.0, orig_span_db)
    ).astype(np.float64)
    v_pitch = _map_db_to_velocity(
        pitch_db, min_vel=adapt_min_vel, max_vel=max_vel, min_span_db=max(16.0, orig_span_db + 2.0)
    ).astype(np.float64)
    v_ac = macro_weight * v_macro + (1.0 - macro_weight) * v_pitch

    alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    keep = float(np.clip(chord_rel_keep, 0.0, 1.0))
    clusters: List[List[int]] = []
    if keep > 0.0:
        for idx, n in enumerate(notes):
            if not clusters or (n.start - notes[clusters[-1][0]].start) > 0.025:
                clusters.append([idx])
            else:
                clusters[-1].append(idx)
        v_out = np.empty(n_cnt, dtype=np.float64)
        w_nn_rel = (1.0 - alpha) + alpha * keep
        for cl in clusters:
            nn_vals = v_nn[cl]
            ac_vals = v_ac[cl]
            nn_mean = float(np.mean(nn_vals))
            ac_mean = float(np.mean(ac_vals))
            fused_mean = (1.0 - alpha) * nn_mean + alpha * ac_mean
            rel = w_nn_rel * (nn_vals - nn_mean) + (1.0 - w_nn_rel) * (ac_vals - ac_mean)
            v_out[cl] = fused_mean + rel
    else:
        v_out = (1.0 - alpha) * v_nn + alpha * v_ac

    hard_floor = max(22, adapt_min_vel - 6)
    v_final = np.clip(np.round(v_out), hard_floor, 122).astype(int)
    if track.has_native_velocity and 0 < keep < 1:
        for cl in clusters:
            if len(cl) > 1:
                v_final[cl] = _restore_piano_accent(
                    [notes[i].pitch for i in cl], v_nn[cl], v_final[cl], hard_floor
                )
    new_notes = [
        CanonicalNote(pitch=n.pitch, start=n.start, end=n.end, velocity=int(v))
        for n, v in zip(notes, v_final)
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
        default_muted=track.default_muted,
        aux_reason=track.aux_reason,
    )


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


def _compute_stft_mag_fast(
    wave: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """统一高分辨率 STFT 幅度谱计算：长音频自动启用 PyTorch CUDA GPU 加速，短样本/无独显无损回退 SciPy CPU。"""
    n_fft = int(n_fft)
    hop = max(1, int(hop))
    if wave.size >= max(n_fft * 4, int(sr) * 4):
        try:
            import torch

            if cuda_ready():
                dev = torch.device("cuda")
                with torch.no_grad():
                    w_t = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).to(dev)
                    win = torch.hann_window(n_fft, periodic=True, device=dev, dtype=torch.float32)
                    z = torch.stft(w_t, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
                    mag = z.abs().cpu().numpy().astype(np.float32)
                    del w_t, win, z
                freqs = np.linspace(0.0, 0.5 * float(sr), mag.shape[0], dtype=np.float64)
                times = np.arange(mag.shape[1], dtype=np.float64) * (float(hop) / float(sr))
                return freqs, times, mag
        except Exception:
            pass

    from scipy.signal import stft

    freqs, times, zxx = stft(wave, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    return freqs, times, np.abs(zxx).astype(np.float32)


def _compute_onset_flux_fast(
    wave: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算对数频谱正半波通量起音包络（GPU 全链路完成 STFT+对数差分+频轴均值，仅回传 1D 包络）。"""
    n_fft = int(n_fft)
    hop = max(1, int(hop))
    if wave.size >= max(n_fft * 8, int(sr) * 4):
        try:
            import torch

            if cuda_ready():
                dev = torch.device("cuda")
                with torch.no_grad():
                    w_t = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).to(dev)
                    win = torch.hann_window(n_fft, periodic=True, device=dev, dtype=torch.float32)
                    z = torch.stft(w_t, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
                    log_mag = torch.log1p(100.0 * z.abs())
                    diff = torch.clamp(log_mag[:, 1:] - log_mag[:, :-1], min=0.0)
                    oenv = diff.mean(dim=0).cpu().numpy().astype(np.float32)
                    n_t = int(z.shape[1])
                    del w_t, win, z, log_mag, diff
                times = np.arange(n_t, dtype=np.float64) * (float(hop) / float(sr))
                env_times = 0.5 * (times[:-1] + times[1:])
                return env_times, oenv
        except Exception:
            pass

    from scipy.signal import stft

    _f, times, zxx = stft(
        wave,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    if times.size < 2:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float32)
    log_mag = np.log1p(100.0 * np.abs(zxx).astype(np.float32))
    diff = np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1])
    oenv = np.mean(diff, axis=0)
    env_times = 0.5 * (times[:-1] + times[1:])
    return env_times, oenv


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
            default_muted=bool(track.default_muted),
            aux_reason=str(track.aux_reason or ""),
        )

    # 有音高乐器：高频率分辨率 STFT（n_fft=4096，约 3.9~5.4Hz/bin，轻松区分相邻半音，长音频自动走 GPU）
    n_fft = 4096 if sr >= 16000 else 2048
    hop = max(128, int(round(sr * 0.012)))
    freqs, times, mag = _compute_stft_mag_fast(wave, sr, n_fft, hop)  # [F, T]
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
    if track.role in VOCAL_ROLES:
        vels = balance_vocal_velocities(track.notes, vels, mag, times, df)
        if track.source_engine == "game" and not track.has_native_velocity:
            vels = match_solo_dynamics(track.notes, vels, wave, sr, min_vel, max_vel)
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
        default_muted=track.default_muted,
        aux_reason=track.aux_reason,
    )


def deduplicate_cross_track_overlaps(
    tracks: Sequence[CanonicalTrack],
    *,
    stem_role: str = "other",
    onset_tol_sec: float = 0.09,
) -> List[CanonicalTrack]:
    """消除同一分轨多乐器转写时的跨子轨同音高重影叠加（彻底根治管乐/弦乐重复叠吹成破风琴墙）。

    原理：
    - MuScriptor 在密集交响管乐（Wind）或弦乐（Strings）分轨中，常将同一个和弦音符同时抄写到
      3~5 条相邻乐器轨（例如同一铜管音同时出现在 french horn / trumpet / trombone / clarinet），
      在 SoundFont 回放时产生 +10~12 dB 叠加轰鸣与相位怪声；
    - 本函数在同分轨内检测同一 pitch 且起音相近（<= onset_tol_sec）的重影音符，依据乐器标准物理音域
      中心、交响编制主干优先级与时值完整性，仅保留最合理的 1 条归属声部。
    """
    if len(tracks) <= 1:
        return list(tracks)

    role = (stem_role or "other").lower()
    if role not in ("wind", "strings", "synth_misc", "other", "auto", "full_mix"):
        return list(tracks)

    # 各常见交响/流行 GM 音色的标准舒适音域中心与主干优先级权重
    # (preferred_low, preferred_high, core_priority)
    inst_profile: Dict[int, Tuple[int, int, float]] = {
        # 弦乐五部
        40: (58, 96, 3.2),  # violin
        41: (48, 72, 2.8),  # viola
        42: (36, 62, 3.0),  # cello
        43: (24, 46, 3.1),  # contrabass
        48: (45, 84, 1.8),  # string ensemble (当已有清晰四部时优先归入具体声部，避免重影)
        # 管乐交响主力
        73: (67, 98, 3.1),  # flute
        72: (76, 105, 2.6),  # piccolo
        68: (60, 84, 2.9),  # oboe
        69: (52, 74, 2.7),  # english horn
        71: (50, 82, 2.8),  # clarinet
        70: (34, 62, 2.9),  # bassoon
        56: (55, 84, 3.2),  # trumpet
        60: (44, 72, 3.4),  # french horn（交响铜管核心）
        57: (38, 64, 3.0),  # trombone
        58: (28, 52, 3.1),  # tuba
        61: (42, 74, 1.7),  # brass section（避免与具体铜管重复）
        # 萨克斯家族（在交响管乐中优先级低于原生铜木管）
        64: (54, 78, 1.4),
        65: (49, 75, 1.4),
        66: (44, 70, 1.4),
        67: (34, 60, 1.3),
        # 杂项原声主力优先于合成器铺底
        46: (30, 94, 3.2),  # orchestral harp
        47: (36, 56, 3.3),  # timpani
    }

    def _fit_score(tr_idx: int, tr: CanonicalTrack, note: CanonicalNote) -> float:
        lo, hi, prio = inst_profile.get(tr.program, (36, 84, 2.0))
        p = note.pitch
        if role == "wind":
            # 同起同音时，大轨的音符总数不能说明这一个音的来源。
            # 仅保留对泛用音色的折扣，按可奏音域内的相对位置和时长比较。
            low, high = _HARD_PHYSICAL_RANGE.get(tr.program, (30, 90))
            half = (high - low) / 2
            center = 1.0 - abs(p - low - half) / max(12.0, half)
            length = min(1.0, max(0.0, note.end - note.start))
            return center + 0.4 * length + min(prio - 2.0, 0.0) - (0.0 if low <= p <= high else 10.0)
        if lo <= p <= hi:
            mid = 0.5 * (lo + hi)
            range_score = 2.0 - abs(p - mid) / max(12.0, 0.5 * (hi - lo))
        else:
            dist = (lo - p) if p < lo else (p - hi)
            range_score = -0.35 * dist
        dur_bonus = min(0.6, max(0.0, note.end - note.start) * 0.4)
        # 鼓励保留音符更丰富的核心轨而非偶发杂轨
        size_bonus = min(0.8, np.log1p(len(tr.notes)) * 0.12)
        return prio + range_score + dur_bonus + size_bonus - tr_idx * 1e-4

    # 按音高分桶做跨轨去重
    by_pitch: Dict[int, List[Tuple[float, int, int, CanonicalNote]]] = {}
    for tr_idx, tr in enumerate(tracks):
        if tr.is_drum:
            continue
        for n_idx, n in enumerate(tr.notes):
            by_pitch.setdefault(n.pitch, []).append((n.start, tr_idx, n_idx, n))

    drop_set: set[Tuple[int, int]] = set()
    for _pitch, items in by_pitch.items():
        if len(items) <= 1:
            continue
        items.sort(key=lambda x: x[0])
        # 聚成起音间隔 <= onset_tol_sec 的同音高簇
        cluster: List[Tuple[float, int, int, CanonicalNote]] = [items[0]]

        def _resolve_cluster(cl: List[Tuple[float, int, int, CanonicalNote]]) -> None:
            if len(cl) <= 1:
                return
            distinct_tracks = {x[1] for x in cl}
            if len(distinct_tracks) <= 1:
                return
            # 选出最佳归属音符，其余跨轨同音重影全部剔除
            best = max(cl, key=lambda x: _fit_score(x[1], tracks[x[1]], x[3]))
            for item in cl:
                if item[1] != best[1]:
                    drop_set.add((item[1], item[2]))

        for item in items[1:]:
            if (item[0] - cluster[0][0]) <= onset_tol_sec:
                cluster.append(item)
            else:
                _resolve_cluster(cluster)
                cluster = [item]
        _resolve_cluster(cluster)

    if not drop_set:
        return list(tracks)

    out: List[CanonicalTrack] = []
    for tr_idx, tr in enumerate(tracks):
        if tr.is_drum:
            out.append(tr)
            continue
        kept_notes = [n for n_idx, n in enumerate(tr.notes) if (tr_idx, n_idx) not in drop_set]
        if kept_notes:
            out.append(
                CanonicalTrack(
                    name=tr.name,
                    program=tr.program,
                    is_drum=False,
                    notes=kept_notes,
                    control_changes=list(tr.control_changes),
                    has_native_velocity=tr.has_native_velocity,
                    source_engine=tr.source_engine,
                    role=tr.role,
                    default_muted=tr.default_muted,
                    aux_reason=tr.aux_reason,
                    pitch_bends=list(tr.pitch_bends),
                )
            )
    return out


# 乐器硬物理可奏音域表（MIDI 音高上下界，基于标准交响/乐队配器物理极限，用于拦截不可能泛音鬼音与跨音域错归）
_HARD_PHYSICAL_RANGE: Dict[int, Tuple[int, int]] = {
    40: (55, 103),  # Violin: G3..G7
    41: (48, 86),   # Viola: C3..D6
    42: (36, 76),   # Cello: C2..E5
    43: (24, 58),   # Contrabass: C1..Bb3
    47: (33, 62),   # Timpani: A1..D4（高频 G6/D6 必为钟琴/竖琴泛音误检）
    56: (52, 86),   # Trumpet: E3..D6
    57: (34, 72),   # Trombone: Bb1..C5
    58: (24, 65),   # Tuba: C1..F4
    60: (34, 77),   # French Horn: Bb1..F5
    61: (32, 82),   # Brass Section
    68: (58, 91),   # Oboe: Bb3..G6
    69: (52, 84),   # English Horn: E3..C6
    70: (34, 75),   # Bassoon: Bb1..Eb5
    71: (50, 91),   # Clarinet: D3..G6（低于 D3 的低音必为大管/低铜管错归）
    72: (72, 104),  # Piccolo: C5..G#7
    73: (59, 98),   # Flute: B3..D7（高于 D7 必为高频泛音鬼音）
}

_COMFORT_RANGE: Dict[int, Tuple[int, int]] = {
    40: (55, 98), 41: (48, 79), 42: (36, 69), 43: (24, 52), 48: (36, 94), 49: (36, 94),
    56: (52, 86), 57: (36, 68), 58: (26, 56), 60: (36, 76), 61: (36, 78),
    68: (58, 88), 69: (52, 78), 70: (34, 66), 71: (50, 86), 72: (72, 102), 73: (60, 96),
}

_SUBFAMILY_OF: Dict[int, str] = {
    40: "bowed", 41: "bowed", 42: "bowed", 43: "bowed", 45: "bowed", 48: "bowed", 49: "bowed",
    56: "brass", 57: "brass", 58: "brass", 60: "brass", 61: "brass",
    68: "woodwind", 69: "woodwind", 70: "woodwind", 71: "woodwind", 72: "woodwind", 73: "woodwind",
    64: "sax", 65: "sax", 66: "sax", 67: "sax",
    32: "bass", 33: "bass",
}


def in_instrument_range(program: int, pitch: int) -> bool:
    """按与声部归并一致的音域判断能否加入新音。"""
    lo, hi = _HARD_PHYSICAL_RANGE.get(program, (21, 108))
    return lo <= pitch <= hi


def _clear_brass_fundamental(note: CanonicalNote, wave_16k: np.ndarray) -> bool:
    """在待删的高音上核对基频与前两条泛音，排除低八度乐器的强泛音。"""
    start = max(0, round(note.start * 16000))
    audio = wave_16k[start:round(note.end * 16000)]
    if len(audio) < 1280:  # 至少 80 ms，避免只看到音头噪声。
        return False
    frames = np.lib.stride_tricks.sliding_window_view(audio, 800)[::320]
    power = np.abs(np.fft.rfft(frames * np.hanning(800), n=4096)) ** 2
    center = 440 * 2 ** ((note.pitch - 69) / 12) * 4096 / 16000
    # 跟随每帧正负一个半音内的最强峰，保留滑奏和颤音。
    lo, hi = round(center * 2 ** (-1 / 12)), round(center * 2 ** (1 / 12))
    peak = lo + power[:, lo:hi + 1].argmax(axis=1)

    def band(multiple):
        bins = np.rint(peak[:, None] * multiple).astype(int) + np.arange(-6, 7)
        return power[np.arange(len(peak))[:, None], bins].sum(axis=1)

    first, second, third = band(1), band(2), band(3)
    total = power.sum(axis=1)
    # 若半频、三倍半频也很强，当前候选很可能只是低音的第二谐波。
    supported = (
        (first > .04 * total) & (second > .01 * total) & (third > .005 * total)
        & (first + second + third > .20 * total)
        & (band(.5) + band(1.5) < .20 * first)
    )
    return np.mean(supported) >= .5


def enforce_instrument_physical_ranges(
    tracks: Sequence[CanonicalTrack],
    *,
    stem_role: str = "other",
    wave_16k: Optional[np.ndarray] = None,
) -> List[CanonicalTrack]:
    """按交响/乐队真实物理可奏音域修正越界音符（零丢失可承接音符，剔除物理不可能的高频泛音鬼音）。

    - 若某音符超出本轨物理音域（如 Clarinet 出现 C2-G#2，或 Timpani 出现 D6/G6）：
      1) 优先在同分轨现有兄弟轨中寻找物理音域可容纳且无同音碰撞的最佳轨无损转交（同子家族优先）；
      2) 无法转交时，只保留录音能确认的铜管高音区延伸。无音频时沿用原音域限制。
    """
    if not tracks:
        return []
    working = [
        CanonicalTrack(
            name=tr.name,
            program=tr.program,
            is_drum=tr.is_drum,
            notes=[CanonicalNote(n.pitch, n.start, n.end, n.velocity) for n in tr.notes],
            control_changes=list(tr.control_changes),
            has_native_velocity=tr.has_native_velocity,
            source_engine=tr.source_engine,
            role=tr.role,
            default_muted=tr.default_muted,
            aux_reason=tr.aux_reason,
        )
        for tr in tracks
        if tr.notes
    ]
    if not working:
        return []

    role_low = (stem_role or "other").lower()
    for idx, tr in enumerate(working):
        if tr.is_drum or tr.program not in _HARD_PHYSICAL_RANGE:
            continue
        lo, hi = _HARD_PHYSICAL_RANGE[tr.program]
        kept: List[CanonicalNote] = []
        src_fam = _SUBFAMILY_OF.get(tr.program, "")
        for n in tr.notes:
            if lo <= n.pitch <= hi:
                kept.append(n)
                continue
            # Timpani 高频越界（> D4）一律是钟琴/竖琴高频泛音串音，直接丢弃而不污染其他轨
            if tr.program == 47 and n.pitch > hi:
                continue
            # 尝试转交同分轨中物理音域可承接且音符数更多的兄弟轨
            best_target = None
            best_score = -1e9
            for j, sib in enumerate(working):
                if j == idx or sib.is_drum or not sib.notes:
                    continue
                if role_low not in ("other", "auto", "full_mix") and sib.role and tr.role and sib.role != tr.role:
                    continue
                s_lo, s_hi = _HARD_PHYSICAL_RANGE.get(sib.program, (21, 108))
                if not (s_lo <= n.pitch <= s_hi):
                    continue
                sib_fam = _SUBFAMILY_OF.get(sib.program, "")
                # 仅允许同子家族转交，或 Wind 分轨内木管超低音（如 Clarinet <50）转给铜管/低音管
                same_fam = bool(src_fam and sib_fam == src_fam)
                wind_low_bridge = (
                    role_low == "wind"
                    and src_fam in ("woodwind", "brass")
                    and sib_fam in ("woodwind", "brass")
                    and n.pitch < lo
                )
                if not (same_fam or wind_low_bridge):
                    continue
                # 距离舒适音域中心越近、主轨越强得分越高
                c_lo, c_hi = _COMFORT_RANGE.get(sib.program, (s_lo, s_hi))
                center = 0.5 * (c_lo + c_hi)
                sc = (10.0 if same_fam else 0.0) - abs(n.pitch - center) * 0.2 + float(np.log1p(len(sib.notes)))
                if sc > best_score:
                    best_score = sc
                    best_target = sib
            if best_target is not None:
                has_dup = any(
                    pn.pitch == n.pitch and abs(pn.start - n.start) <= 0.14
                    for pn in best_target.notes
                )
                if not has_dup:
                    best_target.notes.append(n)
            elif (src_fam == "brass" and hi < n.pitch <= hi + 3 and wave_16k is not None
                  and _clear_brass_fundamental(n, wave_16k)):
                kept.append(n)
        tr.notes = kept

    return [sanitize_track_notes(tr) for tr in working if tr.notes]


def separate_phrases(notes: Sequence[CanonicalNote], *, gap=1.4):
    """按连续发声区间划分乐句，避免和弦内短音掩盖仍在持续的长音。"""
    phrase = []
    stop = 0.0
    for note in sorted(notes, key=lambda n: n.start):
        if phrase and note.start > stop + gap:
            yield phrase
            phrase = []
        phrase.append(note)
        stop = max(stop, note.end)
    if phrase:
        yield phrase


def _recurring_lines(notes: Sequence[CanonicalNote]) -> bool:
    """两次独立且有旋律变化的长乐句，不因全曲相对占比小就整轨归并。"""
    count = 0
    for line in separate_phrases(notes):
        if len(line) >= 12 and len({m.pitch for m in line}) >= 3:
            count += 1
            if count >= 2:
                return True
    return False


def _count_5s_islands(notes: Sequence[CanonicalNote]) -> Tuple[int, int, int]:
    """统计音符在 5 秒窗口上的覆盖度：(活跃窗数, 离散孤岛数, 最长连续窗数)。"""
    if not notes:
        return 0, 0, 0
    wins = sorted({int(max(0.0, n.start) // 5.0) for n in notes})
    islands = 0
    max_run = 0
    cur_run = 0
    prev = -99
    for w in wins:
        if w == prev + 1:
            cur_run += 1
        else:
            islands += 1
            cur_run = 1
        if cur_run > max_run:
            max_run = cur_run
        prev = w
    return len(wins), islands, max_run


def consolidate_voice_leading_hops(
    tracks: Sequence[CanonicalTrack],
    *,
    stem_role: str = "other",
    phrase_gap_sec: float = 1.2,
    handoff_gap_sec: float = 0.95,
    wave_16k: Optional[np.ndarray] = None,
) -> List[CanonicalTrack]:
    """同子家族声部进行连续性粘合与过度分轨收敛（根治 MuScriptor 5 秒切片边界音色乱跳与碎轨膨胀）。

    通用五级确定性音乐学修复（零丢失真实旋律，兼容交响/流行/摇滚/电音全曲风）：
    0. 物理音域硬校验：修正不可能的越界音符（如定音鼓 G6、单簧管 C2、长笛 B7）；
    1. 弓弦双模态收敛：
       - 交响多声部编制（violin/viola/cello/contrabass >= 65%）：消除第 5 轨 string_ensemble 跳轨，
         按音域与声部进行连续性无损归入四部弓弦；
       - 流行弦乐铺底编制（string_ensemble >= 55%）：将偶发孤立独奏提琴碎片归并入 string_ensemble；
    2. Bass 单轨音色锁定：同一 Bass 分轨在 5 秒窗间无复调交替横跳（electric <-> acoustic）时锁定主音色；
    3. 跨 5.0s 切片边界同音缝合 + 同音区无碰撞延续乐句粘合（放宽至 <=28 音且 <=14.0s）；
    4. 同子家族微碎片（<55 音且占比 <6.5%）与高频闪现抖动轨（<130 音、占比 <14%、无长连续乐段）无损归并。
    """
    if not tracks:
        return []

    role = (stem_role or "other").lower()
    if role not in ("wind", "strings", "bass", "guitar", "synth_misc", "other", "auto", "full_mix"):
        return list(tracks)

    # 阶段 0：先执行物理音域硬校验与跨音域错归修正
    working = enforce_instrument_physical_ranges(tracks, stem_role=role, wave_16k=wave_16k)
    if len(working) <= 1:
        return working

    for tr in working:
        tr.notes.sort(key=lambda x: (x.start, x.pitch))

    # 阶段 1：弓弦双模态收敛（彻底根治交响 5 轨 string_ensemble 横跳 & 流行弦乐乱跳独奏中/大提琴）
    bowed_indices = [i for i, tr in enumerate(working) if (not tr.is_drum) and _SUBFAMILY_OF.get(tr.program) == "bowed"]
    if len(bowed_indices) >= 2:
        section_idxs = [i for i in bowed_indices if working[i].program in (40, 41, 42, 43)]
        ens_idxs = [i for i in bowed_indices if working[i].program in (48, 49)]
        sec_total = sum(len(working[i].notes) for i in section_idxs)
        ens_total = sum(len(working[i].notes) for i in ens_idxs)
        bowed_total = sec_total + ens_total

        # 模态 A：交响多部弓弦占主导（>=2 个分部且占比 >=65%）-> 消除 string_ensemble 跳轨，按音域与声部连续归位
        if len(section_idxs) >= 2 and ens_idxs and bowed_total > 0 and (sec_total / float(bowed_total)) >= 0.65:
            sec_by_prog = {working[i].program: working[i] for i in section_idxs}
            # 自然分部中心音高（Contrabass/Cello/Viola/Violin）
            reg_centers = {43: 38.0, 42: 50.0, 41: 60.0, 40: 74.0}
            for ei in ens_idxs:
                ens_tr = working[ei]
                for n in ens_tr.notes:
                    best_tr = None
                    best_sc = -1e9
                    for prog, cand in sec_by_prog.items():
                        lo, hi = _HARD_PHYSICAL_RANGE.get(prog, (24, 100))
                        # 允许极少量边界弹性但惩罚越界
                        out_pen = 0.0
                        if n.pitch < lo:
                            out_pen = (lo - n.pitch) * 6.0
                        elif n.pitch > hi:
                            out_pen = (n.pitch - hi) * 6.0
                        # 检查该分部前后是否有紧邻连续音符（声部进行亲和力）
                        prox_bonus = 0.0
                        for pn in cand.notes:
                            if pn.start > n.end + 0.85:
                                break
                            if pn.end >= n.start - 0.85:
                                dp = abs(pn.pitch - n.pitch)
                                if dp <= 5 and (abs(n.start - pn.end) <= 0.65 or abs(pn.start - n.end) <= 0.65):
                                    prox_bonus = max(prox_bonus, 10.0 - dp)
                        sc = prox_bonus - abs(n.pitch - reg_centers.get(prog, 60.0)) * 0.45 - out_pen
                        if sc > best_sc:
                            best_sc = sc
                            best_tr = cand
                    if best_tr is not None:
                        dup = any(
                            pn.pitch == n.pitch and abs(pn.start - n.start) <= 0.10
                            for pn in best_tr.notes
                        )
                        if not dup:
                            best_tr.notes.append(n)
                ens_tr.notes = []
            for cand in sec_by_prog.values():
                cand.notes.sort(key=lambda x: (x.start, x.pitch))

        # 模态 B：流行/合奏弦乐占主导（string_ensemble >= 55%）-> 吸收偶发零星独奏碎片（<25% 且非主力）
        elif ens_idxs and section_idxs and bowed_total >= 120 and (ens_total / float(bowed_total)) >= 0.55:
            lead_ens = max((working[i] for i in ens_idxs), key=lambda t: len(t.notes))
            for si in section_idxs:
                sec_tr = working[si]
                if (len(sec_tr.notes) / float(bowed_total)) < 0.25:
                    for n in sec_tr.notes:
                        dup = any(
                            pn.pitch == n.pitch and abs(pn.start - n.start) <= 0.10
                            for pn in lead_ens.notes
                        )
                        if not dup:
                            lead_ens.notes.append(n)
                    sec_tr.notes = []
            lead_ens.notes.sort(key=lambda x: (x.start, x.pitch))

        # 模态 C：单主力独奏弦乐 + 极微碎片（无 ensemble 轨，且某独奏轨占 >=88%，其余碎片 <8% 且 <30 音，常见于流行弦乐垫音）
        elif (not ens_idxs) and len(section_idxs) >= 2 and bowed_total >= 120:
            sec_sorted = sorted(section_idxs, key=lambda i: len(working[i].notes), reverse=True)
            lead_sec = working[sec_sorted[0]]
            if (len(lead_sec.notes) / float(bowed_total)) >= 0.88:
                for si in sec_sorted[1:]:
                    sub_tr = working[si]
                    if len(sub_tr.notes) < 30 and (len(sub_tr.notes) / float(bowed_total)) < 0.08:
                        for n in sub_tr.notes:
                            dup = any(
                                pn.pitch == n.pitch and abs(pn.start - n.start) <= 0.10
                                for pn in lead_sec.notes
                            )
                            if not dup:
                                lead_sec.notes.append(n)
                        sub_tr.notes = []
                lead_sec.notes.sort(key=lambda x: (x.start, x.pitch))
                # 若该单轨承载了明显的复音和声（>=20% 双音并发），说明实为弦乐合奏垫音而非单把独奏
                if lead_sec.program in (40, 41) and len(lead_sec.notes) >= 120:
                    ev_p = sorted([(n.start, 1) for n in lead_sec.notes] + [(n.end, -1) for n in lead_sec.notes])
                    cur_c, p2 = 0, 0
                    for _, d in ev_p:
                        cur_c += d
                        if d > 0 and cur_c >= 2:
                            p2 += 1
                    if (p2 / float(len(lead_sec.notes))) >= 0.20:
                        lead_sec.program = 48
                        lead_sec.name = "string ensemble"

    # 阶段 2：Bass 单轨音色锁定（避免同一条贝斯线在 electric bass 与 acoustic bass 之间每 5 秒来回切轨）
    bass_indices = [
        i for i, tr in enumerate(working)
        if (not tr.is_drum) and tr.notes and tr.program in (32, 33) and (role == "bass" or tr.role == "bass")
    ]
    if len(bass_indices) >= 2:
        bass_indices.sort(key=lambda i: len(working[i].notes), reverse=True)
        lead_bass = working[bass_indices[0]]
        for bi in bass_indices[1:]:
            sub_bass = working[bi]
            if not sub_bass.notes:
                continue
            # 计算异音高同时发声比例：若 <25% 说明并非双贝斯对位，而是同一单音贝斯线的 5s 窗音色抖动
            poly_hits = 0
            for n in sub_bass.notes:
                if any(
                    (pn.end > n.start + 0.06 and pn.start < n.end - 0.06 and abs(pn.pitch - n.pitch) >= 2)
                    for pn in lead_bass.notes
                ):
                    poly_hits += 1
            if (poly_hits / float(len(sub_bass.notes))) < 0.25:
                for n in sub_bass.notes:
                    dup = any(
                        pn.pitch == n.pitch and abs(pn.start - n.start) <= 0.12
                        for pn in lead_bass.notes
                    )
                    if not dup:
                        lead_bass.notes.append(n)
                sub_bass.notes = []
        lead_bass.notes.sort(key=lambda x: (x.start, x.pitch))

    # 按同子家族分组处理（严格禁止把铜管混入木管或把弦乐混入管乐）
    fam_groups: Dict[str, List[int]] = {}
    for idx, tr in enumerate(working):
        if tr.is_drum or not tr.notes:
            continue
        fam = _SUBFAMILY_OF.get(tr.program)
        if fam and fam != "bass":
            fam_groups.setdefault(fam, []).append(idx)

    stem_total_notes = sum(len(tr.notes) for tr in working if not tr.is_drum)

    for fam, indices in fam_groups.items():
        if len(indices) <= 1:
            continue
        # 按音符数量降序排列：主力轨靠前，偶发闪现副轨靠后
        indices.sort(key=lambda i: len(working[i].notes), reverse=True)

        # 阶段 3A：跨 5.0s 切片边界同音长音缝合（将副轨在 5s 边界紧接主力轨的同音符缝回主力轨）
        for sec_pos in range(1, len(indices)):
            sec_idx = indices[sec_pos]
            sec_tr = working[sec_idx]
            if not sec_tr.notes:
                continue
            remain_sec: List[CanonicalNote] = []
            for n in sec_tr.notes:
                rem5 = n.start % 5.0
                near_boundary = rem5 <= 0.18 or (5.0 - rem5) <= 0.18
                stitched = False
                if near_boundary:
                    for pri_idx in indices[:sec_pos]:
                        pri_tr = working[pri_idx]
                        lo, hi = _COMFORT_RANGE.get(pri_tr.program, (21, 108))
                        if not (lo <= n.pitch <= hi):
                            continue
                        for pn in reversed(pri_tr.notes):
                            if pn.start > n.start + 0.05:
                                continue
                            if n.start - pn.end > 0.20:
                                break
                            if pn.pitch == n.pitch and -0.06 <= (n.start - pn.end) <= 0.16:
                                pn.end = max(pn.end, n.end)
                                stitched = True
                                break
                        if stitched:
                            break
                if not stitched:
                    remain_sec.append(n)
            sec_tr.notes = remain_sec

        # 阶段 3B：将副轨中孤立闪现的短/中乐句（<=28 音且 <=14.0s）无损粘合回同音区无碰撞且首尾相接的主力轨
        for sec_pos in range(len(indices) - 1, 0, -1):
            sec_idx = indices[sec_pos]
            sec_tr = working[sec_idx]
            if not sec_tr.notes:
                continue

            phrases: List[List[CanonicalNote]] = []
            for n in sec_tr.notes:
                if not phrases or (n.start - phrases[-1][-1].end) > phrase_gap_sec:
                    phrases.append([n])
                else:
                    phrases[-1].append(n)

            kept_notes: List[CanonicalNote] = []
            for ph in phrases:
                ph_start = ph[0].start
                ph_end = max(x.end for x in ph)
                ph_dur = ph_end - ph_start
                ph_pitches = [x.pitch for x in ph]
                ph_med = float(np.median(ph_pitches))

                moved = False
                if len(ph) <= 28 and ph_dur <= 14.0:
                    best_pri = None
                    best_score = -1e9
                    for pri_idx in indices[:sec_pos]:
                        pri_tr = working[pri_idx]
                        if len(pri_tr.notes) < max(20, len(sec_tr.notes)):
                            continue
                        lo, hi = _COMFORT_RANGE.get(pri_tr.program, (21, 108))
                        if min(ph_pitches) < lo - 2 or max(ph_pitches) > hi + 2:
                            continue
                        # 仅检查同音区邻域（±5 半音内）是否存在时间碰撞，允许跨八度复调和声并存
                        has_local_collision = any(
                            (pn.end > ph_start + 0.04 and pn.start < ph_end - 0.04 and abs(pn.pitch - ph_med) <= 5)
                            for pn in pri_tr.notes
                        )
                        if has_local_collision:
                            continue
                        prev_note = None
                        next_note = None
                        for pn in pri_tr.notes:
                            if pn.end <= ph_start + 0.08:
                                prev_note = pn
                            elif pn.start >= ph_end - 0.08 and next_note is None:
                                next_note = pn
                                break

                        link_hits = 0
                        pitch_prox = 0.0
                        if prev_note is not None and (ph_start - prev_note.end) <= handoff_gap_sec:
                            dp = abs(ph[0].pitch - prev_note.pitch)
                            if dp <= 9:
                                link_hits += 1
                                pitch_prox += (10 - dp)
                        if next_note is not None and (next_note.start - ph_end) <= handoff_gap_sec:
                            dp = abs(next_note.pitch - ph[-1].pitch)
                            if dp <= 9:
                                link_hits += 1
                                pitch_prox += (10 - dp)

                        if link_hits >= 1:
                            sc = link_hits * 12.0 + pitch_prox + float(np.log1p(len(pri_tr.notes)))
                            if sc > best_score:
                                best_score = sc
                                best_pri = pri_tr

                    if best_pri is not None:
                        best_pri.notes.extend(ph)
                        best_pri.notes.sort(key=lambda x: (x.start, x.pitch))
                        moved = True

                if not moved:
                    kept_notes.extend(ph)
            sec_tr.notes = kept_notes

        # 阶段 4：同子家族（木管/铜管）微碎片轨与严重 5 秒窗闪现抖动轨收敛（仅作用于规模 >=150 音的真实多轨分干）
        if fam in ("woodwind", "brass") and stem_total_notes >= 150:
            indices.sort(key=lambda i: len(working[i].notes), reverse=True)
            for sec_pos in range(len(indices) - 1, 0, -1):
                sec_idx = indices[sec_pos]
                sec_tr = working[sec_idx]
                if not sec_tr.notes:
                    continue
                n_cnt = len(sec_tr.notes)
                share = n_cnt / float(max(1, stem_total_notes))
                n_wins, n_islands, max_run = _count_5s_islands(sec_tr.notes)
                mean_run = n_wins / float(max(1, n_islands))

                is_micro_frag = n_cnt < 55 and share < 0.065
                is_jitter_frag = (
                    n_cnt < 130
                    and share < 0.14
                    and n_islands >= 3
                    and mean_run <= 2.4
                    and max_run <= 4
                )
                if not (is_micro_frag or is_jitter_frag) or _recurring_lines(sec_tr.notes):
                    continue

                # 仅将可被同子家族主力轨物理容纳的音符归并过去（若像大管极低音超出高木管音域则保留，绝不硬塞越界音）
                leftover: List[CanonicalNote] = []
                for n in sec_tr.notes:
                    best_pri = None
                    best_sc = -1e9
                    for pri_idx in indices[:sec_pos]:
                        pri_tr = working[pri_idx]
                        if not pri_tr.notes:
                            continue
                        lo, hi = _HARD_PHYSICAL_RANGE.get(pri_tr.program, (21, 108))
                        if not (lo <= n.pitch <= hi):
                            continue
                        c_lo, c_hi = _COMFORT_RANGE.get(pri_tr.program, (lo, hi))
                        center = 0.5 * (c_lo + c_hi)
                        sc = float(np.log1p(len(pri_tr.notes))) * 3.0 - abs(n.pitch - center) * 0.25
                        if sc > best_sc:
                            best_sc = sc
                            best_pri = pri_tr
                    if best_pri is not None:
                        dup = any(
                            pn.pitch == n.pitch and abs(pn.start - n.start) <= 0.12
                            for pn in best_pri.notes
                        )
                        if not dup:
                            best_pri.notes.append(n)
                    else:
                        leftover.append(n)
                # 若绝大部分音符已被成功吸收且剩余不足 12 音，直接清理残渣防止空壳碎轨
                if len(leftover) < 12 and len(leftover) < n_cnt:
                    sec_tr.notes = []
                else:
                    sec_tr.notes = leftover
            for idx in indices:
                if working[idx].notes:
                    working[idx].notes.sort(key=lambda x: (x.start, x.pitch))

    return [sanitize_track_notes(tr) for tr in working if tr.notes]


def estimate_harmonic_velocities_grouped(
    tracks: Sequence[CanonicalTrack],
    waveform: np.ndarray,
    sr: int,
    *,
    min_vel_bounds: Tuple[int, int] = (42, 56),
    max_vel: int = 114,
    poly_gamma: float = 0.30,
    local_blend: float = 0.38,
    force: bool = False,
) -> List[CanonicalTrack]:
    """同一分轨下多条子乐器轨道共享统一 STFT 与等响 dB 标尺的双尺度协同力度恢复。

    关键物理校准：
    1. 采用 2.8 dB/octave 的乐器 1/f 频谱等响倾斜补偿，彻底防止低音提琴/大提琴因低频物理振幅天生偏大
       而将高音区主旋律小提琴/长笛压成蚊子声；
    2. 双尺度融合（62% 全局分轨宏观动态 + 38% 单声部局部起伏）：既保留全曲 pp -> ff 高潮不削峰，
       又保障高音旋律声部在密集伴奏下清晰明亮。
    """
    if not tracks or waveform.size == 0 or sr <= 0:
        return list(tracks)

    target_indices = [
        idx
        for idx, tr in enumerate(tracks)
        if tr.notes and not tr.is_drum and (force or not tr.has_native_velocity)
    ]
    if not target_indices:
        return list(tracks)

    wave = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
    wave = np.asarray(wave, dtype=np.float32)
    if float(np.max(np.abs(wave))) < 1e-6:
        return list(tracks)

    # 1. 测量该分轨活跃演奏帧的真实物理动态跨度 (dB)，经 MIDI RP-012 平方响度公式推导自适应弱音底线
    hop_rms = max(1, int(round(sr * 0.10)))
    win_rms = max(hop_rms * 2, int(round(sr * 0.20)))
    if len(wave) >= win_rms:
        sq = wave.astype(np.float32) ** 2
        csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
        starts_r = np.arange(0, len(wave) - win_rms + 1, hop_rms)
        rms_fr = np.sqrt(np.maximum(0.0, (csum[starts_r + win_rms] - csum[starts_r]) / float(win_rms)))
        db_fr = 20.0 * np.log10(rms_fr + 1e-6)
        pk_db = float(np.percentile(db_fr, 98)) if db_fr.size else -12.0
        act_db = db_fr[db_fr > (pk_db - 30.0)]
        orig_span_db = float(np.percentile(act_db, 95) - np.percentile(act_db, 10)) if act_db.size >= 8 else 15.0
    else:
        orig_span_db = 15.0

    eff_span_db = float(np.clip(orig_span_db * 1.15, 11.5, 19.5))
    adapt_min_vel = int(round(max_vel * (10.0 ** (-eff_span_db / 40.0))))
    adapt_min_vel = int(np.clip(adapt_min_vel, min_vel_bounds[0], min_vel_bounds[1]))

    # 2. 全分轨共享一次高分辨率 STFT（长音频自动走 CUDA GPU）
    n_fft = 4096 if sr >= 16000 else 2048
    hop = max(128, int(round(sr * 0.012)))
    freqs, times, mag = _compute_stft_mag_fast(wave, sr, n_fft, hop)
    if mag.size == 0 or times.size == 0:
        return list(tracks)

    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr) / float(n_fft)
    nyquist = 0.5 * float(sr)
    n_bins, n_frames = mag.shape
    harmonic_weights = (1.0, 0.58, 0.36, 0.24)

    # 3. 汇总全分轨所有子乐器音符的时间表，计算跨声部同瞬并发复音数 K_eff
    all_notes_meta: List[Tuple[float, float, int, int]] = []
    for idx in target_indices:
        for n_i, n in enumerate(tracks[idx].notes):
            all_notes_meta.append((float(n.start), float(n.end), idx, n_i))
    all_notes_meta.sort(key=lambda x: x[0])
    all_starts = np.array([x[0] for x in all_notes_meta], dtype=np.float64)
    all_ends = np.array([x[1] for x in all_notes_meta], dtype=np.float64)

    per_track_scores: Dict[int, np.ndarray] = {}
    all_scores_concat: List[np.ndarray] = []

    for idx in target_indices:
        tr = tracks[idx]
        scores = np.empty(len(tr.notes), dtype=np.float64)
        for n_i, n in enumerate(tr.notes):
            t0 = max(0.0, float(n.start))
            t1 = min(float(n.end), t0 + 0.075)
            f0_idx = max(0, min(n_frames - 1, int(np.searchsorted(times, t0))))
            f1_idx = max(f0_idx + 1, min(n_frames, int(np.searchsorted(times, t1)) + 1))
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
                b_lo = max(0, b_center - 1)
                b_hi = min(n_bins, b_center + 2)
                energy += h_weight * float(np.max(spec_slice[b_lo:b_hi]))
                w_sum += h_weight
            if w_sum > 0.0:
                energy /= w_sum

            w_lo = int(np.searchsorted(all_starts, max(0.0, t0 - 2.5), side="left"))
            w_hi = int(np.searchsorted(all_starts, t0 + 0.04, side="right"))
            if w_hi > w_lo:
                active_mask = all_ends[w_lo:w_hi] > (t0 + 0.015)
                k_eff = max(1.0, float(np.sum(active_mask)))
            else:
                k_eff = 1.0

            # 2.8 dB/oct 的 1/f 频谱等响倾斜补偿：消除低音提琴/大提琴对小提琴/长笛高音主旋律的物理幅度碾压
            register_tilt_db = float(np.clip((float(n.pitch) - 60.0) / 12.0 * 2.8, -3.5, 8.5))
            poly_comp_db = poly_gamma * 10.0 * np.log10(min(k_eff, 10.0))
            scores[n_i] = 20.0 * np.log10(energy + 1e-7) + register_tilt_db - poly_comp_db

        per_track_scores[idx] = scores
        all_scores_concat.append(scores)

    # 4. 全局等响宏观动态 + 单声部局部动态双尺度融合（兼顾跨声部真实主次与旋律清晰度）
    merged_db = np.concatenate(all_scores_concat) if all_scores_concat else np.array([], dtype=np.float64)
    if merged_db.size <= 1:
        return list(tracks)

    p_lo = float(np.percentile(merged_db, 5))
    p_hi = float(np.percentile(merged_db, 98))
    span = max(max(18.0, orig_span_db), p_hi - p_lo)
    center = 0.5 * (p_lo + p_hi)
    lo_bound = center - 0.5 * span
    lb = float(np.clip(local_blend, 0.0, 0.6))

    out_tracks: List[CanonicalTrack] = list(tracks)
    for idx in target_indices:
        tr = tracks[idx]
        scores = per_track_scores[idx]
        norm_g = np.clip((scores - lo_bound) / span, 0.0, 1.0)
        v_global = adapt_min_vel + np.power(norm_g, 0.90) * (max_vel - adapt_min_vel)

        if scores.size >= 8 and lb > 0.0 and len(target_indices) > 1:
            # 仅对有足够活跃音符的主声部融合局部起伏，避免极弱 2~5 音副轨借局部映射反弹虚高
            v_local = _map_db_to_velocity(
                scores, min_vel=adapt_min_vel, max_vel=max_vel, min_span_db=max(20.0, orig_span_db)
            ).astype(np.float64)
            # 若该声部在全局里本身明显偏弱（比全局高潮低 > 14 dB），降低局部融合权重防喧宾夺主
            tr_p90 = float(np.percentile(scores, 90))
            eff_lb = lb if (p_hi - tr_p90) <= 12.0 else lb * 0.25
            v_fused = (1.0 - eff_lb) * v_global + eff_lb * v_local
        else:
            v_fused = v_global

        vels = np.clip(np.round(v_fused), 32, 122).astype(np.int32)
        if tr.role in VOCAL_ROLES and len(tracks) == 1:
            vels = balance_vocal_velocities(tr.notes, vels, mag, times, df)
        elif (
            tr.role == "bass" and len(tracks) == 1 and 32 <= tr.program <= 39
            and not tr.has_native_velocity and not tr.control_changes and not tr.pitch_bends
        ):
            vels = match_bass_dynamics(tr.notes, vels, wave, sr, max_vel)
        new_notes = [
            CanonicalNote(pitch=n.pitch, start=n.start, end=n.end, velocity=int(v))
            for n, v in zip(tr.notes, vels)
        ]
        out_tracks[idx] = CanonicalTrack(
            name=tr.name,
            program=tr.program,
            is_drum=False,
            notes=new_notes,
            control_changes=list(tr.control_changes),
            has_native_velocity=tr.has_native_velocity,
            source_engine=tr.source_engine,
            role=tr.role,
            default_muted=tr.default_muted,
            aux_reason=tr.aux_reason,
        )
    return out_tracks


# ==================== 跨分轨物理响度均衡与方案 A 智能轨管 ====================

# 来自 Synth_Misc 残余轨时，非电子曲风下常表现为混响/铺底碎音的 GM 音色集合（默认静音、一键可开）
_RESIDUAL_SYNTH_AUX_PROGRAMS = frozenset(
    list(range(16, 24))  # Organ 风琴族
    + [50, 51, 55]  # Synth Strings 1/2, Orchestra Hit
    + list(range(80, 96))  # Synth Lead / Synth Pad 全家族
)

# 纯交响编制下常作为铜/木管泛音误拆的萨克斯 GM 家族
_SAX_PROGRAMS = frozenset({64, 65, 66, 67})
ORCHESTRAL_WIND_PROGRAMS = frozenset({56, 57, 58, 60, 61, 68, 69, 70, 71, 72, 73})
ORCHESTRAL_STRING_PROGRAMS = frozenset({40, 41, 42, 43, 45, 48, 49})

# 跨主流 GM SoundFont (MuseScore General SF3 & GeneralUser GS SF2) 实测标定的温和固有响度补偿系数：
# 用于弥合不同 GM 采样间天然存在的 6~13 dB 响度鸿沟（如长号/大号/双簧管/独奏大提琴远响于弦乐合奏/钢琴/合唱），
# 只补偿部分固有偏移量。不同音源的采样响度仍有差异。
_GM_INTRINSIC_LOUDNESS_TRIM: Dict[int, float] = {
    0: 1.04,  # Acoustic Grand Piano（较柔和，微托）
    32: 0.88,  # Acoustic Bass（低音采样偏响）
    33: 0.88,  # Electric Bass
    42: 0.90,  # Solo Cello（在 SF3/SF2 中比小提琴与弦乐合奏响 +5~6 dB）
    46: 1.08,  # Orchestral Harp（拨弦较轻，清晰托起）
    47: 1.10,  # Timpani（交响定音鼓，清晰托起）
    48: 1.07,  # String Ensemble 1（交响弦乐群主体）
    49: 1.07,  # String Ensemble 2
    52: 1.10,  # Choir Aahs（交响大合唱，在 SF3 中天生偏轻 -3.5 dB）
    56: 0.88,  # Trumpet（穿透力极强）
    57: 0.80,  # Trombone（SF3 中实测 -25.3 dBFS，天生高出弦乐 +10 dB）
    58: 0.82,  # Tuba（SF3 中实测 -26.4 dBFS）
    61: 0.80,  # 铜管合奏
    60: 0.88,  # French Horn（偏响 +5.7 dB）
    68: 0.84,  # Oboe（尖锐偏响 +7.8 dB）
    70: 0.86,  # Bassoon（偏响 +6.0 dB）
    71: 0.88,  # Clarinet
    72: 0.80,  # Piccolo
    73: 0.84,  # Flute（SF2/SF3 均偏响 +6~9 dB）
}


def _measure_audio_stem_stats(audio_path: Path) -> Optional[Tuple[float, float]]:
    """快速测量音频分轨的听感加权活跃高潮电平 (P98 0.5s RMS dB) 与全频均方能量。

    采用约 120 Hz 二阶高通近似 ITU-R BS.1770 K-weighting 低频滚降，
    避免纯 Sub-bass / 低频轰鸣因物理声压偏高而错误压低小提琴、人声、钢琴等中高频主角。
    """
    if not audio_path.is_file():
        return None
    try:
        import soundfile as sf
        from scipy.signal import butter, sosfilt

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            return None
        mono = data.mean(axis=1)
        mean_sq = float(np.mean(mono * mono))

        # 听感低频滚降（仅当采样率足够且音频长度 > 64 采样点时生效）
        if sr >= 4000 and mono.size > 64:
            sos = butter(2, 120.0 / (0.5 * float(sr)), btype="highpass", output="sos")
            perc_mono = sosfilt(sos, mono).astype(np.float32)
        else:
            perc_mono = mono

        win = max(1, int(round(0.5 * sr)))
        n_fr = len(perc_mono) // win
        if n_fr >= 2:
            frames = perc_mono[: n_fr * win].reshape(n_fr, win)
            fr_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            p98_db = float(20.0 * np.log10(max(float(np.percentile(fr_rms, 98)), 1e-9)))
        else:
            p98_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(perc_mono * perc_mono))), 1e-9)))
        return p98_db, mean_sq
    except Exception:
        return None


def suppress_residual_stem_bleed_notes(
    tracks: Sequence[CanonicalTrack],
    *,
    stem_audio_paths: Optional[Dict[str, str | Path]] = None,
    role_energy_share: Optional[Dict[str, float]] = None,
    onset_tol_sec: float = 0.12,
) -> List[CanonicalTrack]:
    """跨分轨残余串音音符级去重（解决 Synth_Misc 残留管乐/弦乐被二次转谱回混导致杂乱）。

    设计原则（严格保真真实钢片琴/竖琴/合成器，零误伤纯电子曲）：
    1. 仅在存在专用核心分轨（Strings/Wind/Piano/Guitar/Bass/Vocals）且 Synth_Misc 为残余桶
       （全曲能量占比 < 28%）时启用；纯电子舞曲/Synthwave（Synth_Misc 为主角）完全不动；
    2. 逐 0.25s 帧比对核心分轨群与 Synth_Misc 的局部物理声学 RMS：
       - 若 Synth_Misc 音符与已提取核心轨同音高重合（起音 ±120ms 或落在其持续时值内）且该时刻核心轨
         声学响度占优（`core_rms >= 1.10 * misc_rms`），判定为分离残余二次重复识别并剔除；
       - 若高潮全奏时刻 Synth_Misc 物理能量落后核心轨 >= 11 dB（`core_rms >= 3.6 * misc_rms`）且音符
         力度微弱（`vel < 66`），判定为混响汤底鬼音并剔除；
    3. 如《交响测试三》前奏 0–35s 的真实钢片琴/竖琴（独立音高 + 局部 `misc_rms` 接近甚至超过 `wind_rms`）
       将被 100% 完整保留！
    """
    core_roles = {"strings", "wind", "piano", "guitar", "bass", "vocals", "lead_vocals", "backing_vocals"}
    has_core = any((not tr.is_drum) and (not tr.default_muted) and tr.role in core_roles and tr.notes for tr in tracks)
    has_misc = any((not tr.is_drum) and tr.role in ("synth_misc", "other") and tr.notes for tr in tracks)
    if not (has_core and has_misc):
        return list(tracks)

    if role_energy_share:
        s_share = role_energy_share.get("synth_misc", role_energy_share.get("other", None))
        if s_share is not None and s_share >= 0.28:
            return list(tracks)

    # 1. 构建核心专用分轨的音高区间索引（仅纳入未静音发声轨）
    core_by_pitch: Dict[int, List[Tuple[float, float]]] = {}
    for tr in tracks:
        if tr.is_drum or tr.default_muted or tr.role not in core_roles:
            continue
        anchors = vocal_bleed_anchors(tr.notes) if tr.role == "vocals" else tr.notes
        for n in anchors:
            core_by_pitch.setdefault(int(n.pitch), []).append((float(n.start), float(n.end)))
    for ivs in core_by_pitch.values():
        ivs.sort()

    # 2. 按 0.25s 帧构建核心分轨群 vs Synth_Misc 局部 RMS 包络比值
    hop_sec = 0.25
    core_rms_env: Optional[np.ndarray] = None
    misc_rms_env: Optional[np.ndarray] = None
    if stem_audio_paths:
        try:
            import soundfile as sf

            misc_path = stem_audio_paths.get("synth_misc") or stem_audio_paths.get("other")
            if misc_path and Path(misc_path).is_file():
                m_sig, sr_m = sf.read(str(misc_path), dtype="float32", always_2d=True)
                mm = m_sig.mean(axis=1)
                win_m = max(1, int(round(hop_sec * sr_m)))
                nf_m = len(mm) // win_m
                if nf_m >= 4:
                    misc_rms_env = np.sqrt(np.mean(mm[: nf_m * win_m].reshape(nf_m, win_m) ** 2, axis=1) + 1e-12)
                    core_pow_acc = np.zeros(nf_m, dtype=np.float64)
                    loaded_core = 0
                    for rk in core_roles:
                        cp = stem_audio_paths.get(rk)
                        if not cp or not Path(cp).is_file():
                            continue
                        c_sig, sr_c = sf.read(str(cp), dtype="float32", always_2d=True)
                        cm = c_sig.mean(axis=1)
                        win_c = max(1, int(round(hop_sec * sr_c)))
                        nf_c = min(nf_m, len(cm) // win_c)
                        if nf_c >= 4:
                            core_pow_acc[:nf_c] += np.mean(cm[: nf_c * win_c].reshape(nf_c, win_c) ** 2, axis=1)
                            loaded_core += 1
                    if loaded_core > 0:
                        core_rms_env = np.sqrt(core_pow_acc + 1e-12)
        except Exception:
            core_rms_env = None
            misc_rms_env = None

    has_env = core_rms_env is not None and misc_rms_env is not None
    n_env = len(misc_rms_env) if has_env else 0

    out: List[CanonicalTrack] = []
    for tr in tracks:
        # 仅净化开启发声的 Synth_Misc 轨（保留定音鼓 47 打击乐特性；已默认静音的辅助轨遵循方案 A 零丢音承诺）
        if tr.is_drum or tr.default_muted or tr.role not in ("synth_misc", "other") or tr.program == 47 or not tr.notes:
            out.append(tr)
            continue

        kept: List[CanonicalNote] = []
        for n in tr.notes:
            ratio = 2.0
            if has_env and n_env > 0:
                fi = max(0, min(n_env - 1, int(n.start / hop_sec)))
                ratio = float(core_rms_env[fi] / (misc_rms_env[fi] + 1e-9))

            # 规则 B：高潮期残余轨落后核心乐团 >= 11 dB 的微弱混响汤底鬼音直接清除
            if has_env and ratio >= 3.6 and n.velocity < 66:
                continue

            # 规则 A：核心专轨已提取的同音高二次重复识别（仅当核心轨在该时刻声学占优时移除）
            cands = core_by_pitch.get(int(n.pitch))
            if cands and ratio >= 1.10:
                is_dup = False
                for cs, ce in cands:
                    if cs > n.start + onset_tol_sec:
                        break
                    if abs(cs - n.start) <= onset_tol_sec or (cs - 0.06 <= n.start <= ce + 0.06):
                        is_dup = True
                        break
                if is_dup:
                    continue

            kept.append(n)

        if kept:
            clean_tr = CanonicalTrack(
                name=tr.name,
                program=tr.program,
                is_drum=tr.is_drum,
                notes=kept,
                control_changes=list(tr.control_changes),
                has_native_velocity=tr.has_native_velocity,
                source_engine=tr.source_engine,
                role=tr.role,
                default_muted=tr.default_muted,
                aux_reason=tr.aux_reason,
            )
            out.append(clean_tr)
    return out


def assign_section_programs(tracks: Sequence[CanonicalTrack]) -> None:
    """仅在总谱的工作副本里设置合奏音色，独立分轨保留原演奏法。"""
    string_sections = sum(
        1 for tr in tracks if tr.role == "strings" and len(tr.notes) >= 80
    )
    for tr in tracks:
        if tr.is_drum or len(tr.notes) < 200 or tr.default_muted:
            continue
        strings = tr.program in (40, 41, 42) and tr.role == "strings"
        # 复音不能区分圆号和铜管合奏，保留管乐原本的音色。
        if not strings:
            continue
        events = [(n.start, 1) for n in tr.notes] + [(n.end, -1) for n in tr.notes]
        active = doubles = chords = 0
        for _, change in sorted(events):
            active += change
            if change > 0:
                doubles += active >= 2
                chords += active >= 3
        count = len(tr.notes)
        if string_sections >= 3 and (
            chords / count >= 0.25 or
            (tr.program == 40 and (chords / count >= 0.08 or doubles / count >= 0.22))
        ):
            tr.program = 48


def _drum_attack_count(tracks: Sequence[CanonicalTrack]) -> int:
    """同一击叠加不同鼓件时只计一次节奏密度，避免影响低音声部判断。"""
    previous = -1.0
    count = 0
    for t in sorted(n.start for tr in tracks if tr.is_drum and not tr.default_muted for n in tr.notes):
        if t - previous > 0.035:
            previous = t
            count += 1
    return count


def _prominent_electric_bass(
    tracks: Sequence[CanonicalTrack], stats: Mapping[str, Tuple[float, float]],
) -> Optional[CanonicalTrack]:
    """识别人声和低音能量都不弱于鼓组的电贝斯专轨。"""
    if not {"bass", "vocals", "drums"} <= stats.keys():
        return None
    bass_power, vocal_power, drum_power = (stats[r][1] for r in ("bass", "vocals", "drums"))
    if not (bass_power >= drum_power > 1e-10 and vocal_power >= drum_power):
        return None
    active = [t for t in tracks if not t.default_muted and len(t.notes) >= 64]
    parts = [t for t in active if t.role == "bass" and not t.is_drum]
    if len(parts) != 1 or not any(t.role == "vocals" for t in active):
        return None
    bass = parts[0]
    if bass.program != 33 or bass.control_changes or bass.pitch_bends:
        return None
    # 跳过高音串入的假贝斯，以及只有零散鼓声或两轨先后独奏的片段。
    low = {int(n.start) for n in bass.notes if n.pitch < 45}
    beats = {int(n.start) for t in active if t.role == "drums" and t.is_drum for n in t.notes}
    return bass if len(low & beats) >= 16 else None


def _mute_silent_kit(tracks: Sequence[CanonicalTrack], path: Path, drum_power: float, mix_power: float) -> None:
    """分离底噪也能触发鼓模型。只在总谱标记静音，保留可独听的原始击打。"""
    # 整轨均方根低于 -70 dBFS，且比原曲低至少 50 dB。独立鼓谱不处理。
    limit = min(1e-7, mix_power * 1e-5)
    if not np.isfinite(mix_power) or not 0 <= drum_power < limit:
        return
    active = [t for t in tracks if t.notes and not t.default_muted]
    drums = [t for t in active if t.role == "drums" or t.is_drum]
    if len(drums) != 1 or len(active) < 2:
        return
    kit = drums[0]
    if not kit.is_drum or kit.role != "drums" or kit.control_changes or kit.pitch_bends:
        return

    # 仅对极弱候选核对全部声道，避免漏掉反相、单侧或只出现一次的真实鼓击。
    import soundfile as sf

    try:
        with sf.SoundFile(path) as audio:
            if audio.frames <= max(n.start for n in kit.notes) * audio.samplerate:
                return
            energy = np.zeros(audio.channels)
            for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
                peak = np.max(np.abs(block))
                if not np.isfinite(peak) or peak >= .002:
                    return
                energy += np.sum(block * block, axis=0, dtype=np.float64)
                if np.max(energy) >= limit * audio.frames:
                    return
    except (OSError, sf.SoundFileError):
        return
    kit.default_muted = True
    kit.aux_reason = "鼓组分轨全程接近无声，疑似分离残留。可取消静音复核。"


def _balance_vocal_and_kit(tracks: Sequence[CanonicalTrack], stats: Mapping[str, Tuple[float, float]]) -> None:
    """仅调整生成总谱中的通道音量，保留逐音力度与分轨原件。"""
    if "vocals" not in stats or "drums" not in stats:
        return
    active = [t for t in tracks if t.notes and not t.default_muted]
    voices = [t for t in active if t.role in VOCAL_ROLES]
    kits = [t for t in active if t.role == "drums" and t.is_drum]
    if len(voices) != 1 or len(kits) != 1 or len(active) < 3:
        return
    voice, kit = voices[0], kits[0]
    if voice.role != "vocals" or voice.is_drum or voice.control_changes or kit.control_changes:
        return
    # 排除人声残留、零星打击乐，以及只在不同段落独立演奏的两轨。
    if len(voice.notes) < 64 or len(kit.notes) < 64:
        return
    sung = {int(n.start) for n in voice.notes}
    beats = {int(n.start) for n in kit.notes if n.pitch in (35, 36, 38, 40, 42, 44, 46, 51)}
    if len(sung & beats) < 16:
        return

    vocal_peak, vocal_power = stats["vocals"]
    drum_peak, drum_power = stats["drums"]
    if not np.isfinite([vocal_peak, vocal_power, drum_peak, drum_power]).all():
        return
    if min(vocal_peak, drum_peak) < -52 or min(vocal_power, drum_power) <= 1e-10:
        return
    # 只有人声在活跃高潮和全曲均方能量上都领先才让鼓退后。
    # 两轨分摊差值，单轨最多 2.5 dB。低频底鼓占优时按全频证据收窄调整。
    gain = min(2.5, (vocal_peak - drum_peak) / 2, 10 * np.log10(vocal_power / drum_power))
    if gain < .5:
        return
    for track, delta in ((voice, gain), (kit, -gain)):
        # 常规 GM 通道音量默认 100，幅度近似与控制值的平方成正比。
        track.control_changes.append(CanonicalCC(7, round(100 * 10 ** (delta / 40)), 0.0))


def apply_multistem_mix_intelligence(
    tracks: Sequence[CanonicalTrack],
    *,
    stem_audio_paths: Optional[Mapping[str, Path]] = None,
    mix_audio_path: Optional[Path] = None,
    prune_fragments: bool = True,
    auto_mute_aux: bool = True,
    balance_velocities: bool = True,
    prepared_stems: bool = False,
    palette: Palette = Palette(),
) -> List[CanonicalTrack]:
    """多轨总谱智能混音平衡与方案 A 轨管（纯函数，保留真实高潮不削峰，兼顾通用曲风）。

    三大核心机制：
    1. 智能碎轨降噪：仅在大型多轨总谱（>=4 轨且 >=300 音符）中剔除极稀疏噪声碎片（<18 音且占比 <0.35%），
       绝不误伤短曲、独奏或主唱/钢琴/鼓组核心轨；
    2. 跨分轨原曲物理响度锚定：按各分轨活跃高潮电平（P98 dB）缩放力度。
       自动配器的自产总谱还按人声和鼓组的全曲能量与峰值差设置起始通道音量；
    3. 方案 A 残余辅助轨智能默认静音（零信息损失）：
       - 仅当 Synth_Misc 为低占比残余轨（音频能量占比 <22%）时，将其中的合成器/风琴铺底默认标为静音，
         同时保留交响竖琴、定音鼓等高价值原声轨开启；若是电子/Synthwave 主导曲（占比 >=22%），则全部开启；
       - 极弱串音分轨（能量占比 <1.8% 且低于主干 -11 dB 的非主唱/钢琴轨）默认标为静音；
       - 自动配器下，鼓分轨各声道全程接近无声且远低于原曲时，保留击打并默认静音；
       - 纯交响编制（存在弓弦+管弦木铜管主奏）下的低占比萨克斯泛音副轨默认标为静音；
       - 任何情况均保证至少保留核心主奏轨发声，且所有静音轨保留完整音符供编辑器一键开启。
    """
    working: List[CanonicalTrack] = [
        CanonicalTrack(
            name=tr.name,
            program=int(tr.program),
            is_drum=bool(tr.is_drum),
            notes=[CanonicalNote(n.pitch, n.start, n.end, n.velocity) for n in tr.notes],
            control_changes=[CanonicalCC(c.number, c.value, c.time) for c in tr.control_changes],
            has_native_velocity=tr.has_native_velocity,
            source_engine=tr.source_engine,
            role=(tr.role or "other").lower(),
            pitch_bends=list(tr.pitch_bends),
            default_muted=bool(tr.default_muted),
            aux_reason=str(tr.aux_reason or ""),
        )
        for tr in tracks
        if tr.notes
    ]
    if not working:
        return []

    # 新分轨已在估算力度前完成声部整理。仅在导入未整理的单轨时补做一次。
    if not prepared_stems and len(working) >= 2:
        role_order: List[str] = []
        role_buckets: Dict[str, List[CanonicalTrack]] = {}
        for tr in working:
            rk = tr.role or "other"
            if rk not in role_buckets:
                role_order.append(rk)
                role_buckets[rk] = []
            role_buckets[rk].append(tr)
        consolidated_all: List[CanonicalTrack] = []
        for rk in role_order:
            bucket = role_buckets[rk]
            if rk in ("strings", "wind", "bass", "synth_misc") and not any(t.pitch_bends for t in bucket):
                bucket = consolidate_voice_leading_hops(bucket, stem_role=rk)
            consolidated_all.extend(bucket)
        if consolidated_all:
            working = consolidated_all

    # 1. 测量可用真实分轨 WAV 的高潮电平 (P98 dB) 与能量占比
    role_stats: Dict[str, Tuple[float, float]] = {}
    drum_path = None
    if stem_audio_paths:
        for role_key, path_val in stem_audio_paths.items():
            if path_val is None:
                continue
            st = _measure_audio_stem_stats(Path(path_val))
            if st is not None:
                role = str(role_key).lower()
                role_stats[role] = st
                if role == "drums":
                    drum_path = Path(path_val)

    mix_stats = _measure_audio_stem_stats(Path(mix_audio_path)) if mix_audio_path else None
    total_mean_sq = (
        mix_stats[1]
        if (mix_stats is not None and mix_stats[1] > 1e-10)
        else sum(v[1] for v in role_stats.values())
    )
    role_energy_share: Dict[str, float] = {}
    if total_mean_sq > 1e-10:
        for rk, (_, msq) in role_stats.items():
            role_energy_share[rk] = msq / total_mean_sq

    # 取非鼓乐器中的最高活跃高潮电平作为 0 dB 主角参考锚点（确保主角轨永不削峰）
    melodic_p98s = [
        p98 for rk, (p98, _) in role_stats.items() if rk != "drums" and p98 > -52.0
    ]
    lead_p98 = max(melodic_p98s) if melodic_p98s else None
    mix_p98 = mix_stats[0] if mix_stats is not None else lead_p98

    # 1.5 测量 Wind 相对 Strings 的独立占优时长（秒）：
    # - wind_indep_sec：中强独立领先（>1.15×Strings 且 >Mix-14dB），识别交响管乐与常规管乐 Solo；
    # - wind_pure_lead_sec：极纯净独立管乐段落（>10×Strings 即 +20dB 且 >Mix-18dB），精准放行流行/放克中
    #   仅占全曲 <1% 总能量但在独立小节里干脆响亮的短铜管齐奏（Brass Stab），同时彻底拦截弦乐串音！
    wind_indep_sec: Optional[float] = None
    wind_pure_lead_sec: Optional[float] = None
    if stem_audio_paths and "wind" in stem_audio_paths and "strings" in stem_audio_paths:
        try:
            import soundfile as sf

            w_p = Path(stem_audio_paths["wind"])
            s_p = Path(stem_audio_paths["strings"])
            if w_p.is_file() and s_p.is_file():
                w_sig, sr_w = sf.read(str(w_p), dtype="float32", always_2d=True)
                s_sig, sr_s = sf.read(str(s_p), dtype="float32", always_2d=True)
                if sr_w == sr_s and sr_w > 0:
                    wm = w_sig.mean(axis=1)
                    sm = s_sig.mean(axis=1)
                    win = max(1, int(round(0.5 * sr_w)))
                    nf = min(len(wm), len(sm)) // win
                    if nf >= 4:
                        w_fr = np.sqrt(np.mean(wm[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
                        s_fr = np.sqrt(np.mean(sm[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
                        w_db_fr = 20.0 * np.log10(w_fr + 1e-9)
                        ref_top = mix_p98 if mix_p98 is not None else (lead_p98 if lead_p98 is not None else -18.0)
                        wind_indep_sec = float(np.sum((w_fr > s_fr * 1.15) & (w_db_fr > ref_top - 14.0)) * 0.5)
                        wind_pure_lead_sec = float(np.sum((w_fr > s_fr * 10.0) & (w_db_fr > ref_top - 18.0)) * 0.5)
        except Exception:
            wind_indep_sec = None
            wind_pure_lead_sec = None

    # 2. 智能碎轨降噪（仅作用于多轨总谱，严防误删短曲或核心乐器）
    total_notes_all = sum(len(t.notes) for t in working)
    protected_roles = {"vocals", "lead_vocals", "piano", "drums"}
    if prune_fragments and len(working) >= 4 and total_notes_all >= 300:
        kept: List[CanonicalTrack] = []
        for tr in working:
            n_cnt = len(tr.notes)
            share = n_cnt / float(max(1, total_notes_all))
            is_tiny_frag = (
                tr.role not in protected_roles
                and not tr.is_drum
                and n_cnt < 18
                and share < 0.0035
            )
            if is_tiny_frag:
                continue
            kept.append(tr)
        if kept:
            working = kept

    # 独奏采样同时承担多条声部会放大尖峰。依据实际复音比例选择合奏音色。
    assign_section_programs(working)

    # 3. 跨分轨原曲物理响度锚定 + GM 固有响度均衡（主角 scale=1.0 绝不削峰，次要轨温和自然退让）
    auto_mix = prepared_stems and balance_velocities and palette.mode == "auto"
    if balance_velocities and len(working) >= 2:
        bass = _prominent_electric_bass(working, role_stats) if auto_mix else None
        # 两套常用音源里的强起音铜管会盖住弓弦。仅在弦乐成段出现时追加小幅补偿。
        orchestral = any(t.role == "strings" and not t.default_muted and
                         t.program in ORCHESTRAL_STRING_PROGRAMS and len(t.notes) >= 60 for t in working)
        for tr in working:
            if tr.is_drum:
                continue
            scale = 1.0
            if lead_p98 is not None:
                st = role_stats.get(tr.role)
                if st is not None:
                    stem_p98, _ = st
                    delta_db = min(0.0, stem_p98 - lead_p98)
                    # 温和指数 gamma=0.55、下限 0.62：避免前奏与次要旋律轨被双重压轻，同时高潮主角保持 1.00×
                    scale = float(np.clip(10.0 ** ((0.55 * delta_db) / 40.0), 0.62, 1.0))

            # 叠加跨主流 SoundFont 实测的温和 GM 固有响度校准（仅作用于 4+ 轨大型合奏总谱，单轨钢琴/二重奏不动）
            if len(working) >= 4:
                trim = _GM_INTRINSIC_LOUDNESS_TRIM.get(tr.program, 1.0)
                # 分轨能量支持贝斯时，只施加一半的音色衰减（按分贝计）。
                # 完全取消衰减会让部分音源的贝斯盖住其他伴奏。
                scale *= trim ** .5 if tr is bass else trim
                if orchestral and tr.role == "wind" and tr.program in (56, 57, 58, 61):
                    scale *= 0.88

            if abs(scale - 1.0) >= 0.015:
                for n in tr.notes:
                    n.velocity = int(np.clip(round(n.velocity * scale), 1, 127))

    # 4. 方案 A：残余辅助轨智能默认静音（保留全部音符，零信息损失；3轨及以上合奏启用，独奏/二重奏绝不干预）
    if auto_mute_aux and len(working) >= 3:
        # 人声借用弦乐回放时，仍按人声判断编制，避免误静音伴奏。
        has_strings_section = any(
            tr.role not in VOCAL_ROLES and len(tr.notes) >= 60
            and (tr.role == "strings" or tr.program in ORCHESTRAL_STRING_PROGRAMS)
            for tr in working
        )
        wind_tracks = [tr for tr in working if tr.role == "wind" and not tr.is_drum]
        wind_orch_notes = sum(len(tr.notes) for tr in wind_tracks if tr.program in ORCHESTRAL_WIND_PROGRAMS)
        wind_total_notes = sum(len(tr.notes) for tr in wind_tracks)

        synth_share = role_energy_share.get("synth_misc", role_energy_share.get("other", None))
        synth_p98 = role_stats["synth_misc"][0] if "synth_misc" in role_stats else (role_stats["other"][0] if "other" in role_stats else None)
        ref_top_all = mix_p98 if mix_p98 is not None else lead_p98
        synth_rel_db = (synth_p98 - ref_top_all) if (synth_p98 is not None and ref_top_all is not None) else None

        has_acoustic_leads = any(
            tr.role in ("strings", "wind", "piano", "guitar", "vocals", "lead_vocals") and len(tr.notes) >= 80
            for tr in working
        )
        is_orchestral_context = has_strings_section and wind_orch_notes >= 80
        synth_notes_total = sum(len(tr.notes) for tr in working if tr.role in ("synth_misc", "other"))
        synth_note_ratio = synth_notes_total / float(max(1, sum(len(t.notes) for t in working)))

        # 区分「交响管弦残余」与「电子/流行摇滚真合成器」：
        # - 交响编制下：Synth_Misc 占比 < 22% 时，其中的合成垫音/风琴多为分离余韵，默认静音（保留竖琴/定音鼓）；
        # - 非交响流行/电音编制下：只要 Synth_Misc 占比 >= 3.5% 且高潮不低于主混音 13 dB，即为真实电子合成伴奏，必须保持开启！
        if synth_share is not None:
            if is_orchestral_context:
                synth_is_residual = synth_share < 0.22
            else:
                synth_is_residual = synth_share < 0.035 or (synth_rel_db is not None and synth_rel_db <= -13.0)
        else:
            synth_is_residual = is_orchestral_context and has_acoustic_leads and synth_note_ratio < 0.38

        # 交响低音弦乐（大提琴/低音提琴，或总弦乐群中 <=E3 的低音声部）已完备且无摇滚鼓/电吉他时的纯交响判定
        low_orch_str_notes = [
            n
            for tr in working
            if not tr.is_drum and tr.role not in VOCAL_ROLES and tr.program in (42, 43, 48, 49)
            for n in tr.notes
            if (tr.program in (42, 43) or n.pitch <= 52)
        ]
        drum_notes_cnt = _drum_attack_count(working)
        song_dur_sec = max((n.end for tr in working for n in tr.notes), default=1.0)
        drum_density = drum_notes_cnt / max(10.0, song_dur_sec)
        active_guitar_cnt = sum(
            len(tr.notes)
            for tr in working
            if (not tr.is_drum) and tr.role == "guitar" and role_energy_share.get("guitar", 0.0) >= 0.02
        )
        is_pure_symphony = (
            is_orchestral_context
            and len(low_orch_str_notes) >= 150
            and drum_density < 1.65
            and active_guitar_cnt < 150
        )

        for tr in working:
            if tr.is_drum or tr.default_muted:
                continue

            # 规则 4a：低占比 Synth_Misc 残余轨中的非原声合成器/风琴铺底默认静音（保留竖琴 46、定音鼓 47、钟琴等开启）
            if tr.role in ("synth_misc", "other") and synth_is_residual and tr.program in _RESIDUAL_SYNTH_AUX_PROGRAMS:
                tr.default_muted = True
                tr.aux_reason = "残余合成/铺底轨（默认静音，点 M 可一键开启）"
                continue

            # 规则 4b：极弱伴随/串音分轨智能静音（零误伤真管乐间奏、短放克铜管齐奏与流行高潮弦乐！）
            if tr.role not in ("piano", "vocals", "lead_vocals", "drums") and tr.role in role_stats:
                stem_p98, _ = role_stats[tr.role]
                e_share = role_energy_share.get(tr.role, 1.0)
                ref_p98 = mix_p98 if mix_p98 is not None else lead_p98
                if ref_p98 is not None:
                    rel_db = stem_p98 - ref_p98
                    if tr.role == "wind":
                        is_wind_bleed = (
                            e_share < 0.018
                            and rel_db <= -12.0
                            and (wind_indep_sec is None or wind_indep_sec < 6.0)
                            and (wind_pure_lead_sec is None or wind_pure_lead_sec < 4.0)
                        )
                        if is_wind_bleed:
                            tr.default_muted = True
                            tr.aux_reason = "疑似弦乐/合成器串音污染的弱管乐轨（默认静音，点 M 可开启）"
                            continue
                    elif tr.role == "strings":
                        if e_share < 0.015 and rel_db <= -13.5:
                            tr.default_muted = True
                            tr.aux_reason = "极弱串音/伴随轨（默认静音，点 M 可一键开启）"
                            continue
                    else:
                        if e_share < 0.018 and rel_db <= -11.5:
                            tr.default_muted = True
                            tr.aux_reason = "极弱串音/伴随轨（默认静音，点 M 可一键开启）"
                            continue

            # 规则 4c：交响管弦编制下，管乐轨里偶发低占比萨克斯泛音副轨默认静音
            if (
                tr.role == "wind"
                and tr.program in _SAX_PROGRAMS
                and has_strings_section
                and wind_orch_notes >= 120
                and wind_total_notes > 0
                and (len(tr.notes) / float(wind_total_notes)) < 0.14
            ):
                tr.default_muted = True
                tr.aux_reason = "管乐泛音副轨（默认静音，点 M 可一键开启）"
                continue

            # 规则 4d：纯交响乐团编制下（无摇滚鼓/电吉他），Bass 分轨析出的电贝斯(33)或与大提琴/低音提琴高度重叠的木贝斯(32)默认静音
            if is_pure_symphony and tr.role == "bass" and tr.program in (32, 33):
                if tr.program == 33:
                    tr.default_muted = True
                    tr.aux_reason = "纯交响低频已由大提琴/低音提琴承接，电贝斯为重复低频（默认静音，点 M 可开启）"
                    continue
                # 对木贝斯(32)：检查与大提琴/低音提琴的重合度
                ov_hits = sum(
                    1
                    for bn in tr.notes
                    if any(
                        (ln.start - 0.15 <= bn.start <= ln.end + 0.15) and (abs(ln.pitch - bn.pitch) in (0, 12))
                        for ln in low_orch_str_notes
                    )
                )
                if tr.notes and (ov_hits / float(len(tr.notes))) >= 0.45:
                    tr.default_muted = True
                    tr.aux_reason = "纯交响低频已由低音提琴承接，木贝斯为重复低频（默认静音，点 M 可开启）"
                    continue

        # 安全底线：确保总谱绝不会全部静音
        if all(tr.default_muted for tr in working if not tr.is_drum):
            lead_tr = max((tr for tr in working if not tr.is_drum), key=lambda t: len(t.notes), default=None)
            if lead_tr is not None:
                lead_tr.default_muted = False
                lead_tr.aux_reason = ""

    # 5. 跨分轨 Synth_Misc 残余串音音符级去重（在静音轨判定之后执行，避免静音串音轨误触发重复判定，
    #    同时精准清除开启的竖琴/残余轨中因分离泄漏产生的管弦二次重复识别与高潮混响鬼音）
    if len(working) >= 3:
        working = suppress_residual_stem_bleed_notes(
            working,
            stem_audio_paths=stem_audio_paths,
            role_energy_share=role_energy_share,
        )

    # 6. 大型全曲总谱防“幽灵静音轨满屏”收敛（仅作用于 >=5 轨且 >=1500 音符的完整歌曲总谱，不影响短曲/单测）：
    #    6a) 剔除已由活跃主干轨高度覆盖（>=60% 同音/八度重叠）的残余串音静音轨（如纯交响中的电贝斯、
    #        synth strings/pad/lead/organ/orchestra hit 等分离余韵），因为原始单轨 .mid 已完整落盘备份；
    #    6b) 将同一角色下残存的多条静音辅助轨（如 5 条静音弦乐或 2 条静音吉他）合拢为最多 1 条整洁参考轨。
    total_notes_post = sum(len(tr.notes) for tr in working)
    if auto_mute_aux and len(working) >= 5 and total_notes_post >= 1500:
        active_pc_index: Dict[int, List[Tuple[float, float]]] = {}
        for tr in working:
            if tr.is_drum or tr.default_muted:
                continue
            for n in tr.notes:
                active_pc_index.setdefault(n.pitch % 12, []).append((n.start - 0.20, n.end + 0.20))

        def _overlap_ratio_with_active(tr: CanonicalTrack) -> float:
            if not tr.notes:
                return 1.0
            hits = 0
            for n in tr.notes:
                t_mid = 0.5 * (n.start + min(n.end, n.start + 0.4))
                spans = active_pc_index.get(n.pitch % 12)
                if spans and any(s <= t_mid <= e for s, e in spans):
                    hits += 1
            return hits / float(len(tr.notes))

        pruned_working: List[CanonicalTrack] = []
        muted_by_role: Dict[str, List[CanonicalTrack]] = {}
        for tr in working:
            if not tr.default_muted:
                pruned_working.append(tr)
                continue
            # 6a) 剔除高冗余分离残余/纯交响重复低音/微弱静音碎片（原始分轨 .mid 均独立保存，零永久丢失）
            is_residual_synth_bleed = tr.role in ("synth_misc", "other") and tr.program in _RESIDUAL_SYNTH_AUX_PROGRAMS
            is_symphony_dup_bass = tr.role == "bass" and tr.program in (32, 33) and ("纯交响" in tr.aux_reason)
            is_tiny_muted_frag = len(tr.notes) < 50
            if is_tiny_muted_frag or is_symphony_dup_bass:
                continue
            if is_residual_synth_bleed and _overlap_ratio_with_active(tr) >= 0.60:
                continue
            muted_by_role.setdefault(tr.role or "other", []).append(tr)

        # 6b) 同一角色残存的多条静音辅助轨合拢为 1 条主参考轨，保持侧边栏极简清晰
        for _rk, mtracks in muted_by_role.items():
            if len(mtracks) == 1:
                pruned_working.append(mtracks[0])
                continue
            mtracks.sort(key=lambda t: len(t.notes), reverse=True)
            lead_m = mtracks[0]
            for sub_m in mtracks[1:]:
                for n in sub_m.notes:
                    dup = any(
                        pn.pitch == n.pitch and abs(pn.start - n.start) <= 0.10
                        for pn in lead_m.notes
                    )
                    if not dup:
                        lead_m.notes.append(n)
            lead_m.notes.sort(key=lambda x: (x.start, x.pitch))
            pruned_working.append(sanitize_track_notes(lead_m))

        if pruned_working:
            working = pruned_working

    if auto_mix:
        # 在碎轨清理之后标记，少于 50 个击打也保留在总谱里。
        if auto_mute_aux and mix_stats and drum_path:
            _mute_silent_kit(working, drum_path, role_stats["drums"][1], mix_stats[1])
        _balance_vocal_and_kit(working, role_stats)
    return working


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

    # 使用短窗零相位居中 STFT（~32ms 窗、2.5ms 帧移）计算正半波对数频谱通量（长音频全链路走 CUDA GPU）
    n_fft = 512 if sr <= 22050 else 1024
    hop = max(32, int(round(sr * 0.0025)))
    env_times, oenv = _compute_onset_flux_fast(wave, sr, n_fft, hop)
    if env_times.size < 7:
        return track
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
        default_muted=bool(track.default_muted),
        aux_reason=str(track.aux_reason or ""),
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
            default_muted=bool(track.default_muted),
            aux_reason=str(track.aux_reason or ""),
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
        default_muted=bool(track.default_muted),
        aux_reason=str(track.aux_reason or ""),
    )
