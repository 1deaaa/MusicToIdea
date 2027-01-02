"""确定性乐理与读谱计算内核（杜绝 LLM 心算 MIDI 编号、小节拍位、和弦与调性错误）。

所有算法均纯函数化、零 GUI/网络依赖，基于 `CanonicalTrack` 与 `MasterTempoGrid` 工作：
1. 变速/恒速精确互转：`time_to_bar_beat()` / `bar_beat_to_time()`；
2. Krumhansl-Schmuckler 调性估算与调号自适应等音拼写（`Bb4` vs `A#4`）；
3. CC64 延音踏板感知的有效发声时长展开（还原钢琴分解和弦的真实纵向音响）；
4. 扒谱鬼音/串音启发式标注（`suspect_artifact`，仅标注不静默删改）；
5. 纵向和声窗口切片、转位斜杠和弦、罗马级数（含常见副属与调式借用）及和弦外音标注。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid

SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

# 惯用降号拼写的调性集合（(tonic_pc, mode)）
_FLAT_KEYS = {
    (5, "major"),   # F
    (10, "major"),  # Bb
    (3, "major"),   # Eb
    (8, "major"),   # Ab
    (1, "major"),   # Db
    (6, "major"),   # Gb
    (2, "minor"),   # Dm
    (7, "minor"),   # Gm
    (0, "minor"),   # Cm
    (5, "minor"),   # Fm
    (10, "minor"),  # Bbm
    (3, "minor"),   # Ebm
}

# Krumhansl-Kessler 调性感知权重轮廓
_MAJOR_PROFILE = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_MINOR_PROFILE = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

# GM 打击乐常见键位语义（避免把鼓组 MIDI 36/38/42 误读为钢琴低音 C2/D2/F#2）
GM_DRUM_MAP: Dict[int, str] = {
    35: "Acoustic Bass Drum",
    36: "Kick",
    37: "Side Stick",
    38: "Snare",
    39: "Hand Clap",
    40: "Electric Snare",
    41: "Low Floor Tom",
    42: "Closed Hi-Hat",
    43: "High Floor Tom",
    44: "Pedal Hi-Hat",
    45: "Low Tom",
    46: "Open Hi-Hat",
    47: "Low-Mid Tom",
    48: "Hi-Mid Tom",
    49: "Crash Cymbal 1",
    50: "High Tom",
    51: "Ride Cymbal 1",
    52: "Chinese Cymbal",
    53: "Ride Bell",
    54: "Tambourine",
    55: "Splash Cymbal",
    56: "Cowbell",
    57: "Crash Cymbal 2",
    59: "Ride Cymbal 2",
}

# 和弦模板：(质量后缀, 半音音程集合, 权重字典{interval: weight}, 复杂度罚分)
_CHORD_TEMPLATES: Tuple[Tuple[str, Tuple[int, ...], Dict[int, float], float], ...] = (
    ("", (0, 4, 7), {0: 1.35, 4: 1.15, 7: 0.95}, 0.00),
    ("m", (0, 3, 7), {0: 1.35, 3: 1.15, 7: 0.95}, 0.00),
    ("5", (0, 7), {0: 1.20, 7: 1.00}, 0.14),
    ("sus4", (0, 5, 7), {0: 1.30, 5: 1.10, 7: 0.95}, 0.06),
    ("sus2", (0, 2, 7), {0: 1.30, 2: 1.10, 7: 0.95}, 0.06),
    ("dim", (0, 3, 6), {0: 1.25, 3: 1.10, 6: 1.10}, 0.08),
    ("aug", (0, 4, 8), {0: 1.25, 4: 1.10, 8: 1.10}, 0.10),
    ("maj7", (0, 4, 7, 11), {0: 1.30, 4: 1.10, 7: 0.85, 11: 1.10}, 0.05),
    ("7", (0, 4, 7, 10), {0: 1.30, 4: 1.10, 7: 0.85, 10: 1.10}, 0.05),
    ("m7", (0, 3, 7, 10), {0: 1.30, 3: 1.10, 7: 0.85, 10: 1.05}, 0.05),
    ("m7b5", (0, 3, 6, 10), {0: 1.25, 3: 1.05, 6: 1.10, 10: 1.05}, 0.09),
    ("dim7", (0, 3, 6, 9), {0: 1.20, 3: 1.05, 6: 1.05, 9: 1.05}, 0.10),
    ("mMaj7", (0, 3, 7, 11), {0: 1.25, 3: 1.10, 7: 0.85, 11: 1.10}, 0.12),
    ("6", (0, 4, 7, 9), {0: 1.25, 4: 1.05, 7: 0.80, 9: 1.00}, 0.09),
    ("m6", (0, 3, 7, 9), {0: 1.25, 3: 1.05, 7: 0.80, 9: 1.05}, 0.09),
    ("add9", (0, 2, 4, 7), {0: 1.25, 2: 1.05, 4: 1.10, 7: 0.85}, 0.07),
    ("madd9", (0, 2, 3, 7), {0: 1.25, 2: 1.05, 3: 1.10, 7: 0.85}, 0.08),
    ("7sus4", (0, 5, 7, 10), {0: 1.25, 5: 1.05, 7: 0.85, 10: 1.05}, 0.09),
    ("maj9", (0, 2, 4, 7, 11), {0: 1.25, 2: 0.95, 4: 1.05, 7: 0.75, 11: 1.05}, 0.10),
    ("9", (0, 2, 4, 7, 10), {0: 1.25, 2: 0.95, 4: 1.05, 7: 0.75, 10: 1.05}, 0.10),
    ("m9", (0, 2, 3, 7, 10), {0: 1.25, 2: 0.95, 3: 1.05, 7: 0.75, 10: 1.00}, 0.10),
)

# 相对主音的音级标签
_DEGREE_LABELS_MAJOR = ("1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7")
_DEGREE_LABELS_MINOR = ("1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7")


@dataclass(frozen=True)
class KeyEstimate:
    """全曲或局部调性估计结果。"""

    tonic_pc: int
    mode: str  # "major" | "minor"
    name: str
    prefer_flats: bool
    confidence: float
    top_candidates: Tuple[Tuple[str, float], ...] = ()


@dataclass(frozen=True)
class SemanticNote:
    """经过确定性预编译的单音符事实表示。"""

    note_id: str
    track_index: int
    track_name: str
    is_drum: bool
    pitch: int
    pitch_name: str
    degree: str
    start_sec: float
    end_sec: float
    effective_end_sec: float
    bar: int
    beat: float
    duration_beats: float
    effective_duration_beats: float
    velocity: int
    pedal_sustained: bool = False
    is_syncopated: bool = False
    artifact_flags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ChordEvent:
    """确定性和声切片识别结果。"""

    start_bar: int
    start_beat: float
    end_bar: int
    end_beat: float
    symbol: str
    roman: str
    root_pc: int
    quality: str
    bass_name: str
    confidence: float
    runner_up: Optional[str] = None
    chord_tones: Tuple[str, ...] = ()
    non_chord_tones: Tuple[str, ...] = ()
    active_note_count: int = 0
    bass_spans: Tuple[Tuple[float, float, Tuple[int, ...]], ...] = ()


def chord_tone_roles(root_pc: int, quality: str, *, prefer_flats: bool = False) -> Dict[str, str]:
    """返回和弦模板内的音名及功能，独立于转位低音和实际省略的音。"""
    if root_pc < 0:
        return {}
    intervals = next((ivs for name, ivs, _, _ in _CHORD_TEMPLATES if name == quality), ())
    labels = {
        0: "根音", 2: "挂二音" if quality == "sus2" else "九音",
        3: "小三音", 4: "大三音", 5: "挂四音", 6: "减五音", 7: "五音",
        8: "增五音", 9: "减七音" if quality == "dim7" else "六音",
        10: "小七音", 11: "大七音",
    }
    return {pc_to_name(root_pc + iv, prefer_flats=prefer_flats): labels[iv] for iv in intervals}


def pc_to_name(pc: int, *, prefer_flats: bool = False) -> str:
    """将音级 0..11 转为规范音名。"""
    table = FLAT_NAMES if prefer_flats else SHARP_NAMES
    return table[int(pc) % 12]


def pitch_to_name(pitch: int, *, prefer_flats: bool = False, is_drum: bool = False) -> str:
    """将 MIDI 音高编号转为带八度的标准音名（如 C4 / Bb3），鼓组则返回 GM 部件名。"""
    p = max(0, min(127, int(pitch)))
    if is_drum:
        drum_name = GM_DRUM_MAP.get(p)
        return f"{drum_name}({p})" if drum_name else f"Drum({p})"
    octave = (p // 12) - 1
    return f"{pc_to_name(p % 12, prefer_flats=prefer_flats)}{octave}"


def pitch_to_degree(pitch: int, key: KeyEstimate) -> str:
    """计算音高相对当前调性主音的音级（1, b3, 5, b7 等）。"""
    semi = (int(pitch) - key.tonic_pc) % 12
    table = _DEGREE_LABELS_MINOR if key.mode == "minor" else _DEGREE_LABELS_MAJOR
    return table[semi]


def _normalized_tempo_segments(grid: MasterTempoGrid) -> List[Tuple[float, float]]:
    """构造单调递增的 [(time_sec, bpm), ...] 分段速度表。"""
    default_bpm = max(20.0, min(300.0, float(grid.bpm or 120.0)))
    # 恒速 MIDI 也有精确速度事件。展示用的两位小数 BPM 会让远处的小节线漂移。
    if not grid.tempo_changes:
        return [(0.0, default_bpm)]
    pts = sorted(
        [(max(0.0, float(t)), max(20.0, min(300.0, float(b)))) for t, b in grid.tempo_changes],
        key=lambda x: x[0],
    )
    if not pts:
        return [(0.0, default_bpm)]
    if pts[0][0] > 1e-6:
        pts.insert(0, (0.0, pts[0][1]))
    merged: List[Tuple[float, float]] = []
    for t, b in pts:
        if merged and abs(t - merged[-1][0]) < 1e-6:
            merged[-1] = (t, b)
        else:
            merged.append((t, b))
    return merged


def time_to_beats(time_sec: float, grid: MasterTempoGrid) -> float:
    """将物理秒数精确换算为从曲首起算的累计拍数（兼容恒速与分段变速）。"""
    t = max(0.0, float(time_sec))
    segs = _normalized_tempo_segments(grid)
    beats = 0.0
    for idx, (seg_t, bpm) in enumerate(segs):
        next_t = segs[idx + 1][0] if idx + 1 < len(segs) else float("inf")
        if t <= next_t:
            beats += max(0.0, t - seg_t) * (bpm / 60.0)
            break
        beats += max(0.0, next_t - seg_t) * (bpm / 60.0)
    return beats


def beats_to_time(target_beats: float, grid: MasterTempoGrid) -> float:
    """将累计拍数精确反算为物理秒数。"""
    rem = max(0.0, float(target_beats))
    segs = _normalized_tempo_segments(grid)
    for idx, (seg_t, bpm) in enumerate(segs):
        bps = bpm / 60.0
        if idx + 1 >= len(segs):
            return seg_t + rem / bps
        next_t = segs[idx + 1][0]
        seg_beats = max(0.0, next_t - seg_t) * bps
        if rem <= seg_beats:
            return seg_t + rem / bps
        rem -= seg_beats
    return 0.0


def beats_to_bar_beat(total_beats: float, beats_per_bar: int = 4) -> Tuple[int, float]:
    """将 0-based 累计拍数转为 1-based `(小节号, 拍位)`（如 `(1, 1.0)` 表示第 1 小节第 1 拍）。"""
    bpb = max(1, int(beats_per_bar or 4))
    tb = max(0.0, float(total_beats))
    # 容忍 1e-4 浮点误差（例如 3.99999 归入下一小节 1.0 拍）
    snapped = round(tb, 4)
    bar_idx = int(math.floor(snapped / bpb))
    beat_in_bar = snapped - bar_idx * bpb
    if beat_in_bar >= bpb - 1e-4:
        bar_idx += 1
        beat_in_bar = 0.0
    return bar_idx + 1, round(beat_in_bar + 1.0, 2)


def meter_sections(grid):
    """按绝对四分音符位置分段，变拍处开始新小节。"""
    bar, previous, width = 1, 0, grid.beats_per_bar
    for q, num, den in grid.meters or [(0, grid.beats_per_bar, 4)]:
        bar += math.ceil((q-previous)/width - 1e-7)
        yield bar, q, num, den
        previous, width = q, num * 4 / den


def quarter_position(q, grid):
    bar, start, num, den = next(section for section in reversed(list(meter_sections(grid))) if section[1] <= q + 1e-6)
    local, beat = beats_to_bar_beat((q-start)*den/4, num)
    return bar+local-1, beat


def bar_quarters(bar, beat, grid):
    first, q, num, den = next(s for s in reversed(list(meter_sections(grid))) if s[0] <= max(1, bar))
    return q + ((max(1,bar)-first)*num + max(0, beat-1))*4/den


def time_to_bar_beat(time_sec: float, grid: MasterTempoGrid) -> Tuple[int, float]:
    """将物理秒数直接转为 1-based `(小节号, 拍位)`。"""
    return quarter_position(time_to_beats(time_sec, grid), grid)


def bar_beat_to_time(bar: int, beat: float, grid: MasterTempoGrid) -> float:
    """将 1-based `(小节号, 拍位)` 转为物理秒数。"""
    total_beats = bar_quarters(bar,beat,grid)
    return beats_to_time(total_beats, grid)


def format_bar_beat(bar: int, beat: float) -> str:
    """格式化为紧凑无歧义的小节.拍位标签（如 `B17.1` / `B17.3.5`）。"""
    b_rounded = round(float(beat), 2)
    if abs(b_rounded - round(b_rounded)) < 0.02:
        return f"B{bar}.{int(round(b_rounded))}"
    return f"B{bar}.{b_rounded:.2f}".rstrip("0").rstrip(".")


def compute_pedal_intervals(control_changes: Sequence[CanonicalCC]) -> List[Tuple[float, float]]:
    """提取 CC64 延音踏板踩下区间 `[(down_sec, up_sec), ...]`。"""
    cc64 = sorted((cc for cc in control_changes if int(cc.number) == 64), key=lambda c: float(c.time))
    intervals: List[Tuple[float, float]] = []
    down_at: Optional[float] = None
    for cc in cc64:
        t = max(0.0, float(cc.time))
        if int(cc.value) >= 64:
            if down_at is None:
                down_at = t
        else:
            if down_at is not None:
                if t > down_at:
                    intervals.append((down_at, t))
                down_at = None
    if down_at is not None:
        # 防止悬空踏板拖曳无限长，最多延展 4 秒
        intervals.append((down_at, down_at + 4.0))
    return intervals


def apply_pedal_to_note(
    note: CanonicalNote,
    pedal_intervals: Sequence[Tuple[float, float]],
    *,
    next_same_pitch_start: Optional[float] = None,
    max_pedal_extend_sec: float = 4.0,
) -> Tuple[float, bool]:
    """计算音符在 CC64 延音踏板作用下的有效发声终点 `(effective_end_sec, sustained)`。"""
    end_t = max(float(note.start), float(note.end))
    if not pedal_intervals:
        return end_t, False

    eff_end = end_t
    sustained = False
    for p_start, p_end in pedal_intervals:
        if p_start <= end_t <= p_end:
            cand = min(p_end, end_t + max_pedal_extend_sec)
            if next_same_pitch_start is not None and next_same_pitch_start > float(note.start):
                cand = min(cand, next_same_pitch_start)
            if cand > end_t + 0.015:
                eff_end = cand
                sustained = True
            break
    return eff_end, sustained


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-9 or dy < 1e-9:
        return 0.0
    return num / (dx * dy)


def estimate_key(tracks: Sequence[CanonicalTrack]) -> KeyEstimate:
    """使用 Krumhansl-Schmuckler 轮廓 + 低音权重估计整曲或片段的调性。"""
    hist = [0.0] * 12
    total_w = 0.0
    for tr in tracks:
        if tr.is_drum:
            continue
        pedal_ivs = compute_pedal_intervals(tr.control_changes)
        for n in tr.notes:
            eff_end, _ = apply_pedal_to_note(n, pedal_ivs)
            dur = max(0.03, min(4.0, eff_end - float(n.start)))
            vel_w = 0.4 + 0.6 * (max(1, min(127, int(n.velocity))) / 127.0)
            bass_w = 1.35 if int(n.pitch) < 55 else 1.0
            w = dur * vel_w * bass_w
            hist[int(n.pitch) % 12] += w
            total_w += w

    if total_w <= 1e-6:
        return KeyEstimate(0, "major", "无音高证据", False, 0.0, ())

    scored: List[Tuple[float, int, str]] = []
    for tonic in range(12):
        rotated = [hist[(tonic + i) % 12] for i in range(12)]
        r_maj = _pearson_corr(rotated, _MAJOR_PROFILE)
        r_min = _pearson_corr(rotated, _MINOR_PROFILE)
        scored.append((r_maj, tonic, "major"))
        scored.append((r_min, tonic, "minor"))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_r, best_tonic, best_mode = scored[0]
    second_r = scored[1][0] if len(scored) > 1 else 0.0

    prefer_flats = (best_tonic, best_mode) in _FLAT_KEYS
    name = f"{pc_to_name(best_tonic, prefer_flats=prefer_flats)} {best_mode}"
    # 置信度结合绝对相关度与领先优势
    margin = max(0.0, best_r - second_r)
    conf = max(0.0, min(1.0, 0.55 * max(0.0, best_r) + 0.45 * min(1.0, margin / 0.25)))

    top_cands = tuple(
        (
            f"{pc_to_name(t, prefer_flats=((t, m) in _FLAT_KEYS))} {m}",
            round(r, 3),
        )
        for r, t, m in scored[:3]
    )
    return KeyEstimate(
        tonic_pc=best_tonic,
        mode=best_mode,
        name=name,
        prefer_flats=prefer_flats,
        confidence=round(conf, 3),
        top_candidates=top_cands,
    )


def _detect_note_artifact_flags(
    note: CanonicalNote,
    track: CanonicalTrack,
    simultaneous_notes: Sequence[CanonicalNote],
) -> Tuple[str, ...]:
    """启发式标注 AI 扒谱常见伪影（短时低力度鬼音、极短毛刺、疑似倍频串音）。"""
    flags: List[str] = []
    dur = max(0.0, float(note.end) - float(note.start))
    vel = int(note.velocity)

    if not track.is_drum:
        if dur < 0.025:
            flags.append("micro_glitch")
        elif dur < 0.045 and vel < 30:
            flags.append("short_low_vel")

        # 疑似高八度或十二度谐波串音（非常轻，且同时刻下方存在极强基音）
        if vel < 32 and track.role not in {"piano"}:
            for other in simultaneous_notes:
                if other is note:
                    continue
                diff = int(note.pitch) - int(other.pitch)
                if diff in (12, 19) and int(other.velocity) >= vel + 42 and abs(float(other.start) - float(note.start)) <= 0.025:
                    flags.append("possible_harmonic_bleed")
                    break
    else:
        if vel < 16 and dur < 0.02:
            flags.append("ghost_noise")

    return tuple(flags)


def compile_semantic_notes(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    key: Optional[KeyEstimate] = None,
    *,
    note_id_map: Optional[Dict[Tuple[int, int], str]] = None,
) -> List[SemanticNote]:
    """将多轨 `CanonicalTrack` 编译为带小节拍位、调号拼写、踏板状态与伪影标记的语义音符表。"""
    resolved_key = key or estimate_key(tracks)
    result: List[SemanticNote] = []

    for t_idx, tr in enumerate(tracks):
        pedal_ivs = compute_pedal_intervals(tr.control_changes)
        # 预建同音高下一次起音索引，防止踏板延音盖过同音重复弹奏
        sorted_indices = sorted(range(len(tr.notes)), key=lambda i: (float(tr.notes[i].start), int(tr.notes[i].pitch)))
        next_same_pitch: Dict[int, float] = {}
        last_by_pitch: Dict[int, int] = {}
        for orig_i in sorted_indices:
            n = tr.notes[orig_i]
            p = int(n.pitch)
            if p in last_by_pitch:
                next_same_pitch[last_by_pitch[p]] = float(n.start)
            last_by_pitch[p] = orig_i

        # 用于同轨瞬时伴随音串音检测（按时间排序做滑窗）
        ordered_notes = [tr.notes[i] for i in sorted_indices]

        for pos, orig_i in enumerate(sorted_indices):
            n = tr.notes[orig_i]
            eff_end, sustained = apply_pedal_to_note(
                n,
                pedal_ivs,
                next_same_pitch_start=next_same_pitch.get(orig_i),
            )
            start_beats = time_to_beats(float(n.start), grid)
            end_beats = time_to_beats(float(n.end), grid)
            eff_end_beats = time_to_beats(eff_end, grid)
            bar, beat = quarter_position(start_beats, grid)

            # 切分判定：起音落在弱半拍（如 .5 / .25 / .75）且跨越下一个整数拍
            frac = (beat - 1.0) % 1.0
            dur_beats = max(0.01, end_beats - start_beats)
            is_syncopated = (0.18 <= frac <= 0.82) and (frac + dur_beats > 1.05)

            # 局部窗口查同时起音用于串音检测
            lo = max(0, pos - 8)
            hi = min(len(ordered_notes), pos + 9)
            flags = _detect_note_artifact_flags(n, tr, ordered_notes[lo:hi])

            nid = (
                note_id_map[(t_idx, orig_i)]
                if note_id_map is not None and (t_idx, orig_i) in note_id_map
                else f"t{t_idx}_n{orig_i}"
            )
            result.append(
                SemanticNote(
                    note_id=nid,
                    track_index=t_idx,
                    track_name=tr.name,
                    is_drum=tr.is_drum,
                    pitch=int(n.pitch),
                    pitch_name=pitch_to_name(int(n.pitch), prefer_flats=resolved_key.prefer_flats, is_drum=tr.is_drum),
                    degree="-" if tr.is_drum else pitch_to_degree(int(n.pitch), resolved_key),
                    start_sec=round(float(n.start), 4),
                    end_sec=round(float(n.end), 4),
                    effective_end_sec=round(eff_end, 4),
                    bar=bar,
                    beat=beat,
                    duration_beats=round(dur_beats, 2),
                    effective_duration_beats=round(max(0.01, eff_end_beats - start_beats), 2),
                    velocity=int(n.velocity),
                    pedal_sustained=sustained,
                    is_syncopated=is_syncopated,
                    artifact_flags=flags,
                )
            )

    result.sort(key=lambda s: (s.start_sec, s.track_index, s.pitch))
    return result


def _roman_numeral(root_pc: int, quality: str, key: KeyEstimate) -> str:
    """将和弦根音与质量转换为相对当前调性的罗马数字级数（含常见副属与借用和弦识别）。"""
    semi = (root_pc - key.tonic_pc) % 12
    # 基础大调/小调级数骨架
    major_deg = {
        0: "I",
        1: "bII",
        2: "II",
        3: "bIII",
        4: "III",
        5: "IV",
        6: "#IV",
        7: "V",
        8: "bVI",
        9: "VI",
        10: "bVII",
        11: "VII",
    }
    deg = major_deg[semi]
    is_minor_q = quality.startswith("m") and not quality.startswith("maj")
    is_dim_q = quality.startswith("dim")
    base = deg.lower() if (is_minor_q or is_dim_q) else deg

    # 识别流行/古典高频副属七和弦（大调语境下）
    if key.mode == "major" and quality in ("7", "9", "7sus4"):
        sec_map = {
            2: "V7/V",
            4: "V7/vi",
            9: "V7/ii",
            11: "V7/iii",
            0: "V7/IV",
        }
        if semi in sec_map:
            return sec_map[semi]

    suffix = quality
    if is_minor_q:
        suffix = quality[1:]  # `m7` -> `7` 挂在小写级数后 => `vi7`
    elif quality == "dim":
        suffix = "°"
    elif quality == "dim7":
        suffix = "°7"
    elif quality == "m7b5":
        suffix = "ø7"
    return f"{base}{suffix}"


def _score_window_chord(
    pc_weights: Sequence[float],
    bass_pc: Optional[int],
    key: KeyEstimate,
) -> Tuple[str, str, int, str, float, Optional[str], Tuple[int, ...]]:
    """对单个时间窗的 12 音级能量向量进行确定性和弦评分。"""
    total = sum(pc_weights)
    if total <= 1e-6:
        return ("N.C.", "-", -1, "", 0.0, None, ())

    norm = [w / total for w in pc_weights]
    candidates: List[Tuple[float, int, str, Tuple[int, ...]]] = []

    for root in range(12):
        for quality, intervals, tone_w, penalty in _CHORD_TEMPLATES:
            pcs = {(root + iv) % 12 for iv in intervals}
            # 正向命中分：模板内音级加权能量
            hit = 0.0
            present_core = 0
            for iv in intervals:
                pc = (root + iv) % 12
                w = norm[pc]
                hit += w * tone_w.get(iv, 1.0)
                if w >= 0.08:
                    present_core += 1

            # 必须至少出现根音或核心三音/五音中的两个音级，避免单音乱报复杂九和弦
            if len(intervals) >= 4 and present_core < 3:
                continue
            if len(intervals) == 3 and present_core < 2:
                continue

            # 惩罚模板外的高能量干扰音
            outside = sum(norm[pc] for pc in range(12) if pc not in pcs)
            # 低音锚定加分（真实低音等于根音加高分，等于转位内音给适中分）
            bass_bonus = 0.0
            if bass_pc is not None:
                if bass_pc == root:
                    bass_bonus = 0.22
                elif bass_pc in pcs:
                    bass_bonus = 0.08
                else:
                    bass_bonus = -0.06

            # 调内音微微倾向，消除孤立等价和弦平局（如 Am7 vs C6 在 C 大调低音为 A 时明确判 Am7）
            diatonic_bonus = 0.02 if ((root - key.tonic_pc) % 12) in (0, 2, 4, 5, 7, 9, 11) else 0.0

            score = hit - 0.65 * outside + bass_bonus + diatonic_bonus - penalty
            candidates.append((score, root, quality, intervals))

    if not candidates:
        return ("N.C.", "-", -1, "", 0.0, None, ())

    candidates.sort(key=lambda c: c[0], reverse=True)
    best_score, root, quality, intervals = candidates[0]
    root_name = pc_to_name(root, prefer_flats=key.prefer_flats)
    symbol = f"{root_name}{quality}"

    # 识别斜杠转位低音（例如 Fmaj7/A）
    chord_pcs = {(root + iv) % 12 for iv in intervals}
    if bass_pc is not None and bass_pc != root and norm[bass_pc] >= 0.10:
        bass_name = pc_to_name(bass_pc, prefer_flats=key.prefer_flats)
        symbol = f"{symbol}/{bass_name}"

    roman = _roman_numeral(root, quality, key)
    if bass_pc is not None and bass_pc != root and bass_pc in chord_pcs and norm[bass_pc] >= 0.10:
        roman = f"{roman}/{pc_to_name(bass_pc, prefer_flats=key.prefer_flats)}"

    # 若第二名与第一名差距很小，诚实汇报候选二义性
    runner_up: Optional[str] = None
    if len(candidates) > 1:
        r2, root2, q2, _ = candidates[1]
        if best_score - r2 < 0.12:
            r2_sym = f"{pc_to_name(root2, prefer_flats=key.prefer_flats)}{q2}"
            if r2_sym != symbol.split("/")[0]:
                runner_up = r2_sym

    conf = max(0.0, min(1.0, (best_score + 0.1) / 1.35))
    return (symbol, roman, root, quality, round(conf, 3), runner_up, intervals)


def _track_harmonic_weight(track: CanonicalTrack) -> float:
    """按乐器角色分配和声识别权重（人声主旋律权重略低以防经过音污染和弦判断）。"""
    role = (track.role or "").lower()
    name = (track.name or "").lower()
    if track.is_drum:
        return 0.0
    if "bass" in role or "bass" in name or "贝斯" in name:
        return 1.35
    if "piano" in role or "piano" in name or "钢琴" in name or "guitar" in role or "吉他" in name:
        return 1.25
    if "vocal" in role or "vocal" in name or "人声" in name or "lead" in name:
        return 0.55
    return 1.0


def bass_spans(events):
    """按起止事件切分低音区，保留真实重叠，同度加倍只列一次。"""
    from collections import Counter

    changes = {}
    for start, end, pitch in events:
        changes.setdefault(start, Counter())[pitch] += 1
        changes.setdefault(end, Counter())[pitch] -= 1
    active = Counter()
    result = []
    prev = None
    for time, delta in sorted(changes.items()):
        pitches = tuple(sorted(active))
        if pitches and prev is not None:
            if result and result[-1][1] == prev and result[-1][2] == pitches:
                result[-1] = (result[-1][0], time, pitches)
            else:
                result.append((prev, time, pitches))
        active += delta
        prev = time
    return tuple(result)


def analyze_harmony(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    key: Optional[KeyEstimate] = None,
    *,
    bar_start: Optional[int] = None,
    bar_end: Optional[int] = None,
    step_beats: float = 2.0,
    include_bass: bool = False,
) -> Tuple[KeyEstimate, List[ChordEvent]]:
    """按踏板感知的节拍窗口对多轨工程执行确定性和声与级数分析。"""
    resolved_key = key or estimate_key(tracks)
    step = max(0.5, float(step_beats or 2.0))

    # 预编译所有非鼓轨音符（展开延音踏板 + 记录轨权重）
    harmonic_events: List[Tuple[float, float, int, float, float]] = []
    # 元组：(start_beat, eff_end_beat, pitch, weight, track_role_is_bass_score)
    max_beat = 0.0
    for tr in tracks:
        tw = _track_harmonic_weight(tr)
        if tw <= 0.0:
            continue
        pedal_ivs = compute_pedal_intervals(tr.control_changes)
        is_bass_tr = "bass" in (tr.role or "").lower() or "bass" in (tr.name or "").lower() or "贝斯" in (tr.name or "")
        for n in tr.notes:
            # 跳过极短低力度疑似鬼音，避免污染和弦判定
            dur = max(0.0, float(n.end) - float(n.start))
            if dur < 0.035 and int(n.velocity) < 28:
                continue
            eff_end, _ = apply_pedal_to_note(n, pedal_ivs)
            sb = time_to_beats(float(n.start), grid)
            eb = max(sb + 0.05, time_to_beats(eff_end, grid))
            vel_w = 0.45 + 0.55 * (max(1, min(127, int(n.velocity))) / 127.0)
            harmonic_events.append((sb, eb, int(n.pitch), tw * vel_w, 1.0 if is_bass_tr else 0.0))
            if eb > max_beat:
                max_beat = eb

    if not harmonic_events or max_beat <= 0.0:
        return resolved_key, []

    total_bars = quarter_position(max(0, max_beat-.001), grid)[0]
    b_start = max(1, int(bar_start or 1))
    b_end = min(total_bars, int(bar_end or total_bars))
    if b_end < b_start:
        return resolved_key, []

    win_start = bar_quarters(b_start,1,grid)
    win_limit = bar_quarters(b_end+1,1,grid)

    raw_windows: List[ChordEvent] = []
    cursor = win_start
    while cursor < win_limit - 1e-6:
        bar, _ = quarter_position(cursor, grid)
        w_end = min(win_limit, bar_quarters(bar+1,1,grid), cursor + step)
        pc_w = [0.0] * 12
        bass_candidates: List[Tuple[int, float]] = []  # (pitch, weight)
        active_pcs: set[int] = set()
        note_count = 0
        low_notes = []

        for sb, eb, pitch, w, is_bass_tr in harmonic_events:
            ov = min(w_end, eb) - max(cursor, sb)
            if ov <= 0.02:
                continue
            note_count += 1
            eff_w = ov * w
            pc_w[pitch % 12] += eff_w
            active_pcs.add(pitch % 12)
            if include_bass and pitch < 60:
                low_notes.append((max(cursor, sb), min(w_end, eb), pitch))
            if pitch < 60 or is_bass_tr > 0.5:
                # 贝斯轨或低音区作为低音候选
                bass_candidates.append((pitch - (12 if is_bass_tr > 0.5 else 0), pitch % 12))

        bass_pc: Optional[int] = None
        if bass_candidates:
            bass_candidates.sort(key=lambda item: item[0])
            bass_pc = int(bass_candidates[0][1])

        symbol, roman, root_pc, quality, conf, runner_up, intervals = _score_window_chord(
            pc_w, bass_pc, resolved_key
        )
        chord_pc_set = {(root_pc + iv) % 12 for iv in intervals} if root_pc >= 0 else set()
        chord_tone_names = tuple(
            pc_to_name(pc, prefer_flats=resolved_key.prefer_flats)
            for pc in sorted(active_pcs & chord_pc_set)
        )
        nct_names = tuple(
            pc_to_name(pc, prefer_flats=resolved_key.prefer_flats)
            for pc in sorted(active_pcs - chord_pc_set)
        )

        s_bar, s_beat = quarter_position(cursor, grid)
        e_bar, e_beat = quarter_position(w_end, grid)
        raw_windows.append(
            ChordEvent(
                start_bar=s_bar,
                start_beat=s_beat,
                end_bar=e_bar,
                end_beat=e_beat,
                symbol=symbol,
                roman=roman,
                root_pc=root_pc,
                quality=quality,
                bass_name=pc_to_name(bass_pc, prefer_flats=resolved_key.prefer_flats) if bass_pc is not None else "-",
                confidence=conf,
                runner_up=runner_up,
                chord_tones=chord_tone_names,
                non_chord_tones=nct_names,
                active_note_count=note_count,
                bass_spans=bass_spans(low_notes) if low_notes else (),
            )
        )
        cursor = w_end

    # 合并相邻完全一致且跨同一和声进行的窗口（连续休止 N.C. 也折叠为单条区间，节省上下文）
    merged: List[ChordEvent] = []
    for ev in raw_windows:
        if merged and merged[-1].symbol == ev.symbol and (ev.symbol == "N.C." or merged[-1].start_bar == ev.start_bar):
            prev = merged[-1]
            merged[-1] = ChordEvent(
                start_bar=prev.start_bar,
                start_beat=prev.start_beat,
                end_bar=ev.end_bar,
                end_beat=ev.end_beat,
                symbol=prev.symbol,
                roman=prev.roman,
                root_pc=prev.root_pc,
                quality=prev.quality,
                bass_name=prev.bass_name,
                confidence=round((prev.confidence + ev.confidence) * 0.5, 3),
                runner_up=prev.runner_up or ev.runner_up,
                chord_tones=tuple(sorted(set(prev.chord_tones) | set(ev.chord_tones))),
                non_chord_tones=tuple(sorted(set(prev.non_chord_tones) | set(ev.non_chord_tones))),
                active_note_count=prev.active_note_count + ev.active_note_count,
                bass_spans=prev.bass_spans + ev.bass_spans,
            )
        else:
            merged.append(ev)

    return resolved_key, merged
