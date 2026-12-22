"""联合转谱中复核被分窗拆成多种音色的单线管乐独奏。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from statistics import median

from .instrumentation import GM_NAMES
from .recovery import has_onset, index_onsets


def _single_line(notes):
    """允许连奏的轻微交叠，排除和弦与独立声部。"""
    end = 0.
    overlaps = 0
    for n in notes:
        overlaps += n.start < end - .08
        end = max(end, n.end)
    return overlaps <= .03 * len(notes)


def _pair_solo(notes, guide):
    """允许分轨的起音成段偏移，重复音只认距离最近的一对一匹配。"""
    by_pitch = defaultdict(list)
    for n in guide:
        by_pitch[n.pitch].append(n)
    starts = {k: [n.start for n in group] for k, group in by_pitch.items()}
    edges = []
    for i, n in enumerate(notes):
        times = starts.get(n.pitch, ())
        for j in range(bisect_left(times, n.start - .23), bisect_right(times, n.start + .23)):
            edges.append((abs(times[j] - n.start), i, j))
    pairs = {}
    used = set()
    for _, i, j in sorted(edges):
        pitch = notes[i].pitch
        if i not in pairs and (pitch, j) not in used:
            pairs[i] = by_pitch[pitch][j]
            used.add((pitch, j))
    return pairs


def _align_solo(notes, pairs, raw):
    """只校正有局部系统偏移的起音，避开原声已支持的击打与相邻装饰音。"""
    times = [n.start for n in notes]
    output = list(notes)
    for i, candidate in sorted(pairs.items()):
        note = notes[i]
        if has_onset(raw, note, .055) or not has_onset(raw, candidate, .06):
            continue
        left = bisect_left(times, note.start - 2.5)
        right = bisect_right(times, note.start + 2.5)
        offsets = [pairs[j].start - times[j] for j in range(left, right) if j in pairs and j != i]
        if len(offsets) < 4:
            continue
        shift = median(offsets)
        start = candidate.start
        if abs(shift) < .08 or abs(start - note.start - shift) > .05:
            continue
        if i and start <= output[i - 1].start + .04:
            continue
        end = min(candidate.end, times[i + 1]) if i + 1 < len(times) else candidate.end
        if end - start < .04:
            continue
        if i and output[i - 1].end > start:
            output[i - 1] = replace(output[i - 1], end=start)
        output[i] = replace(note, start=start, end=end)
    return output


def restore_wind_solo(tracks, mix, load_guide, palette):
    """伴奏以外只有一条独奏，且多次在五秒窗缝换色时才归并。"""
    if not mix or palette.mode == "exact":
        return tracks
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    parts = [t for t in active if t.role not in ("piano", "bass")]
    if len(parts) < 2 or any(t.role not in ("other", "synth_misc") or t.pitch_bends
                             or t.control_changes or t.program < 8 for t in parts):
        return tracks
    line = sorted(((n, t.program) for t in parts for n in t.notes), key=lambda x: x[0].start)
    notes = [n for n, _ in line]
    if len(notes) < 48 or not _single_line(notes):
        return tracks
    changes = [b.start for (a, p), (b, q) in zip(line, line[1:]) if p != q and b.start - a.end < 1.4]
    if len(changes) < 4 or sum(abs(t - 5 * round(t / 5)) <= .35 for t in changes) < .8 * len(changes):
        return tracks
    leads = [t for t in load_guide() if t.notes and not t.is_drum and not t.default_muted
             and not (t.program < 8 or 32 <= t.program < 40)]
    if len(leads) != 1 or not 56 <= leads[0].program < 80:
        return tracks
    program = leads[0].program
    if palette.target(program) != program:
        return tracks
    guide = sorted(leads[0].notes, key=lambda n: n.start)
    if not _single_line(guide):
        return tracks
    pairs = _pair_solo(notes, guide)
    if len(pairs) < .7 * max(len(notes), len(guide)):
        return tracks
    raw = index_onsets((n.pitch, n.start) for n in mix)
    if sum(has_onset(raw, n, .08) for n in guide) < .6 * len(guide):
        return tracks
    # 每个被替换的音色都要与同一独奏相符，排除另有短句答奏的曲目。
    matched = {id(notes[i]) for i in pairs}
    if any(sum(id(n) in matched for n in t.notes) < .6 * len(t.notes) for t in parts):
        return tracks
    aligned = _align_solo(notes, pairs, raw)
    # 多轨合成一个 MIDI 通道后，同键重叠会导致提前释放。遇到这种齐奏保留原轨。
    ends = {}
    for n in aligned:
        if ends.get(n.pitch, 0) > n.start:
            return tracks
        ends[n.pitch] = n.end
    solo = replace(parts[0], name=GM_NAMES[program], program=program, notes=aligned)
    removed = {id(t) for t in parts}
    return [t for t in tracks if id(t) not in removed] + [solo]
