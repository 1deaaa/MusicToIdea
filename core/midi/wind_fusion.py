"""联合转谱中复核被分窗拆成多种音色的单线管乐独奏。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from itertools import accumulate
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


def _phrase_shift(notes, pairs, raw):
    """速写与原声多次同时支持同一偏移时，也能定位被伴奏遮住的起音。"""
    times = [n.start for n in notes]
    confirmed = {i for i, candidate in pairs.items() if has_onset(raw, candidate, .06)}
    original = {i for i in pairs if has_onset(raw, notes[i], .06)}
    direct = times.copy()
    proposed = {}
    for i, candidate in sorted(pairs.items()):
        note = notes[i]
        start = candidate.start
        # 在原声能定位、且不会跨过相邻起音中点时，允许修正短句内部的抢拍。
        if (0 < i < len(notes) - 1 and note.start - notes[i - 1].end <= .6
                and has_onset(raw, candidate, .04) and not has_onset(raw, note, .04)):
            spacing = min(times[i + 1] - times[i], times[i] - times[i - 1])
            if abs(start - note.start) <= min(.15, spacing / 2):
                proposed[i] = start
        if has_onset(raw, note, .055):
            continue
        left = bisect_left(times, note.start - 2.5)
        right = bisect_right(times, note.start + 2.5)
        local = [j for j in range(left, right) if j in pairs and j != i]
        if len(local) < 4:
            continue
        shift = median(pairs[j].start - times[j] for j in local)
        end = min(candidate.end, times[i + 1]) if i + 1 < len(times) else candidate.end
        if (i in confirmed and abs(shift) >= .08 and abs(start - note.start - shift) <= .05
                and (not i or start > direct[i - 1] + .04) and end - start >= .04):
            direct[i] = start
            proposed.pop(i, None)
            continue

        # 保留长休止后的首音及原声支持的起音。相邻锚点要明显优于原位置。
        if not i or note.start - notes[i - 1].end > .6 or has_onset(raw, note, .08):
            continue
        anchors = [pairs[j].start - times[j] for j in local if j in confirmed]
        if len(anchors) < max(4, sum(j in original for j in local) + 2):
            continue
        shift = median(anchors)
        if abs(shift) < .05 or abs(start - note.start - shift) >= .06:
            continue
        if sum(abs(offset - shift) < .06 for offset in anchors) >= .65 * len(anchors):
            proposed[i] = start
    return direct, proposed


def _align_solo(notes, pairs, raw):
    """按乐句整体校时，避免逐个移动挤掉快速相邻音；保留原有连奏和休止。"""
    starts, proposed = _phrase_shift(notes, pairs, raw)
    # 只撤销间距冲突处的推断，每次至少减少一个候选，不撤销原声直接确认的校时。
    while proposed:
        conflicts = set()
        for i in proposed:
            for j in (i - 1, i):
                if j < 0 or j + 1 >= len(notes):
                    continue
                gap = proposed.get(j + 1, starts[j + 1]) - proposed.get(j, starts[j])
                if gap < .5 * (notes[j + 1].start - notes[j].start):
                    conflicts.update((j, j + 1))
        if not conflicts:
            break
        for i in conflicts:
            proposed.pop(i, None)
    for i, start in proposed.items():
        starts[i] = start

    output = []
    for i, (note, start) in enumerate(zip(notes, starts)):
        end = note.end + (start - note.start)
        if i + 1 < len(notes):
            gap = notes[i + 1].start - note.end
            if abs(gap) <= .02 and start != note.start:
                end = starts[i + 1] - gap
            else:
                end = min(end, starts[i + 1] - min(0., gap))
        output.append(replace(note, start=start, end=end))
    return output


def _fill_solo_gaps(notes, guide, pairs, raw, backing):
    """只在已经确认的独奏内部补缺，原有音符的起止和力度均不改动。"""
    used = {id(n) for n in pairs.values()}
    onsets = index_onsets((n.pitch, n.start) for n in notes)
    starts = [n.start for n in notes]
    sounding_until = list(accumulate((n.end for n in notes), max))
    additions = []
    for candidate in guide:
        if id(candidate) in used or not has_onset(raw, candidate, .05):
            continue
        if has_onset(onsets, candidate, .15) or has_onset(backing, candidate, .05):
            continue
        i = bisect_left(starts, candidate.start)
        if not 0 < i < len(notes) or (i - 1 not in pairs and i not in pairs):
            continue
        left, right = notes[i - 1], notes[i]
        if right.start - left.end > 1. or candidate.start < sounding_until[i - 1]:
            continue
        if additions and additions[-1].start > left.start:
            left = additions[-1]
        if candidate.start < left.end or candidate.start - left.start < .08:
            continue
        end = min(candidate.end, right.start)
        if end - candidate.start < .08:
            continue
        # 按邻音限制速写力度，避免单颗补音突兀地跳到前景。
        velocity = min(candidate.velocity, max(left.velocity, right.velocity))
        additions.append(replace(candidate, end=end, velocity=velocity))
    return sorted(notes + additions, key=lambda n: n.start)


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
    sketch = [t for t in load_guide() if t.notes and not t.is_drum and not t.default_muted]
    leads = [t for t in sketch if not (t.program < 8 or 32 <= t.program < 40)]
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
    backing = index_onsets((n.pitch, n.start) for t in sketch if t is not leads[0] for n in t.notes)
    aligned = _fill_solo_gaps(aligned, guide, pairs, raw, backing)
    # 多轨合成一个 MIDI 通道后，同键重叠会导致提前释放。遇到这种齐奏保留原轨。
    ends = {}
    for n in aligned:
        if ends.get(n.pitch, 0) > n.start:
            return tracks
        ends[n.pitch] = n.end
    solo = replace(parts[0], name=GM_NAMES[program], program=program, notes=aligned)
    removed = {id(t) for t in parts}
    return [t for t in tracks if id(t) not in removed] + [solo]
