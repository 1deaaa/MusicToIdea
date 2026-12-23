"""按原声起音校准其他伴奏，保留分轨的和弦间距和同键重奏。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from statistics import median

from .recovery import has_onset, index_onsets


def pair_onsets(notes, guide, tolerance):
    """允许分轨的起音成段偏移，重复音只认距离最近的一对一匹配。"""
    by_pitch = defaultdict(list)
    for n in sorted(guide, key=lambda n: n.start):
        by_pitch[n.pitch].append(n)
    starts = {k: [n.start for n in group] for k, group in by_pitch.items()}
    edges = []
    for i, n in enumerate(notes):
        times = starts.get(n.pitch, ())
        for j in range(bisect_left(times, n.start - tolerance), bisect_right(times, n.start + tolerance)):
            edges.append((abs(times[j] - n.start), i, j))
    pairs = {}
    used = set()
    for _, i, j in sorted(edges):
        pitch = notes[i].pitch
        if i not in pairs and (pitch, j) not in used:
            pairs[i] = by_pitch[pitch][j]
            used.add((pitch, j))
    return pairs


def protect_spacing(times, starts, anchors):
    """保留至少一半原起音间距。原声确认的音可部分移动，推断冲突则退回原位。"""
    # 前移时为左邻音保留原位，反向处理后移时即可使用右邻音的最终位置。
    for i in range(1, len(times)):
        if starts[i] < times[i]:
            limit = min(starts[i - 1], times[i - 1]) + .5 * (times[i] - times[i - 1])
            if starts[i] < limit:
                starts[i] = limit if i in anchors else times[i]
    for i in reversed(range(len(times) - 1)):
        if starts[i] > times[i]:
            limit = starts[i + 1] - .5 * (times[i + 1] - times[i])
            if starts[i] > limit:
                starts[i] = limit if i in anchors else times[i]
    return starts


def _chord_offsets(groups, matches):
    """同一和弦只投一票，避免一次密集和弦被视为整句错位。"""
    times = [group[0].start for group in groups]
    shifts = []
    for group in groups:
        offsets = [matches[id(n)].start - n.start for n in group if id(n) in matches]
        # 至少一半和弦音能独立配对，防止单个串音带动整组。
        supported = 2 * len(offsets) >= len(group) and max(offsets) - min(offsets) <= .07
        shifts.append(median(offsets) if supported else None)

    starts = times.copy()
    confirmed = set()
    for i, shift in enumerate(shifts):
        if shift is None or abs(shift) < .03:
            continue
        left = bisect_left(times, times[i] - 2.5)
        right = bisect_right(times, times[i] + 2.5)
        votes = [d for d in shifts[left:right] if d is not None and abs(d - shift) < .065]
        if len(votes) >= max(3, .35 * (right - left)) and abs(median(votes)) >= .04:
            # 缓起音的检测点常在可听音头之前，向前校正时留出 20 ms。
            starts[i] = max(0., times[i] + shift + (.02 if shift < 0 else 0.))
            confirmed.add(i)
    protect_spacing(times, starts, confirmed)
    return [start - t for start, t in zip(starts, times)]


def _restore_staccato(track, groups, matches, changed):
    """连续几次短奏才收尾。管乐气声和合成器衰减容易使检测器过早报停。"""
    if not (0 <= track.program < 8 or 40 <= track.program < 52):
        return
    attacks = []
    candidates = []
    for group in groups:
        chord = []
        for original in group:
            event = matches.get(id(original))
            if not event or getattr(event, "confidence", 0.) < .5:
                continue
            note = changed.get(id(original), original)
            if abs(event.start - note.start) > .05:
                continue
            short = event.end - note.start
            duration = note.end - note.start
            # 保留本就是短奏的音符和长和弦，只接受至少一倍的时值分歧。
            if .03 <= short <= .12 and max(.13, 2 * short) <= duration <= .45:
                chord.append((id(original), note, event.end))
        if chord:
            attacks.append(group[0].start)
            candidates.append(chord)
    for time, chord in zip(attacks, candidates):
        if bisect_right(attacks, time + 3.) - bisect_left(attacks, time - 3.) >= 3:
            for key, note, end in chord:
                changed[key] = replace(note, end=end)


def _align_part(track, matches):
    groups = []
    for note in sorted(track.notes, key=lambda n: n.start):
        if not groups or note.start - groups[-1][0].start > .035:
            groups.append([])
        groups[-1].append(note)
    offsets = _chord_offsets(groups, matches)
    changed = {}
    previous = {}
    last_start = -1.
    for group, shift in zip(groups, offsets):
        for note in group:
            start = note.start + shift
            # 密集琶音的组尾有可能越过下一组首音。
            if start < last_start:
                return track
            last_start = start
            end = note.end
            event = matches.get(id(note))
            if shift and event and abs(event.start - start) < .045 and abs(event.end - end) < .2:
                end = event.end
            prior = previous.get(note.pitch)
            if prior is not None:
                # 原谱有同键叠奏时不改该轨。校时造成的提前重奏只收齐前音。
                if prior.end > note.start + .001:
                    return track
                last = changed.get(id(prior), prior)
                if last.end > start and (shift or last is not prior):
                    if start - last.start < .025:
                        return track
                    changed[id(prior)] = replace(last, end=start)
            if shift:
                changed[id(note)] = replace(note, start=start, end=max(start + .03, end))
            previous[note.pitch] = note
    _restore_staccato(track, groups, matches, changed)
    if not changed:
        return track
    return replace(track, notes=[changed.get(id(n), n) for n in track.notes])


def align_accompaniment(tracks, mix):
    """合谱后只校时其他伴奏。专轨和已有演奏控制的声部保留原时间轴。"""
    targets = {i for i, t in enumerate(tracks) if t.role == "other" and len(t.notes) >= 12
               and not (t.default_muted or t.is_drum or t.pitch_bends or t.control_changes)}
    if not targets or not mix:
        return tracks
    backing = index_onsets((n.pitch, n.start) for i, t in enumerate(tracks)
                           if i not in targets and not t.is_drum and not t.default_muted for n in t.notes)
    guide = [n for n in mix if not has_onset(backing, n, .05)]
    notes = [n for i, t in enumerate(tracks) if i in targets for n in t.notes]
    paired = pair_onsets(notes, guide, .18)
    matches = {id(notes[i]): event for i, event in paired.items()}
    return [_align_part(t, matches) if i in targets else t for i, t in enumerate(tracks)]
