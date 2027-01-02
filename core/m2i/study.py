"""乐段观测。只描述谱面上可复核的现象，不推断主副歌或风格好坏。"""

from collections import Counter, defaultdict
from heapq import nlargest

from .theory import (apply_pedal_to_note, bar_beat_to_time, compute_pedal_intervals,
                     meter_sections, pitch_to_name, time_to_bar_beat, time_to_beats)


def _signature(notes, grid, first, drum):
    # 保留拍型，弱化演奏微偏差。鼓件不做移调归一化。
    base = 0 if drum else min(n.pitch for n in notes)
    rows = []
    for n in notes:
        bar, beat = time_to_bar_beat(n.start, grid)
        duration = time_to_beats(n.end, grid) - time_to_beats(n.start, grid)
        rows.append((bar-first, round((beat-1)*12), round(duration*12), n.pitch-base))
    return tuple(sorted(rows)), base


def _repeat_groups(windows, grid, drum, size):
    exact, rhythms, contours = {}, {}, {}
    matches = defaultdict(dict)
    sections = list(meter_sections(grid))

    def meter(bar):
        return next((num, den) for start, _, num, den in reversed(sections) if start <= bar)

    for bar, notes in windows.items():
        shape, base = _signature(notes, grid, bar, drum)
        meters = tuple(meter(b) for b in range(bar, bar+size))
        first, pitch = exact.setdefault((meters, shape), (bar, base))
        if bar != first:
            matches[bar]["repeat"] = dict(first=first, semitones=base-pitch)
        rhythm = tuple(sorted(row[:3] for row in shape))
        reference = rhythms.setdefault((meters, rhythm), bar)
        if reference != bar:
            matches[bar]["rhythm_from"] = reference
        # 只对单线条比较音程序列，和弦的排列顺序并非独立旋律。
        if not drum and len(notes) >= 3 and all(a.end <= b.start+1e-6 for a, b in zip(notes, notes[1:])):
            intervals = tuple(b.pitch-a.pitch for a, b in zip(notes, notes[1:]))
            reference = contours.setdefault(intervals, bar)
            if reference != bar:
                matches[bar]["intervals_from"] = reference
    return matches


def _patterns(matches, size):
    """只返回最常见的几组及其起始位置，保留空白和不完整段的区别。"""
    groups = defaultdict(list)
    for bar, refs in matches.items():
        for kind, ref in refs.items():
            first = ref["first"] if kind == "repeat" else ref
            groups[kind, first].append(bar)
    result = []
    for (kind, first), bars in sorted(groups.items(), key=lambda g: -len(g[1])):
        positions = [first, *bars]
        longest = run = 1
        for a, b in zip(positions, positions[1:]):
            run = run+1 if b-a == size else 1
            longest = max(longest, run)
        result.append(dict(kind=kind, starts=positions, consecutive=longest))
    return result[:6]


def _overlaps(events, intervals, grid):
    """按发声交集定位音程，重叠起点已裁到查询范围，不能由此断言错音。"""
    counts = Counter()

    def pairs():
        active = []
        for start, end, track, pitch in sorted(events):
            active = [a for a in active if a[0] > start+1e-6]
            for tail, other, key in active:
                distance = abs(key-pitch)
                if distance % 12 in intervals:
                    counts[distance % 12] += 1
                    yield min(tail, end)-start, start, distance, [other, track], [key, pitch]
            active.append((end, track, pitch))

    examples = []
    for duration, start, distance, tracks, pitches in nlargest(12, pairs()):
        bar, beat = time_to_bar_beat(start, grid)
        examples.append(dict(bar=bar, beat=round(beat, 4), tracks=tracks, pitches=pitches,
                             semitones=distance, seconds=round(duration, 4)))
    return dict(counts=dict(counts), longest=examples,
                guide="按实际键长及估算踏板延音，含同轨，未展开弯音。长时重叠不一定需要修改。")


def study(tracks, grid, first, last, size, *, intervals=None):
    """按小节块压缩音符，在每个分界报告仍在发声的音。"""
    if not 1 <= first <= last or last-first >= 512 or not 1 <= size <= 32:
        raise ValueError("请指定连续 1–512 小节，每块 1–32 小节")
    starts = range(first, last+1, size)
    blocks = {b: dict(bars=[b, min(b+size-1, last)], parts=[], carry=[]) for b in starts}
    patterns = {}
    most_attacks = {}
    events = []
    left, right = (bar_beat_to_time(b, 1, grid) for b in (first, last+1))
    for index, tr in tracks.items():
        pedal = compute_pedal_intervals(tr.control_changes)
        windows = defaultdict(list)
        ordered = sorted(tr.notes, key=lambda n: (n.start, n.pitch))
        following = {}
        next_key = {}
        for note in reversed(ordered):
            following[id(note)] = next_key.get(note.pitch)
            next_key[note.pitch] = note.start
        for note in ordered:
            bar, _ = time_to_bar_beat(note.start, grid)
            if bar > last:
                break
            block = first + (bar-first)//size*size
            if bar >= first:
                windows[block].append(note)
            if tr.is_drum:
                continue
            end, _ = apply_pedal_to_note(note, pedal, next_same_pitch_start=following[id(note)])
            if intervals and end > left+1e-6 and note.start < right-1e-6:
                events.append((max(left, note.start), min(right, end), index, note.pitch))
            for boundary in range(max(first, block+size), last+1, size):
                t = bar_beat_to_time(boundary, 1, grid)
                if end <= t + 1e-6:
                    break
                blocks[boundary]["carry"].append(dict(track=index, pitch=note.pitch,
                    remaining_seconds=round(end-t, 4), pedal=note.end <= t))
        # 不把尾部残段与完整乐句作等长比较。
        full = {b: ns for b, ns in windows.items() if b+size-1 <= last}
        if full:
            peak = max(map(len, full.values()))
            most_attacks[index] = dict(count=peak, starts=[b for b, ns in full.items() if len(ns) == peak])
        repeats = _repeat_groups(full, grid, tr.is_drum, size)
        patterns[index] = _patterns(repeats, size)
        for bar, notes in windows.items():
            row = dict(track=index, count=len(notes),
                       velocity=round(sum(n.velocity for n in notes)/len(notes)))
            if tr.is_drum:
                row["hits"] = dict(Counter(n.pitch for n in notes).most_common(5))
            else:
                pitches = [n.pitch for n in notes]
                bounds = [min(pitches), max(pitches)]
                row.update(register=bounds, register_names=list(map(pitch_to_name, bounds)),
                           first_attack=pitch_to_name(pitches[0]), last_attack=pitch_to_name(pitches[-1]))
            row.update(repeats.get(bar, {}))
            blocks[bar]["parts"].append(row)
    data = dict(tracks={i: tr.name for i, tr in tracks.items()}, patterns=patterns,
                most_attacks=most_attacks, blocks=list(blocks.values()),
                guide="repeat 指相对小节拍位、时值和音高形状近似一致，忽略力度。first 是首次匹配块起点。"
                      "most_attacks 给各轨起音数最多的完整块及并列起始小节。块内 velocity 为平均力度。"
                      "rhythm_from 表示节奏复用，intervals_from 表示单线音程序列复用。"
                      "carry 为跨入块首的延音。register_names 是本块最低和最高音。"
                      "first_attack、last_attack 按时间和音高排序，表示首尾起音。")
    if intervals:
        data["overlaps"] = _overlaps(events, intervals, grid)
    return data
