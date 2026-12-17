"""分轨独立检测到的拨弦音尾与已有声部对齐。"""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace


def align_offsets(tracks, candidates, *, guitar=False):
    """对同音高、近起音做一对一匹配，保留重拨、同度分轨与原始表情。"""
    by_pitch = defaultdict(list)
    for event in candidates:
        if event.confidence >= 0.5:
            by_pitch[event.pitch].append(event)
    times = {}
    for pitch, events in by_pitch.items():
        events.sort(key=lambda e: e.start)
        times[pitch] = [e.start for e in events]

    edges = []
    for i, track in enumerate(tracks):
        if (
            track.is_drum
            or track.default_muted
            or track.pitch_bends
            or any(c.number == 64 for c in track.control_changes)
        ):
            continue
        by_note = defaultdict(list)
        for j, note in enumerate(track.notes):
            by_note[note.pitch].append((note.start, j))
        for pitch, items in by_note.items():
            items.sort()
            starts = times.get(pitch, [])
            for k, (start, j) in enumerate(items):
                limit = items[k + 1][0] if k + 1 < len(items) else float("inf")
                for index in range(bisect_left(starts, start - 0.05), bisect_left(starts, start + 0.05)):
                    edges.append((abs(starts[index] - start), i, j, pitch, index, limit))

    used, paired = set(), set()
    result = list(tracks)
    count = 0
    for _, i, j, pitch, index, limit in sorted(edges):
        if (pitch, index) in used or (i, j) in paired:
            continue
        paired.add((i, j))
        used.add((pitch, index))
        note = tracks[i].notes[j]
        end = by_pitch[pitch][index].end
        # 吉他拨弦尾部有渐弱过程，两套检测的释放位置常有偏差。
        # 保留少量原时值，限制长尾离群值的影响，同音重拨仍以起音为界。
        if guitar and end < limit:
            end += max(-0.05, min(0.05, 0.15 * (note.end - end)))
        end = min(end, limit)
        if end - note.start < 0.04 or abs(end - note.end) < 0.025:
            continue
        if result[i] is tracks[i]:
            result[i] = replace(tracks[i], notes=list(tracks[i].notes))
        result[i].notes[j] = replace(note, end=end)
        count += 1
    return result, count
