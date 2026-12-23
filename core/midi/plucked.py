"""校准拨弦音尾，并从吉他分轨中找回连续重拨。"""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace

from .recovery import PitchTimeline, has_onset, index_onsets
from .schema import CanonicalNote

_MIN_CONFIDENCE = .5


def restore_guitar_repeats(tracks, candidates):
    """只在同轨前后两次已确认的拨弦之间补音，新音不参与下一次判断。"""
    cues = sorted((n for n in candidates if n.confidence >= _MIN_CONFIDENCE),
                  key=lambda n: (n.start, -n.confidence))
    evidence = index_onsets((n.pitch, n.start) for n in cues)
    rows = defaultdict(list)
    attacks = defaultdict(list)
    for i, track in enumerate(tracks):
        if track.is_drum or track.default_muted:
            continue
        for n in track.notes:
            rows[n.pitch].append((n, i))
            if has_onset(evidence, n, .05):
                attacks[i].append(n.start)
    for group in rows.values():
        group.sort(key=lambda row: row[0].start)
    for times in attacks.values():
        times.sort()
    sounding = PitchTimeline(n for group in rows.values() for n, _ in group)

    added = defaultdict(list)
    last_end = {}
    for cue in cues:
        if cue.confidence < .7 or cue.start < last_end.get(cue.pitch, 0):
            continue
        group = rows.get(cue.pitch, ())
        j = bisect_left(group, cue.start, key=lambda row: row[0].start)
        if not 0 < j < len(group):
            continue
        left, i = group[j - 1]
        right, other = group[j]
        track = tracks[i]
        if (i != other or not 24 <= track.program <= 31 or track.control_changes
                or track.pitch_bends or not has_onset(evidence, left, .05)
                or not has_onset(evidence, right, .05)):
            continue
        before, after = cue.start - left.start, right.start - cue.start
        if min(before, after) <= .08 or max(before, after) >= .8:
            continue
        # 不等分的节奏必须有同次扫弦的另一根弦作证。
        times = attacks[i]
        k = bisect_left(times, cue.start - .05)
        if abs(before - after) >= .045 and (k == len(times) or times[k] > cue.start + .05):
            continue
        # 不剪断长音或同度齐奏。校准音尾时保留的微小余量让给前一音。
        start = max(cue.start, left.end)
        end = min(cue.end, right.start)
        if start - cue.start > .04 or end - start < .10 or sounding.overlaps(cue.pitch, start, end):
            continue
        velocity = round((left.velocity + right.velocity) / 2)
        added[i].append(CanonicalNote(cue.pitch, start, end, velocity))
        last_end[cue.pitch] = end

    result = list(tracks)
    for i, extra in added.items():
        notes = sorted([*tracks[i].notes, *extra], key=lambda n: (n.start, n.pitch))
        result[i] = replace(tracks[i], notes=notes)
    return result, sum(map(len, added.values()))


def align_offsets(tracks, candidates, *, guitar=False):
    """对同音高、近起音做一对一匹配，保留重拨、同度分轨与原始表情。"""
    by_pitch = defaultdict(list)
    for event in candidates:
        if event.confidence >= _MIN_CONFIDENCE:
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
