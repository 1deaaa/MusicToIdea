"""校准拨弦音尾，复核吉他重拨、扫弦缺音与贝斯切窗漏音。"""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import accumulate
from statistics import median

import numpy as np

from .recovery import PitchTimeline, has_onset, index_onsets
from .schema import CanonicalNote

_MIN_CONFIDENCE = .5


def _plain_bass(tracks):
    if len(tracks) != 1:
        return None
    track = tracks[0]
    if (track.is_drum or track.default_muted or track.control_changes or track.pitch_bends
            or not 32 <= track.program < 40):
        return None
    return track


def _continuous_cycles(wave, note):
    """在 16 kHz 分轨上检查接缝两侧各 60 毫秒，重拨通常会打断相位或改变响度。"""
    period = round(16000 / (440 * 2 ** ((note.pitch - 69) / 12)))
    centers = round(note.start * 16000) + np.arange(-960, 961, 80)
    if centers[0] < 2 * period or centers[-1] + period > len(wave):
        return False
    indices = centers[:, None] + np.arange(-period, period)
    frames = wave[indices]
    power = np.mean(frames ** 2, axis=1)
    if power.min() < 1e-8 or power.max() > power.min() * 10 ** (1.4 / 10):
        return False
    # 每个短窗相对前一周期的残差都应比信号弱至少 15 dB。
    residual = np.mean((frames - wave[indices - period]) ** 2, axis=1)
    return bool(np.all(residual < power * 10 ** (-15 / 10)))


def join_bass_ties(tracks, candidates, wave):
    """只接回被拆开的持续低音。第二路哪怕只报出很弱的重拨也保留原谱。"""
    track = _plain_bass(tracks)
    if track is None or len(track.notes) < 2:
        return tracks, 0
    cues = sorted(candidates, key=lambda c: c.start)
    attacks = index_onsets((c.pitch, c.start) for c in cues)
    notes = sorted(track.notes, key=lambda n: n.start)
    releases = list(accumulate((n.end for n in notes), max))
    result = [notes[0]]
    for i, note in enumerate(notes[1:], 1):
        left = result[-1]
        result.append(note)
        if (left.pitch != note.pitch or not 28 <= note.pitch <= 62
                or not 0 <= note.start - left.end <= .035
                or left.end - left.start < .15 or note.end - note.start < .12
                or has_onset(attacks, note, .07)):
            continue
        # 接缝窗口内还有别的音时，周期可能属于另一根弦。
        if ((i > 1 and releases[i - 2] > note.start - .06)
                or (i + 1 < len(notes) and notes[i + 1].start < note.start + .06)):
            continue
        lo = bisect_left(cues, left.start - .06, key=lambda c: c.start)
        hi = bisect_right(cues, left.start + .06, key=lambda c: c.start)
        held = any(c.pitch == left.pitch and c.confidence >= _MIN_CONFIDENCE
                   and c.end > note.start + .08 for c in cues[lo:hi])
        if held and _continuous_cycles(wave, note):
            result[-2:] = [replace(left, end=note.end)]
    if len(result) == len(notes):
        return tracks, 0
    return [replace(track, notes=result)], len(notes) - len(result)


def restore_bass_gaps(tracks, candidates, *, chunk_sec):
    """只补切窗处恰好缺一音的单线贝斯，已发声的长音、休止和复音不拆。"""
    track = _plain_bass(tracks)
    if track is None:
        return tracks, 0
    notes = sorted(track.notes, key=lambda n: n.start)
    releases = list(accumulate((n.end for n in notes), max))
    cues = [c for c in candidates if c.confidence >= _MIN_CONFIDENCE]
    evidence = index_onsets((c.pitch, c.start) for c in cues)
    boundaries = defaultdict(list)
    for cue in cues:
        cut = round(cue.start / chunk_sec) * chunk_sec
        if cut > 0 and abs(cue.start - cut) <= .07:
            boundaries[cut].append(cue)
    extra = []
    for group in boundaries.values():
        # 同一切点出现多个音高时不猜测根音。
        if len(group) != 1:
            continue
        cue = group[0]
        if cue.confidence < .65 or not 28 <= cue.pitch <= 62:
            continue
        j = bisect_left(notes, cue.start, key=lambda n: n.start)
        if not 0 < j < len(notes):
            continue
        left, right = notes[j - 1], notes[j]
        if not (.08 <= cue.start - left.start and .10 <= right.start - cue.start <= .65
                and -.035 <= cue.start - left.end <= .10 and abs(cue.end - right.start) <= .085):
            continue
        if not (has_onset(evidence, left, .05) or has_onset(evidence, right, .05)):
            continue
        start = max(left.end, cue.start)
        end = min(right.start, cue.end)
        if end - start < .08 or releases[j - 1] > start:
            continue
        velocity = round((left.velocity + right.velocity) / 2)
        extra.append(CanonicalNote(cue.pitch, start, end, velocity))
    if not extra:
        return tracks, 0
    return [replace(track, notes=sorted(notes + extra, key=lambda n: n.start))], len(extra)


def _strums(tracks):
    """只认同一轨同时弹下的不同音高，不把两把吉他的并奏当作一种指法。"""
    events = sorted(
        ((n, i) for i, t in enumerate(tracks) if not t.is_drum and not t.default_muted
         for n in t.notes),
        key=lambda item: item[0].start,
    )
    left = 0
    release = 0.
    while left < len(events):
        first, i = events[left]
        right = bisect_right(events, first.start + .05, lo=left, key=lambda item: item[0].start)
        group = events[left:right]
        previous = release
        release = max(release, max(n.end for n, _ in group))
        left = right
        if not 2 <= len(group) <= 6 or any(index != i for _, index in group):
            continue
        track = tracks[i]
        if not 24 <= track.program < 32 or track.control_changes or track.pitch_bends:
            continue
        keys = tuple(sorted({n.pitch for n, _ in group}))
        if len(keys) == len(group):
            yield i, keys, [n for n, _ in group], previous


def _opening_strum(notes, previous, cues, occupied):
    """长休止后的第一扫偶尔整组漏掉。只接回下一扫逐弦确认的同一指法。"""
    start = notes[0].start
    if len(notes) < 3 or start - previous < .5:
        return []
    left = bisect_left(cues, start - 1.1, key=lambda c: c.start)
    right = bisect_left(cues, start - .10, lo=left, key=lambda c: c.start)
    # 重叠检测窗可能重复报告同一根弦，保留最早的真实拨弦时刻。
    attacks = {}
    for c in cues[left:right]:
        if c.end - c.start >= .10:
            attacks.setdefault(c.pitch, c)
    if attacks.keys() != {n.pitch for n in notes}:
        return []
    first = min(c.start for c in attacks.values())
    if not .20 <= start - first <= .80 or first - previous < .30:
        return []
    restored = []
    for n in notes:
        cue = attacks[n.pitch]
        end = min(cue.end, n.start)
        if (cue.start - first > .24 or end < n.start - .06
                or occupied.overlaps(n.pitch, cue.start, end)):
            return []
        restored.append(CanonicalNote(n.pitch, cue.start, end, n.velocity))
    return restored


def _missing_strums(tracks, cues, occupied):
    """复核开头漏掉的整组扫弦，以及和弦里漏掉的单根弦。"""
    strums = list(_strums(tracks))
    played = Counter((i, keys) for i, keys, _, _ in strums)
    ends = {}
    for i, keys, notes, previous in strums:
        for note in _opening_strum(notes, previous, cues, occupied):
            yield i, note
        if len(keys) >= 5:
            continue
        start = notes[0].start
        left = bisect_left(cues, start - .05, key=lambda c: c.start)
        right = bisect_right(cues, start + .05, key=lambda c: c.start)
        possible = []
        for cue in cues[left:right]:
            p = cue.pitch
            if cue.confidence < .65 or cue.end - cue.start < .10 or p in keys:
                continue
            # 不改最高音。密集扫弦也不向下扩张，避免把贝斯叠进吉他。
            if not 34 <= p < keys[-1] or (len(keys) == 4 and p < keys[0]):
                continue
            if played[i, tuple(sorted((*keys, p)))] < 2:
                continue
            if any(abs(n.end - cue.end) > .05 for n in notes):
                continue
            if cue.start < ends.get(p, 0) or occupied.overlaps(p, cue.start - .025, cue.end):
                continue
            possible.append(cue)
        if len(possible) == 1:
            cue = possible[0]
            ends[cue.pitch] = cue.end
            velocity = round(median(n.velocity for n in notes))
            yield i, CanonicalNote(cue.pitch, cue.start, cue.end, velocity)


def restore_guitar_repeats(tracks, candidates):
    """重拨与扫弦只使用原谱作证，已补回的音仅用于防重。"""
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

    if cues:
        if added:
            sounding = PitchTimeline(
                n for i, track in enumerate(tracks) if not track.is_drum and not track.default_muted
                for n in [*track.notes, *added.get(i, ())]
            )
        for i, note in _missing_strums(tracks, cues, sounding):
            added[i].append(note)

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
