"""复核连续拨弦的时序和铜管反复乐句的缺音。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from statistics import median

import numpy as np

from ..accompaniment import pair_onsets
from ..recovery import PitchTimeline, has_onset, index_onsets


def _runs(notes):
    by_pitch = defaultdict(list)
    for i, row in enumerate(notes):
        if row[3] // 8 in (3, 4):
            by_pitch[row[4], row[1]].append(i)
    for indices in by_pitch.values():
        if len(indices) < 4:
            continue
        gaps = np.diff(notes[indices, 0])
        cuts = np.flatnonzero((gaps < 0.09) | (gaps > 0.42)) + 1
        for run in np.split(np.asarray(indices), cuts):
            if len(run) >= 4:
                # 同一轮指可能延续数十次，错位只出现在其中几拍。
                yield from np.array_split(run, (len(run) + 7) // 8)


def _anchors(starts, raw, guide):
    """在原声与速写共同支持的起音中，查找持续数次的稳定时差。"""
    if len(raw) < 3 or len(guide) < 3:
        return
    raw = raw[np.min(abs(raw[:, 0, None] - guide[:, 0]), axis=1) < 0.035]
    if len(raw) < 3:
        return
    delta = raw[:, 0] - starts[:, None]
    best = None
    for lag_ms in range(-90, 91, 10):
        distance = np.abs(delta - lag_ms / 1000)
        idx = distance.argmin(axis=1)
        errors = distance.min(axis=1)
        agreed = errors < 0.018
        # 同样多的起音支持两种对齐时，优先保留原节奏。
        rank = (agreed.sum(), -abs(lag_ms))
        if best is None or rank > best[0]:
            best = rank, agreed, idx
    (count, _), agreed, idx = best
    if count < max(3, len(starts) * 0.65):
        return
    offsets = raw[idx[agreed], 0] - starts[agreed]
    if abs(np.median(offsets)) < 0.032:
        return
    return agreed, raw[idx[agreed]]


def sync_repeats(b, out, hidden, raw, guide, event, tone):
    for run in _runs(b):
        pitch = b[run[0], 1]
        family = int(b[run[0], 3] // 8)
        source = raw[raw[:, 1] == pitch]
        sketch = guide[(guide[:, 1] == pitch) & (guide[:, 3] // 8 == family)]
        anchors = _anchors(b[run, 0], source, sketch)
        if anchors is None:
            continue
        agreed, hits = anchors
        # 校正不能跨过同轨上一组或下一组的触键。原声本来就支持的音也不移。
        same = np.flatnonzero((b[:, 1] == pitch) & (b[:, 4] == b[run[0], 4]))
        for i, hit in zip(run[agreed], hits):
            if hidden[i] or out[i, 3] // 8 != family:
                continue
            if np.any(abs(source[:, 0] - b[i, 0]) < 0.02):
                continue
            if np.any(out[same[same < i], 0] >= hit[0] - 0.015) or np.any(
                out[same[same > i], 0] <= hit[0] + 0.015
            ):
                continue
            out[i, 0] = hit[0]
            out[i, 2] = max(hit[0] + 0.025, min(hit[2], hit[0] + 0.45))
            # 起音重合不等于串音。两种声学判断都排除键盘时才隔离短促的重影。
            twins = np.flatnonzero(
                (b[:, 3] // 8 == 0)
                & (b[:, 1] == pitch)
                & (abs(b[:, 0] - hit[0]) < 0.032)
            )
            for j in twins:
                if (
                    b[j, 2] - b[j, 0] < 0.15
                    and event[j, 0] < 0.12
                    and event[j, family] > 0.65
                    and tone[j, 0] < 0.35
                    and tone[j, family] > 0.6
                    and out[j, 3] == b[j, 3]
                ):
                    hidden[j] = True


def _confirmed_repeat(guide, starts, anchors, confirmed, note):
    """原位速写和另外一次演奏逐音对齐，对照处还必须有分轨支持。"""
    lo = bisect_left(starts, note.start - 1)
    hi = bisect_left(starts, note.start + 1)
    line = guide[lo:hi]
    if not 12 <= len(line) <= 128 or len({n.pitch for n in line}) < 3:
        return False
    if not any(n.pitch != note.pitch and abs(n.start - note.start) < .06 for n in line):
        return False
    # 限制同音反复的搜索成本，两个窗口不能重叠。
    times = anchors[note.pitch]
    i = bisect_left(times, note.start)
    for t in times[max(0, i - 16):i + 16]:
        if abs(t - note.start) < 2:
            continue
        delta = t - note.start
        l = bisect_left(starts, t - 1.06)
        r = bisect_right(starts, t + 1.06)
        if r - l > 160:
            continue
        shifted = [replace(n, start=n.start + delta, end=n.end + delta) for n in line]
        pairs = pair_onsets(shifted, guide[l:r], .06)
        if len(pairs) >= .7 * len(line) and sum(id(n) in confirmed for n in pairs.values()) >= 6:
            return True
    return False


def _reed_fragments(tracks, sketch, guide, starts, anchors, confirmed, occupied):
    """仅当一条簧管轨反复接走铜管和弦的高声部时，才提议改归属。"""
    reeds = index_onsets(
        (n.pitch, n.start) for t in sketch if not t.is_drum and t.program // 8 == 8 for n in t.notes
    )
    for i, track in enumerate(tracks):
        if (track.is_drum or track.default_muted or track.role != "other" or track.program // 8 != 8
                or track.pitch_bends or track.control_changes or len(track.notes) < 12):
            continue
        high = np.percentile([n.pitch for n in track.notes], 75)
        hits = []
        for j, n in pair_onsets(track.notes, guide, .1).items():
            note = track.notes[j]
            if note.pitch < high or id(n) in confirmed or has_onset(reeds, note, .1):
                continue
            if not occupied.single_voice(note.pitch, note.start):
                continue
            times = occupied.starts[note.pitch]
            after = bisect_right(times, note.start + .08)
            if after < len(times) and times[after] < note.end:
                continue
            if _confirmed_repeat(guide, starts, anchors, confirmed, n):
                hits.append((i, j))
        # 同音齐奏时也可能被速写合为一音。孤立的高音保留原演奏。
        if 3 <= len(hits) < len(track.notes):
            yield from hits


def repeated_brass(tracks, mix, sketch, cancel):
    """用同曲反复复核铜管和弦的缺音与错归，补回的音不参与投票。"""
    groups = defaultdict(list)
    for track in sketch:
        if not track.is_drum and not track.default_muted and 56 <= track.program < 64:
            groups[track.program].extend(track.notes)
    if not groups or not mix:
        return tracks
    active = [n for t in tracks if not t.is_drum and not t.default_muted for n in t.notes]
    occupied = PitchTimeline(n for t in tracks if not t.is_drum for n in t.notes)
    result = tracks
    votes = defaultdict(set)
    for program, notes in groups.items():
        if cancel:
            cancel()
        targets = [i for i, t in enumerate(tracks) if not t.is_drum and t.program == program
                   and not t.default_muted and t.role in ("other", "recovered") and t.notes]
        if not targets or len(notes) < 24:
            continue
        i = max(targets, key=lambda j: len(tracks[j].notes))
        target = tracks[i]
        if target.pitch_bends or target.control_changes:
            continue
        guide = sorted(notes, key=lambda n: n.start)
        starts = [n.start for n in guide]
        pairs = pair_onsets(guide, [n for j in targets for n in tracks[j].notes], .075)
        if len(pairs) < 12:
            continue
        confirmed = {id(guide[j]) for j in pairs}
        anchors = index_onsets((guide[j].pitch, starts[j]) for j in pairs)
        for key in _reed_fragments(tracks, sketch, guide, starts, anchors, confirmed, occupied):
            votes[key].add(i)
        scale = min(1., median(n.velocity / max(1, guide[j].velocity) for j, n in pairs.items()))
        # 速写的同一行有些音被分给了其他乐器，避免在相邻级进之间插入一次换色。
        conflict = index_onsets(
            (p, n.start) for j, n in pair_onsets(guide, active, .075).items() if j not in pairs
            for p in range(n.pitch - 2, n.pitch + 3)
        )
        raw = pair_onsets(guide, mix, .06)
        extra = []
        last = {}
        for j, n in enumerate(guide):
            if (j in pairs or j not in raw or raw[j].confidence < .5
                    or not .06 <= n.end - n.start <= .5):
                continue
            if occupied.overlaps(n.pitch, n.start - .025, n.end + .025) or has_onset(occupied.starts, n, .08):
                continue
            if has_onset(conflict, n, .55):
                continue
            if n.start < last.get(n.pitch, 0) or not _confirmed_repeat(guide, starts, anchors, confirmed, n):
                continue
            extra.append(replace(n, velocity=max(1, min(85, round(n.velocity * scale * .85)))))
            last[n.pitch] = n.end + .025
        if len(extra) >= 3:
            result = list(result)
            result[i] = replace(target, notes=sorted(target.notes + extra, key=lambda n: n.start))
            occupied = PitchTimeline(n for t in result if not t.is_drum for n in t.notes)
    if votes:
        # 直接接回原有铜管轨。多个乐器同时认领的音留在原处。
        moved = defaultdict(set)
        incoming = defaultdict(list)
        for (source, j), targets in votes.items():
            if len(targets) == 1:
                moved[source].add(j)
                incoming[next(iter(targets))].append(tracks[source].notes[j])
        if incoming:
            result = list(result)
            for i, indices in moved.items():
                kept = [n for j, n in enumerate(result[i].notes) if j not in indices]
                result[i] = replace(result[i], notes=kept)
            for i, part in incoming.items():
                notes = sorted(result[i].notes + part, key=lambda n: n.start)
                result[i] = replace(result[i], notes=notes)
    return result
