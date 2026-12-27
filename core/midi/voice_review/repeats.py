"""用原声和速写共同确认连续拨弦的时序，避免把串入键盘轨的起音当作换色。"""

from collections import defaultdict

import numpy as np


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
