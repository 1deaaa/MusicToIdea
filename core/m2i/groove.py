"""在同一时间轴上匹配两个声部的起音，不补拍、不量化到固定网格。"""

from bisect import bisect_left
from collections import defaultdict
from statistics import median


def _groups(notes):
    groups = []
    for n in sorted(notes, key=lambda x: x.start):
        if (not groups or n.start - groups[-1][0].start > 0.012
                or any(x.pitch == n.pitch for x in groups[-1])):
            groups.append([])
        groups[-1].append(n)
    return groups


def _nearest(times, t, limit):
    i = bisect_left(times, t)
    candidates = sorted((abs(times[j] - t), j) for j in (i - 1, i) if 0 <= j < len(times))
    if not candidates or candidates[0][0] > limit:
        return None
    if len(candidates) == 2 and candidates[1][0] - candidates[0][0] < 0.008:
        return None
    return candidates[0][1]


def match_groove(track, chosen, reference, *, strength=0.6, velocity_strength=0, window_ms=65):
    """双向最近邻匹配，和弦整体平移，原有重音差和音长保留。"""
    targets, guides = _groups(chosen), _groups(reference)
    times = [g[0].start for g in targets]
    anchors = [g[0].start for g in guides]
    pairs = []
    limit = window_ms / 1000
    for i, start in enumerate(times):
        j = _nearest(anchors, start, limit)
        if j is not None and _nearest(times, anchors[j], limit) == i:
            pairs.append((i, j))

    # 同音前后都是硬边界，未圈选的音也参与保护。遇到原有交叠不移动。
    bounds = {id(n): [-n.start, float("inf")] for n in chosen}
    by_pitch = defaultdict(list)
    for n in track.notes:
        by_pitch[n.pitch].append(n)
    for notes in by_pitch.values():
        notes.sort(key=lambda n: n.start)
        for prev, nxt in zip(notes, notes[1:]):
            gap = max(0, nxt.start - prev.end - 0.002)
            if id(prev) in bounds:
                bounds[id(prev)][1] = gap / (2 if id(nxt) in bounds else 1)
            if id(nxt) in bounds:
                bounds[id(nxt)][0] = -gap / (2 if id(prev) in bounds else 1)

    levels = [max(n.velocity for n in guides[j]) for _, j in pairs]
    center = median(levels) if levels else 0
    changed = limited = 0
    before_ms, after_ms = [], []
    for (i, j), level in zip(pairs, levels):
        group = targets[i]
        early = max(bounds[id(n)][0] for n in group)
        late = min(bounds[id(n)][1] for n in group)
        # 前后快速音各自最多移动间隔的四成，保留装饰音的先后。
        if i:
            early = max(early, (times[i-1] - times[i]) * 0.4)
        if i+1 < len(times):
            late = min(late, (times[i+1] - group[-1].start) * 0.4)
        shift = (anchors[j] - times[i]) * strength
        dt = max(early, min(late, shift))
        limited += int(abs(dt - shift) > 1e-6)
        # 目标晚于参考为正，分开报告方向与绝对误差，避免正负抵消。
        before_ms.append(1000 * (times[i] - anchors[j]))
        after_ms.append(1000 * (times[i] + dt - anchors[j]))
        dv = round(max(-16, min(16, level - center)) * velocity_strength)
        for n in group:
            v = max(1, min(127, n.velocity + dv))
            changed += int(dt != 0 or v != n.velocity)
            n.start += dt
            n.end += dt
            n.velocity = v
    report = dict(matched=len(pairs), groups=len(targets), limited=limited)
    if pairs:
        report.update(
            median_lag_ms=round(median(before_ms), 2),
            median_abs_before_ms=round(median(map(abs, before_ms)), 2),
            median_abs_after_ms=round(median(map(abs, after_ms)), 2),
        )
    return changed, report
