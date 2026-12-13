"""按同时起音的和弦位置选音，不将顶音推定为旋律。"""


POSITIONS = ("top", "bottom", "inner", "outer")


def chord_groups(notes, tolerance_ms=35):
    """以首个起音为锚，要求发声重叠，避免连续短音串成一组。"""
    if type(tolerance_ms) is not int or not 0 <= tolerance_ms <= 150:
        raise ValueError("chord_ms 须为 0–150 毫秒整数")
    group = []
    pitches = set()
    end = 0
    for n in sorted(notes, key=lambda x: (x.start, x.pitch)):
        if group and (n.start > group[0].start + tolerance_ms / 1000 + 1e-9
                      or n.start >= end or n.pitch in pitches):
            yield group
            group = []
            pitches.clear()
        end = min(n.end, end) if group else n.end
        group.append(n)
        pitches.add(n.pitch)
    if group:
        yield group


def layer(group, position):
    if position not in POSITIONS:
        raise ValueError("请选择 top、bottom、inner 或 outer")
    if len(group) < 2:
        return []
    notes = sorted(group, key=lambda n: n.pitch)
    return {"top": notes[-1:], "bottom": notes[:1], "inner": notes[1:-1],
            "outer": [notes[0], notes[-1]]}[position]


def spread_chords(track, groups, allowed, spread_ms, strength):
    """以首音为锚重排起音，原音尾、力度不变，碰撞时整组跳过。"""
    previous = {}
    tails = {}
    for n in sorted(track.notes, key=lambda n: n.start):
        previous[id(n)] = tails.get(n.pitch, 0)
        tails[n.pitch] = max(previous[id(n)], n.end)
    stats = dict(groups=0, partial=0, unsafe=0, changed_groups=0)
    count = 0
    for i, group in enumerate(groups):
        if len(group) < 2 or not any(id(n) in allowed for n in group):
            continue
        stats["groups"] += 1
        if not all(id(n) in allowed for n in group):
            stats["partial"] += 1
            continue
        ordered = sorted(group, key=lambda n: n.pitch, reverse=spread_ms < 0)
        anchor = group[0].start
        limit = groups[i+1][0].start if i+1 < len(groups) else float("inf")
        changes = []
        for rank, n in enumerate(ordered):
            target = anchor + rank * abs(spread_ms) / (1000 * (len(group)-1))
            start = n.start + (target - n.start) * strength
            if start >= limit or start < previous[id(n)] or n.end - start < 0.015:
                stats["unsafe"] += 1
                break
            if abs(start - n.start) > 1e-8:
                changes.append((n, start))
        else:
            if changes:
                stats["changed_groups"] += 1
                count += len(changes)
                for n, start in changes:
                    n.start = start
    return count, stats
