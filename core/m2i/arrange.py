"""在原和弦的时间范围与音级集合内生成伴奏候选。"""

from dataclasses import replace
from itertools import product

from .chord_layers import chord_groups
from .theory import beats_to_time, time_to_beats

STYLES = {"custom": "自定音型", "pedal": "低音保持 · 上声流动", "up": "上行分解", "wave": "往返分解", "pulse": "低音与和弦交替",
          "open": "开放排列", "smooth": "平稳连接"}


def _choices(notes, keep_top):
    """固定原低音，同一音最多移一个八度，不产生同键重叠。"""
    pitches = tuple(n.pitch for n in notes)
    if len(notes) > 6:
        return [pitches]
    pool = [[pitches[0]]]
    for i, p in enumerate(pitches[1:], 1):
        pool.append([q for q in (p-12, p, p+12) if pitches[0] < q <= min(127, pitches[-1]+12)
                     and (not keep_top or q <= pitches[-1] and (i != len(notes)-1 or q == p))])
    return sorted({tuple(sorted(row)) for row in product(*pool) if len(set(row)) == len(row)})


def _cost(pitches, source, style):
    movement = sum(abs(p-n.pitch) for p, n in zip(pitches, source))
    if style == "open":
        gaps = [b-a for a,b in zip(pitches,pitches[1:])]
        return 3*sum(max(0, 7-g) for g in gaps) + movement*.2 + max(0,pitches[-1]-pitches[0]-24)
    return movement*.18 + max(0, pitches[-1]-pitches[1]-12)


def _voice(blocks, style, keep_top):
    """动态规划整句上声部的移动代价，避免每个和弦单独找最近排列。"""
    previous = {(): 0}
    history = []
    for group in blocks:
        parents, costs = {}, {}
        for row in _choices(group, keep_top):
            def transition(old):
                if style == "open" or not old:
                    return previous[old]
                return previous[old] + sum(abs(a-b) for a,b in zip(old[:0:-1],row[:0:-1]))
            best = min(previous, key=transition)
            parents[row] = best
            costs[row] = transition(best) + _cost(row, group, style)
        history.append(parents)
        previous = costs
    result = []
    row = min(previous, key=previous.get)
    for parents in reversed(history):
        result.append(row)
        row = parents[row]
    return result[::-1]


def parse_pattern(text):
    tokens = [s.strip() for s in text.split(",")]
    if not 2 <= len(tokens) <= 32 or any(
        t not in {"low","high","inner","upper","all","rest"} for t in tokens
    ):
        raise ValueError("pattern 用逗号分隔 2–32 个位置，可用 low、high、inner、upper、all、rest")
    if tokens[0] not in {"low","all"} or not (
        {"upper","all"}.intersection(tokens) or {"inner","high"} <= set(tokens)
    ):
        raise ValueError("从 low 或 all 起步，使用 upper、all 或 inner 和 high 覆盖完整和弦")
    return tokens


def _rhythm(group, stop, grid, style, step, gate, pattern):
    start = time_to_beats(min(n.start for n in group), grid)
    end = time_to_beats(stop, grid)
    size = len(group)
    order = list(range(size))
    if style == "wave":
        order += order[-2:0:-1]
    # 用剩余时间容纳短和弦，保证每个和弦音至少出现一次。
    minimum = 2 if style == "pulse" else size
    if style == "custom":
        minimum = len(pattern)
        slots = {"low":[0], "high":[size-1], "inner":order[1:-1],
                 "upper":order[1:], "all":order, "rest":[]}
    if style == "pedal":
        order = order[1:]
        minimum = max(2, len(order))
    step = min(step, (end-start)/minimum)
    if step <= 0 or (end-start)/step > 1024:
        return None
    out = [replace(group[0], start=beats_to_time(start, grid), end=stop)] if style == "pedal" else []
    k = 0
    while start + k*step < end-1e-7:
        q = start + k*step
        if k >= minimum and end-q < step*.4:
            break
        a = beats_to_time(q, grid)
        b = min(stop, beats_to_time(q+min(step, end-q)*gate, grid))
        if b-a < .035:
            return None
        if style == "custom":
            indices = slots[pattern[k % minimum]]
        elif style == "pulse":
            indices = [0] if k%2 == 0 else range(1,size)
        else:
            indices = [order[k%len(order)]]
        out.extend(replace(group[i], start=a, end=b) for i in indices)
        k += 1
    return out if k >= minimum else None


def arrange(track, included, grid, style, *, chord_ms=35, step=.5, gate=.9, keep_top=False, pattern=None):
    """返回选区内的完整候选，单音和局部框选的和弦保持原样。"""
    if track.is_drum or style not in STYLES:
        raise ValueError("请选择非鼓轨和有效的伴奏方式")
    if not .125 <= step <= 4 or not .2 <= gate <= 1:
        raise ValueError("step 范围 0.125–4 个四分音符，gate 范围 0.2–1")
    tokens = parse_pattern(pattern or "") if style == "custom" else None
    groups = list(chord_groups(track.notes, chord_ms))
    result, blocks = [], []
    prior = {}
    last_end = {}
    for group in groups:
        for n in group:
            prior[id(n)] = last_end.get(n.pitch, 0)
            last_end[n.pitch] = max(prior[id(n)],n.end)
    stats = dict(changed=0, partial=0, singles=0, unsafe=0, unchanged=0)
    for i, group in enumerate(groups):
        selected = [n for n in group if id(n) in included]
        if not selected:
            continue
        if len(selected) != len(group) or len(group) < 2:
            stats["partial" if len(group)>1 else "singles"] += 1
            result.extend(selected)
            continue
        stop = max(n.end for n in group)
        if i+1 < len(groups):
            stop = min(stop, groups[i+1][0].start)
        if stop-group[0].start < .1 or min(n.end for n in group) < group[0].start + .5*(stop-group[0].start):
            stats["unsafe"] += 1
            result.extend(group)
            continue
        ordered = sorted(group, key=lambda n:n.pitch)
        if any(prior[id(n)] > group[0].start for n in group):
            result.extend(group)
            stats["unsafe"] += 1
            continue
        if style in ("smooth", "open"):
            blocks.append(ordered)
            continue
        # 跨下一组仍持续的长音可能属于另一声部，不切掉它的尾音。
        if any(n.end > stop + .035 for n in group):
            stats["unsafe"] += 1
            result.extend(group)
            continue
        phrase = _rhythm(ordered, stop, grid, style, step, gate, tokens)
        if phrase is None:
            stats["unsafe"] += 1
            result.extend(group)
        else:
            stats["changed"] += 1
            result.extend(phrase)
    reserved = {}
    for n in track.notes:
        reserved.setdefault(n.pitch, []).append(n)
    for group, pitches in zip(blocks, _voice(blocks, style, keep_top)):
        if tuple(n.pitch for n in group) == pitches:
            stats["unchanged"] += 1
            result.extend(group)
            continue
        # 每个音仍携带原音级的力度和时值。
        pending = list(group)
        proposed = []
        for p in pitches:
            n = min((n for n in pending if (n.pitch-p)%12 == 0), key=lambda n:abs(n.pitch-p))
            pending.remove(n)
            proposed.append(replace(n, pitch=p))
        members = {id(n) for n in group}
        if any(id(old) not in members and old.start < n.end and old.end > n.start
               for n in proposed for old in reserved.get(n.pitch, ())):
            stats["unsafe"] += 1
            result.extend(group)
            continue
        for n in proposed:
            reserved.setdefault(n.pitch, []).append(n)
        result.extend(proposed)
        stats["changed"] += 1
    return sorted(result, key=lambda n:(n.start,n.pitch)), stats
