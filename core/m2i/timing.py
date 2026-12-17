"""在原声秒轴与四分音符拍位之间进行可审计的时间调整。"""
from dataclasses import replace
from math import floor, isfinite

from .theory import bar_quarters, beats_to_time, time_to_beats


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("时间参数须为有限数值")
    return value


def anchor_grid(grid, anchors, tail_bpm=None):
    """将小节起点映射到原声秒数，保留变拍号。首小节固定在零秒。"""
    if not isinstance(anchors, list) or not anchors:
        raise ValueError("anchors 须为非空的 [小节号, 秒数] 数组")
    changes = []
    q = seconds = 0.
    for row in anchors:
        if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or row[0] < 2:
            raise ValueError("第 1 小节固定在 0 秒，锚点请从第 2 小节起指定")
        next_q = bar_quarters(row[0], 1, grid)
        next_sec = _number(row[1])
        if next_q <= q or next_sec <= seconds:
            raise ValueError("小节和秒数都须严格递增")
        bpm = 60 * (next_q - q) / (next_sec - seconds)
        if not 20 <= bpm <= 300:
            raise ValueError("锚点间速度超出 20–300 BPM，请检查小节号及时间")
        changes.append((seconds, bpm))
        q, seconds = next_q, next_sec
    if tail_bpm is None:
        tail_bpm = grid.bpm
        for start, rate in grid.tempo_changes:
            if start <= seconds:
                tail_bpm = rate
        tail = [(t, b) for t, b in grid.tempo_changes if t > seconds]
    else:
        tail = []
    if not 20 <= _number(tail_bpm) <= 300:
        raise ValueError("尾段速度须为 20–300 BPM")
    changes.extend([(seconds, tail_bpm), *tail])
    return replace(grid, bpm=changes[0][1], steady=False, tempo_changes=tuple(changes),
                   source="m2i_anchors")


def make_shift(grid, op):
    if ("milliseconds" in op) == ("beats_delta" in op):
        raise ValueError("请指定 milliseconds 或 beats_delta 其中一项")
    beats = "beats_delta" in op
    delta = _number(op["beats_delta"] if beats else op["milliseconds"]) / (1 if beats else 1000)

    def shift(t):
        value = time_to_beats(t, grid) if beats else t
        if value + delta < -1e-8:
            raise ValueError(f"平移会把 {t:.4f} 秒的事件移到零秒前，请缩小偏移或调整网格")
        result = max(0., value + delta)
        return beats_to_time(result, grid) if beats else result

    return shift


def retime_notes(track, notes, op, grid):
    quantize = op["op"] == "quantize_notes"
    if quantize:
        subdivision = op.get("subdivision")
        if type(subdivision) is not int or not 1 <= subdivision <= 32:
            raise ValueError("subdivision 为每四分音符的等分数，取 1–32")
        strength = op.get("strength", 1)
    else:
        shift = make_shift(grid, op)
    changed = 0
    before = {id(n): (n.start, n.end) for n in track.notes}
    for n in notes:
        if quantize:
            q = time_to_beats(n.start, grid)
            target = beats_to_time(floor(q * subdivision + .5) / subdivision, grid)
            offset = (target - n.start) * strength
            n.start += offset
            n.end += offset
        else:
            n.start, n.end = shift(n.start), shift(n.end)
        if n.end - n.start < .01 - 1e-8:
            raise ValueError("调整后音长小于 10 毫秒")
        changed += (n.start, n.end) != before[id(n)]
    track.notes.sort(key=lambda n: (n.start, n.pitch))
    last = {}
    for n in track.notes:
        prev = last.get(n.pitch)
        if prev and n.start < prev.end - 1e-8:
            a, b = before[id(prev)]
            c, d = before[id(n)]
            if min(b, d) - max(a, c) < min(prev.end, n.end) - n.start - 1e-8:
                raise ValueError(f"调整会造成同键重叠（{track.name}，音高 {n.pitch}），请缩小范围或强度")
        if not prev or prev.end < n.end:
            last[n.pitch] = n
    return changed


def shift_score(tracks, grid, op):
    shift = make_shift(grid, op)
    for track in tracks:
        for note in track.notes:
            note.start, note.end = shift(note.start), shift(note.end)
            if note.end - note.start < .01 - 1e-8:
                raise ValueError("平移后音长小于 10 毫秒")
        for cc in track.control_changes:
            cc.time = shift(cc.time)
        track.pitch_bends = [(shift(t), value) for t, value in track.pitch_bends]
    return sum(len(t.notes) for t in tracks)
