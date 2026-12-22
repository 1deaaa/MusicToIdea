"""在专轨可靠时，复核其他伴奏中的第二条原声钢琴，不触碰有证据的同度音。"""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace


def review_piano(tracks, mix, side, *, before_fusion=None):
    """复用已有的中置、侧声道起音，仅在有独立钢琴专轨时生成可恢复的暂存记录。"""
    # 专轨起音是否可靠按拆分前的识别结果判断，齐奏保护仍看最终发声轨。
    sources = tracks if before_fusion is None else before_fusion
    primary = [
        t for t in sources if t.role == "piano" and t.program == 0 and not t.default_muted and not t.is_drum
    ]
    residual = [
        t for t in tracks if t.role == "other" and t.program == 0 and not t.default_muted and not t.is_drum
    ]
    if len(primary) != 1 or len(residual) != 1 or not mix:
        return tracks, []
    main, extra = primary[0], residual[0]
    if (
        len(main.notes) < 24
        or len(extra.notes) < 24
        or not extra.name
        or len(extra.name) > 256
        or extra.control_changes
        or extra.pitch_bends
        or sum(t.name == extra.name and t.program == 0 and not t.is_drum for t in tracks) != 1
    ):
        return tracks, []
    times = defaultdict(list)
    for events in (mix, side):
        for n in events:
            times[n.pitch].append(n.start)
    for values in times.values():
        values.sort()

    def supported(n):
        values = times[n.pitch]
        i = bisect_left(values, n.start - 0.1)
        return i < len(values) and values[i] <= n.start + 0.1

    if sum(map(supported, main.notes)) * 2 < len(main.notes):
        return tracks, []
    # 其他乐器同时起音可能是同度齐奏。仅保护，不用它们证明钢琴专轨可靠。
    for track in tracks:
        if track is not extra and not track.is_drum and not track.default_muted:
            for note in track.notes:
                times[note.pitch].append(note.start)
    for values in times.values():
        values.sort()
    # 原谱同键交叠时无法保证可恢复，保留整轨。
    ends = {}
    for n in sorted(extra.notes, key=lambda n: n.start):
        if n.start < ends.get(n.pitch, 0) - 0.001:
            return tracks, []
        ends[n.pitch] = n.end
    keep = []
    held = []
    for n in extra.notes:
        if supported(n) or not 0 <= n.start < n.end <= 86400 or not 1 <= n.velocity <= 127:
            keep.append(n)
        else:
            held.append(
                {
                    "source": extra.name,
                    "program": extra.program,
                    "pitch": n.pitch,
                    "start": n.start,
                    "end": n.end,
                    "velocity": n.velocity,
                    "mix": None,
                    "stem": None,
                    "reason": "other_piano",
                }
            )
    if not keep or not held:
        return tracks, []
    return [replace(t, notes=keep) if t is extra else t for t in tracks], held
