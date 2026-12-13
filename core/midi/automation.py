"""实时轨道和可持久化乐句共用的 MIDI 表情事件结构。"""

import math

from .schema import CanonicalCC


def _valid_time(t):
    return type(t) in (float, int) and math.isfinite(t) and t >= 0


def read_automation(row):
    bends, controls = row.get("pitch_bends", []), row.get("control_changes", [])
    if not isinstance(bends, list) or not isinstance(controls, list):
        raise ValueError("pitch_bends 和 control_changes 需要数组")
    points = []
    for i, pair in enumerate(bends, 1):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or not _valid_time(pair[0])
                or type(pair[1]) is not int or not -8192 <= pair[1] <= 8191):
            raise ValueError(f"第 {i} 个弯音需要 [非负秒数, -8192 至 8191 的整数]")
        points.append(tuple(pair))
    ccs = []
    for i, cc in enumerate(controls, 1):
        if (not isinstance(cc, dict) or set(cc) != {"number", "time", "value"}
                or not _valid_time(cc["time"])
                or any(type(cc[k]) is not int or not 0 <= cc[k] <= 127 for k in ("number", "value"))):
            raise ValueError(f"第 {i} 个控制器需要非负秒数 time 及 0–127 整数 number、value")
        ccs.append(CanonicalCC(**cc))
    return sorted(points, key=lambda x: x[0]), sorted(ccs, key=lambda c: c.time)


def wire_automation(track):
    return {
        "pitch_bends": [list(pair) for pair in track.pitch_bends],
        "control_changes": [dict(number=c.number, time=c.time, value=c.value)
                            for c in track.control_changes],
    }
