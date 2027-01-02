"""保留来源的分谱和八度配置。时间筛选基于起音，不切断跨界音。"""

from dataclasses import replace
from itertools import pairwise

from .chord_layers import POSITIONS, chord_groups, layer
from .theory import time_to_bar_beat
from core.midi.schema import CanonicalTrack


def octave_positions(pitch, low, high):
    """所有在实音范围内、与原音高同音级的键。"""
    return range(low + (pitch-low) % 12, high+1, 12)


def _line(groups, low, high, mode):
    """按整句连接代价选单线。代价相同时优先保持原八度。"""
    # step 把保持同音与全音进行等价，允许半音移动，但不强迫跳进。
    repeat_cost = 2 if mode == "step" else 0
    costs, history = {}, []
    for group in groups:
        candidates = {}
        for note in group:
            for key in octave_positions(note.pitch, low, high):
                if key not in candidates or abs(note.pitch-key) < abs(candidates[key].pitch-key):
                    candidates[key] = note
        if not candidates:
            raise ValueError(f"{group[0].start:.3f} 秒处没有能落在目标音域的音级")
        step, parents = {}, {}
        for key, note in candidates.items():
            motion, offset, parent = min(
                ((distance + (abs(key-old) or repeat_cost), change, old)
                 for old, (distance, change) in costs.items()),
                default=(0, 0, None),
            )
            step[key] = (motion, offset+abs(note.pitch-key))
            parents[key] = (parent, note)
        history.append(parents)
        costs = step
    key = min(costs, key=costs.get)
    output = []
    moved = shortened = 0
    for parents in reversed(history):
        parent, note = parents[key]
        end = min(note.end, output[-1].start) if output else note.end
        if end-note.start < .01-1e-7:
            raise ValueError(f"{note.start:.3f} 秒附近起音过密，无法安全收短为单音线")
        output.append(replace(note, pitch=key, end=end))
        shortened += int(end < note.end)
        moved += int(key != note.pitch)
        key = parent
    return output[::-1], moved, shortened


def _pick(group, part):
    if part == "all":
        return group
    if type(part) is int:
        # 从高到低指定第几声部。缺席时休止，不借用其他位置的音。
        return sorted(group, key=lambda n: -n.pitch)[part-1:part]
    if len(group) == 1 and part in ("top", "bottom", "outer"):
        return group
    return layer(group, part)


def _part(tracks, grid, spec, chord_ms):
    fields = {"source", "name", "program", "part", "mode", "range", "bars"}
    if not isinstance(spec, dict) or spec.keys()-fields:
        raise ValueError("每个声部仅支持 source、name、program、part、mode、range、bars")
    source = spec.get("source")
    if type(source) is not int or not 0 <= source < len(tracks):
        raise ValueError("source 需要有效的原轨编号")
    track = tracks[source]
    if track.default_muted:
        raise ValueError("默认静音的辅助轨请先复核")
    name = spec.get("name", track.name)
    program = spec.get("program", track.program)
    mode = spec.get("mode", "keep")
    part = spec.get("part", "all")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name 需要非空名称")
    if type(program) is not int or not 0 <= program <= 127:
        raise ValueError("program 需要 0–127 的整数")
    if mode not in ("keep", "line", "step"):
        raise ValueError("mode 只能为 keep、line 或 step")
    if part not in (*POSITIONS, "all") and not (type(part) is int and part > 0):
        raise ValueError("part 需要 all、top、bottom、inner、outer 或从高到低的正整数序号")
    if track.is_drum and (part != "all" or mode != "keep" or "program" in spec or "range" in spec):
        raise ValueError("鼓组只支持原样取音，请勿改鼓件音高或设置旋律音色")
    bounds = spec.get("range", [0, 127])
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) is not int for x in bounds)
            or not 0 <= bounds[0] <= bounds[1] <= 127):
        raise ValueError("range 应为 [最低实音, 最高实音]，取值 0–127")
    bars = spec.get("bars")
    notes = track.notes
    if "bars" in spec:
        if (not isinstance(bars, list) or len(bars) != 2 or any(type(x) is not int for x in bars)
                or not 1 <= bars[0] <= bars[1]):
            raise ValueError("bars 应为 [起始小节, 结束小节]")
        notes = [n for n in notes if bars[0] <= time_to_bar_beat(n.start, grid)[0] <= bars[1]]
    groups = [_pick(g, part) for g in chord_groups(notes, chord_ms)]
    eligible = [g for g in groups if g]
    if not eligible:
        raise ValueError("没有匹配的音符，请检查原轨、起音容差、声部位置和小节")
    moved = shortened = 0
    if mode != "keep":
        result, moved, shortened = _line(eligible, *bounds, mode)
    else:
        result = sorted((n for g in eligible for n in g), key=lambda n: (n.start, n.pitch))
        if any(not bounds[0] <= n.pitch <= bounds[1] for n in result):
            raise ValueError("keep 不改音高，原音超出指定音域。请复核范围或另选 line")
    report = dict(source=source, name=name, program=program, mode=mode, part=part,
                  input=len(notes), kept=len(result), omitted=len(notes)-len(result),
                  empty_groups=len(groups)-len(eligible), octave_moves=moved, shortened=shortened,
                  register=[min(n.pitch for n in result), max(n.pitch for n in result)],
                  curves_omitted=bool(track.control_changes or track.pitch_bends))
    if mode != "keep":
        intervals = [abs(a.pitch-b.pitch) for a, b in pairwise(result)]
        report.update(largest_leap=max(intervals, default=0), repeated_steps=intervals.count(0))
    return CanonicalTrack(name, program, is_drum=track.is_drum, notes=result), report


def revoice(tracks, grid, specs, chord_ms=35):
    """输入顺序就是目标声部顺序。所有声部验证成功后才能预览或导出。"""
    if not isinstance(specs, list) or not specs:
        raise ValueError("需要非空声部数组")
    result, reports = [], []
    for i, spec in enumerate(specs, 1):
        try:
            track, report = _part(tracks, grid, spec, chord_ms)
        except ValueError as exc:
            raise ValueError(f"第 {i} 个声部：{exc}") from exc
        result.append(track)
        reports.append(report)
    return result, reports
