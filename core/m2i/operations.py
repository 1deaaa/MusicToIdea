"""共享操作词表、音名和编辑范围。"""

import math
import re
from statistics import median

DRUMS = {
    "kick": [35, 36],
    "snare": [38, 40],
    "closed_hat": [42],
    "hat": [42, 44, 46],
    "tom": [41, 43, 45, 47, 48, 50],
    "ride": [51, 53, 59],
}
FILTER = "track bars pitches min_pitch max_pitch min_velocity max_velocity beats drum selection chord_part chord_ms"
FIELDS = {
    "shift_score": "milliseconds beats_delta",
    "align_grid": "anchors tail_bpm",
    "shift_notes": FILTER + " milliseconds beats_delta",
    "quantize_notes": FILTER + " subdivision strength",
    "split_track": FILTER + " name",
    "mute_track": "track reason",
    "unmute_track": "track",
    "set_program": "track program name",
    "scale_velocity": FILTER + " factor offset min_vel max_vel",
    "velocity_ramp": FILTER + " first last",
    "repair_velocity": FILTER + " strength",
    "copy_phrase": FILTER + " to_track destination semitones",
    "strum": "track bars selection chord_ms spread_ms strength",
    "match_groove": FILTER + " reference_track reference_drum strength velocity_strength window_ms",
    "match_velocity": FILTER + " reference_bar strength",
    "prune_notes": FILTER + " pitch_classes max_duration_sec only_artifacts",
    "delete_bars": "track bars",
    "keep_bars": "track bars",
    "transpose_notes": FILTER + " semitones pitch_classes",
    "move_notes": "from_track to_track view keys bars pitches min_pitch max_pitch avoid_overlap dedup_tol_sec",
    "merge_tracks": "from_track to_track remove_source avoid_overlap dedup_tol_sec",
    "legato_stitch": "track bars max_gap_sec",
    "add_notes": "track notes append_only",
    "dedup_against_tracks": "track bars reference_tracks onset_tol_sec inside_sustain max_velocity",
    "adjust_durations": FILTER
    + " scale min_duration_sec max_duration_sec legato_fill_gap_sec",
    "edit_notes": "edits view",
    "glide": "track start end semitones curve",
    "cc_curve": "track start end number first last curve",
}


def pitch_number(p):
    if isinstance(p, str):
        hit = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)", p)
        if hit:
            letter, accidental, octave = hit.groups()
            p = (
                12 * (int(octave) + 1)
                + "C D EF G A B".index(letter.upper())
                + {"#": 1, "b": -1, "": 0}[accidental]
            )
    if type(p) is not int or not 0 <= p <= 127:
        raise ValueError("音高须为 0–127 整数或 C4、F#5、Bb3 等音名")
    return p


def parse_note(item, grid, default_velocity=80):
    """实时草稿和补丁共用同一份音符语法，不猜测残缺的时间单位。"""
    from core.midi.schema import CanonicalNote
    from .theory import bar_beat_to_time, time_to_beats, beats_to_time

    if isinstance(item, list):
        if len(item) not in (4, 5):
            raise ValueError("每行应为 [小节,拍位,音高,时值,可选力度]")
        item = dict(zip(("bar", "beat", "pitch", "duration_beats", "velocity"), item))
    if not isinstance(item, dict) or "pitch" not in item:
        raise ValueError("每个音符需要 pitch")
    fields = set(item) - {"pitch", "velocity"}
    absolute = bool(fields & {"start", "end"})
    if (absolute and fields != {"start", "end"}) or (
        not absolute and fields - {"bar", "beat", "duration_beats"}
    ):
        raise ValueError(
            "时间须为 start + end 秒数或 bar、beat、duration_beats，不能混用"
        )
    if any(
        type(item[k]) not in (int, float) or not math.isfinite(item[k]) for k in fields
    ):
        raise ValueError("音符时间须为有限数值")
    vel = item.get("velocity", default_velocity)
    if type(vel) is not int or not 1 <= vel <= 127:
        raise ValueError("力度须为 1–127 的整数")
    if absolute:
        start, end = item["start"], item["end"]
    else:
        bar, beat = item.get("bar", 1), item.get("beat", 1)
        if type(bar) is not int or bar < 1 or beat < 1:
            raise ValueError("小节号和拍位从 1 起算")
        start = bar_beat_to_time(bar, beat, grid)
        if start >= bar_beat_to_time(bar + 1, 1, grid):
            raise ValueError("拍位超出当前小节")
        end = beats_to_time(
            time_to_beats(start, grid) + item.get("duration_beats", 1), grid
        )
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end - start < 0.01-1e-9:
        raise ValueError("起点不能为负，音长至少 10 毫秒")
    return CanonicalNote(pitch_number(item["pitch"]), start, end, vel)


def validate(op):
    kind = op["op"]
    if kind not in FIELDS:
        raise ValueError(f"未知操作 {kind}，请查询 m2i schema")
    fields = FIELDS[kind].split()
    unknown = set(op) - set(fields) - {"op"}
    if unknown:
        raise ValueError(f"{kind} 未知参数 {sorted(unknown)}，可用 {fields}")
    for k in ("track", "from_track", "to_track", "reference_track"):
        if k in fields and not str(op.get(k, "")).strip():
            raise ValueError(f"{kind} 缺少 {k}")
    for k in ("bars", "pitches", "beats", "pitch_classes", "reference_tracks"):
        if k in op and not op[k]:
            raise ValueError(f"{k} 不能为空")
    if "beats" in op and (
        not isinstance(op["beats"], list)
        or any(
            type(b) not in (int, float) or not math.isfinite(b) or b < 1
            for b in op["beats"]
        )
    ):
        raise ValueError("beats 须为从 1 起算的拍位数组")
    if "drum" in op:
        if op["drum"] not in DRUMS or "pitches" in op:
            raise ValueError("请选择一个有效的 drum 或 pitches")
        op["pitches"] = DRUMS[op["drum"]]
    if "pitches" in op:
        if not isinstance(op["pitches"], list):
            raise ValueError("pitches 须为数组")
        op["pitches"] = [pitch_number(p) for p in op["pitches"]]
    for key in (
        "append_only",
        "selection",
        "only_artifacts",
        "remove_source",
        "avoid_overlap",
        "inside_sustain",
    ):
        if key in op and type(op[key]) is not bool:
            raise ValueError(f"{key} 应为布尔值")
    if kind == "prune_notes" and not any(
        op.get(k) for k in fields if k not in ("track", "bars")
    ):
        raise ValueError("prune_notes 需要筛选条件，整段删除请用 delete_bars")
    for k in ("strength", "factor", "scale", "offset", "semitones", "first", "last", "dedup_tol_sec"):
        if k in op and (type(op[k]) not in (int, float) or not math.isfinite(op[k])):
            raise ValueError(f"{k} 须为有限数值")
    if op.get("dedup_tol_sec", 0) < 0:
        raise ValueError("dedup_tol_sec 不能为负数")
    if (
        not 0 <= op.get("strength", 1) <= 1
        or not 1 <= op.get("min_vel", 1) <= op.get("max_vel", 127) <= 127
    ):
        raise ValueError("检查 strength 或力度范围")
    if kind in ("glide", "cc_curve"):
        required = ["start", "end", "semitones" if kind == "glide" else "number"]
        if any(type(op.get(k)) not in (float, int) or not math.isfinite(op[k]) for k in required):
            raise ValueError(f"{kind} 需要有限数值 {required}，起止时间用秒")
    if "chord_part" in op or kind == "strum":
        from .chord_layers import POSITIONS

        if not (op.get("selection") or op.get("bars")):
            raise ValueError("和弦操作须限定 bars 或 selection")
        if kind == "strum":
            if type(op.get("spread_ms")) is not int or not -150 <= op["spread_ms"] <= 150:
                raise ValueError("spread_ms 须为 -150 到 150 毫秒整数，0 表示收齐")
        elif op["chord_part"] not in POSITIONS:
            raise ValueError("chord_part 请选择 top、bottom、inner 或 outer")
        if type(op.get("chord_ms", 35)) is not int or not 0 <= op.get("chord_ms", 35) <= 150:
            raise ValueError("chord_ms 须为 0–150 毫秒整数")
    elif "chord_ms" in op:
        raise ValueError("请搭配 chord_part 使用 chord_ms")
    if kind == "match_groove":
        if not (op.get("selection") or op.get("bars")):
            raise ValueError("律动跟随需要指定 bars 或 selection")
        if "reference_drum" in op and op["reference_drum"] not in DRUMS:
            raise ValueError("reference_drum 须为 schema 所列鼓件")
        if type(op.get("window_ms", 65)) is not int or not 1 <= op.get("window_ms", 65) <= 120:
            raise ValueError("window_ms 应为 1–120 毫秒的整数")
        if type(op.get("velocity_strength", 0)) not in (int, float) or not 0 <= op.get("velocity_strength", 0) <= 1:
            raise ValueError("velocity_strength 应在 0–1 之间")
    if kind == "scale_velocity" and not {
        "factor",
        "offset",
        "min_vel",
        "max_vel",
    }.intersection(op):
        raise ValueError("未指定力度变化")
    if kind in ("delete_bars", "keep_bars") and not op.get("bars"):
        raise ValueError("必须指定小节")
    for k in (
        "min_velocity",
        "max_velocity",
        "min_vel",
        "max_vel",
        "min_pitch",
        "max_pitch",
        "number",
        "destination",
        "reference_bar",
    ):
        if k in op and (
            type(op[k]) is not int
            or not (0 if "pitch" in k else 1)
            <= op[k]
            <= (10**6 if k in ("destination", "reference_bar") else 127)
        ):
            raise ValueError(f"{k} 超出范围或不是整数")
    if kind in ("cc_curve", "velocity_ramp") and any(
        type(op.get(k)) is not int
        or not (0 if kind == "cc_curve" else 1) <= op[k] <= 127
        for k in ("first", "last")
    ):
        raise ValueError("请指定有效起止值")
    if kind != "glide" and "semitones" in op and type(op["semitones"]) is not int:
        raise ValueError("移调须用整数半音")
    return op


def reference_levels(rows, *, drums=False):
    """对照重复小节并扣除整体力度变化。鼓件独立比较，避免底鼓支配踩镲。"""
    from collections import defaultdict
    from bisect import bisect_left

    groups = defaultdict(list)
    phrases = defaultdict(dict)
    for n, bar, beat in rows:
        slot = (n.pitch, round(beat * 4))
        groups[slot].append(bar)
        phrase = phrases[bar, n.pitch if drums else None]
        # 同一格内有多个音时不推断哪一个应被修正。
        phrase[slot] = None if slot in phrase else n.velocity
    for group in groups.values():
        group.sort()
    result = {}
    for n, bar, beat in rows:
        slot = (n.pitch, round(beat * 4))
        voice = n.pitch if drums else None
        phrase = phrases[bar, voice]
        if phrase[slot] is None:
            continue
        peers = groups[slot]
        pos = bisect_left(peers, bar)
        estimates = []
        for other in set(peers[max(0, pos - 16) : pos + 17]):
            if other == bar or abs(other - bar) > 32:
                continue
            ref = phrases[other, voice]
            if ref[slot] is None:
                continue
            shared = phrase.keys() & ref.keys()
            if len(shared) < 0.7 * max(len(phrase), len(ref)):
                continue
            shifts = [
                phrase[k] - ref[k]
                for k in shared
                if k != slot and phrase[k] is not None and ref[k] is not None
            ]
            if len(shifts) < 2:
                continue
            shift = median(shifts)
            if median(abs(d - shift) for d in shifts) > 10:
                continue
            estimates.append(min(127, max(1, ref[slot] + shift)))
        if len(estimates) < 3:
            continue
        center = median(estimates)
        mad = median(abs(v - center) for v in estimates)
        if abs(n.velocity - center) >= max(20, 4 * mad):
            result[id(n)] = (round(center), len(estimates))
    return result


def curve(track, op):
    """默认弯音范围为正负两半音，禁止在重叠声部上做通道滑音。"""
    from core.midi.schema import CanonicalCC

    a, b = float(op["start"]), float(op["end"])
    if not 0 <= a < b <= max((n.end for n in track.notes), default=0) + 10:
        raise ValueError("曲线时间须为轨道附近递增的绝对秒数")
    glide = op["op"] == "glide"
    if glide:
        sounding = [n for n in track.notes if n.start < b and n.end > a]
        if (
            track.is_drum
            or len(sounding) != 1
            or sounding[0].start > a
            or sounding[0].end < b
        ):
            raise ValueError("滑音须位于一个独奏音符内，避免通道弯音影响其他声部")
        reset = sounding[0].end
        if any(
            n is not sounding[0] and n.start < reset and n.end > a for n in track.notes
        ):
            raise ValueError("弯音保持期间有其他音符")
        if any(c.number in (64, 100, 101) for c in track.control_changes):
            raise ValueError("滑音轨含踏板或自定义 RPN，请先分离独奏声部")
        prior = next(
            (
                v
                for t, v in reversed(sorted(track.pitch_bends, key=lambda e: e[0]))
                if t < a
            ),
            0,
        )
        if prior or any(a <= t <= reset for t, _ in track.pitch_bends):
            raise ValueError("存在未复位或重叠的弯音")
        if not -2 <= op["semitones"] <= 2:
            raise ValueError("默认弯音范围 ±2 半音")
        first, last = 0, min(8191, round(op["semitones"] * 4096))
    else:
        number = op["number"]
        first, last = op["first"], op["last"]
        if number not in (1, 7, 11, 64) or not all(
            0 <= v <= 127 for v in (first, last)
        ):
            raise ValueError("支持 CC1/7/11/64，值域 0–127")
        track.control_changes = [
            c
            for c in track.control_changes
            if c.number != number or not a <= c.time <= b
        ]
    shape = op.get("curve", "linear")
    if shape not in ("linear", "smooth", "ease_in", "ease_out"):
        raise ValueError("曲线可选 linear / smooth / ease_in / ease_out")
    count = min(512, max(2, round((b - a) * 60)))
    for i in range(count + 1):
        x = i / count
        t = b if i == count else a + (b - a) * x
        y = {
            "linear": x,
            "smooth": x * x * (3 - 2 * x),
            "ease_in": x * x,
            "ease_out": 1 - (1 - x) ** 2,
        }[shape]
        value = round(first + (last - first) * y)
        if glide:
            track.pitch_bends.append((t, value))
        else:
            track.control_changes.append(CanonicalCC(number, value, t))
    if glide:
        track.pitch_bends.append((reset, 0))
        track.pitch_bends.sort(key=lambda e: e[0])
    else:
        track.control_changes.sort(key=lambda e: e.time)
