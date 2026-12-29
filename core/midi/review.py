"""将原声复核记录和可恢复的暂存音随谱携带，不创建可发声轨道。"""

import json
import math
from dataclasses import dataclass

from .schema import CanonicalTrack


@dataclass(frozen=True)
class PianoSustains:
    """以轨名和原音符的音高、起止秒数定位终混后仍可延长的琴键。"""

    track_name: str
    ends: dict[tuple[int, float, float], float]


@dataclass
class ReviewedScore:
    tracks: list[CanonicalTrack]
    review: dict
    # 仅在本次合谱中使用，不写入可恢复的复核记录。
    piano_sustains: PianoSustains | None = None


# 使用 SMF 的音序器专用事件，常规播放器可跳过。按批独立编码，坏块不影响正文。
_PREFIX = b"\x7dMusic2Idea/1/"
_NOTE = ("pitch", "start", "end", "velocity", "octave")
_CHANGE = (
    "pitch",
    "start",
    "end",
    "velocity",
    "after",
    "source",
    "target",
    "strings_db",
    "level_db",
    "margin",
    "wind_onset",
    "strings_onset",
    "mix_onset",
    "overlap",
)
_HELD = ("pitch", "start", "end", "velocity", "source", "program", "mix", "stem")
_FIELDS = {"notes": _NOTE, "changes": _CHANGE, "held": _HELD}
RESIDUAL_PROGRAMS = {
    "other_piano": (0,),
    "other_chord": (*range(8), *range(24, 32)),
    "guitar_double": tuple(range(80, 96)),
}


def _valid(row, kind):
    if not isinstance(row, dict):
        return False

    def number(k, lo, hi):
        v = row.get(k)
        return type(v) in (int, float) and lo <= v <= hi and math.isfinite(v)

    def integer(k, lo):
        return type(row.get(k)) is int and lo <= row[k] <= 127

    if not (
        integer("pitch", 0)
        and integer("velocity", 1)
        and number("start", 0, 86400)
        and number("end", 0, 86400)
        and row["end"] > row["start"]
    ):
        return False
    if kind == "held":
        if (not integer("program", 0) or not isinstance(row.get("source"), str)
                or not 0 < len(row["source"]) <= 256):
            return False
        reason = row.get("reason")
        if isinstance(reason, str) and reason in RESIDUAL_PROGRAMS:
            return (row["program"] in RESIDUAL_PROGRAMS[reason] and "mix" in row
                    and row["mix"] is None and "stem" in row and row["stem"] is None)
        return (number("mix", 0, 1) and number("stem", 0, 1)
                and ("reason" not in row or reason == "upper_double"))
    if kind == "notes":
        return type(row.get("octave")) is bool
    return (
        integer("after", 1)
        and all(number(k, -1000, 1000) for k in _CHANGE[7:10])
        and all(type(row.get(k)) is bool for k in _CHANGE[10:])
        and isinstance(row.get("source"), str)
        and len(row["source"]) <= 256
        and "target" in row
        and (
            row["target"] is None
            or (isinstance(row["target"], str) and len(row["target"]) <= 256)
        )
    )


def pack_review(review):
    for kind, fields in _FIELDS.items():
        rows = []
        for r in review.get(kind, []):
            if not _valid(r, kind):
                continue
            values = [r[k] for k in fields]
            # 旧暂存记录保持原格式，有明确来源的暂存音另带原因。
            if kind == "held" and "reason" in r:
                values.append(r["reason"])
            rows.append(values)
        for i in range(0, len(rows), 24):
            yield _PREFIX + json.dumps(
                [kind, rows[i : i + 24]], separators=(",", ":")
            ).encode("ascii")


def unpack_review(track):
    result = {}
    for msg in track:
        if msg.type != "sequencer_specific" or len(msg.data) > 262144:
            continue
        data = bytes(msg.data)
        if not data.startswith(_PREFIX):
            continue
        try:
            kind, rows = json.loads(data[len(_PREFIX) :])
            fields = _FIELDS[kind]
            if not isinstance(rows, list) or len(rows) > 24:
                continue
            for values in rows:
                if not isinstance(values, list):
                    continue
                keys = fields
                if kind == "held" and len(values) == len(fields) + 1:
                    keys = (*fields, "reason")
                if len(keys) != len(values):
                    continue
                row = dict(zip(keys, values))
                if _valid(row, kind):
                    result.setdefault(kind, []).append(row)
        except (TypeError, ValueError, KeyError, RecursionError):
            continue
    return result
