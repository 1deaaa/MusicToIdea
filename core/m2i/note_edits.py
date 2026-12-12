"""带原值校验的逐音修改，离线与实时共用同一套定位和校验。"""

import hashlib
import json
import math
from dataclasses import asdict, replace

from core.midi.schema import CanonicalNote


def edit_key(index, track, note_id, pitch, start, end, velocity):
    """键绑定当前音符和所属轨道，避免重排后沿用旧序号。"""
    fields = [index, track.name, track.program, track.is_drum, str(note_id),
              int(pitch), round(float(start), 4), round(float(end), 4), int(velocity)]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:20]


def _updated(note: CanonicalNote, changes: dict) -> CanonicalNote:
    if not isinstance(changes, dict) or not changes or changes.keys() - {"pitch", "velocity", "start", "end"}:
        raise ValueError("set 仅支持 pitch、velocity、start、end。")
    if "pitch" in changes:
        from .operations import pitch_number
        changes = dict(changes, pitch=pitch_number(changes["pitch"]))
    result = replace(note, **changes)
    if type(result.pitch) is not int or not 0 <= result.pitch <= 127:
        raise ValueError("pitch 须为 0 至 127 的整数。")
    if type(result.velocity) is not int or not 1 <= result.velocity <= 127:
        raise ValueError("velocity 须为 1 至 127 的整数。")
    if any(type(t) not in (int, float) or not math.isfinite(t) for t in (result.start, result.end)):
        raise ValueError("起止时间须为有限秒数。")
    if result.start < 0 or result.end - result.start < 0.01:
        raise ValueError("起点不能为负，音长至少 10 毫秒。")
    return result


def edit_notes(tracks, edits, note_ids):
    """在副本上执行一批精确修改，返回供钢琴窗校验并执行的差量。"""
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits 须为非空数组。")
    pending = {}
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) not in ({"key", "set"}, {"key", "delete"}):
            raise ValueError("每项须有 key，并且仅指定 set 或 delete。")
        key = edit["key"]
        if not isinstance(key, str) or key in pending or edit.get("delete", True) is not True:
            raise ValueError("音符键重复、无效或删除标记有误。")
        pending[key] = edit

    delta = []
    for ti, track in enumerate(tracks):
        result = []
        for ni, note in enumerate(track.notes):
            nid = note_ids.get((ti, ni), f"t{ti}_n{ni}")
            key = edit_key(ti, track, nid, note.pitch, note.start, note.end, note.velocity)
            edit = pending.pop(key, None)
            if edit is None:
                result.append(note)
                continue
            updated = None if "delete" in edit else _updated(note, edit["set"])
            if updated is not None:
                result.append(updated)
            delta.append({"track": ti, "name": track.name, "id": str(nid), "before": asdict(note),
                          "after": asdict(updated) if updated is not None else None})
        track.notes = result
    if pending:
        raise ValueError("目标音符已变化或不存在，请重新运行 inspect。")
    return delta
