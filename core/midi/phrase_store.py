"""按乐谱路径隔离未采纳的乐句，文件名和目录均由本地会话决定。"""

import hashlib
import json
import math
import os
import secrets
from pathlib import Path

from .automation import read_automation


def _path(root: Path, midi: Path) -> Path:
    key = hashlib.sha256(os.path.normcase(str(midi.resolve())).encode()).hexdigest()
    return root / "drafts" / f"{key}.json"


def check_drafts(rows):
    """只允许可编辑乐句。回放参考和绑定原谱的操作不能从磁盘恢复。"""
    if not isinstance(rows, list):
        raise ValueError("草稿列表无效")
    seen = set()
    for d in rows:
        if not isinstance(d, dict) or set(d) - {"pitch_bends", "control_changes"} != {
            "preview_id", "version", "name", "program", "is_drum", "notes",
            "origin", "edited", "absolute",
        }:
            raise ValueError("草稿字段错误")
        if (not all(isinstance(d[k], str) and d[k] for k in ("preview_id", "version", "name"))
                or d["preview_id"] in seen
                or type(d["program"]) is not int or not 0 <= d["program"] <= 127
                or any(type(d[k]) is not bool for k in ("is_drum", "edited", "absolute"))
                or not isinstance(d["notes"], list) or not d["notes"]
                or type(d["origin"]) not in (float, int)
                or not math.isfinite(d["origin"]) or d["origin"] < 0):
            raise ValueError("草稿属性错误")
        read_automation(d)
        seen.add(d["preview_id"])
        for n in d["notes"]:
            if (not isinstance(n, dict) or set(n) != {"pitch", "start", "end", "velocity"}
                    or type(n["pitch"]) is not int or not 0 <= n["pitch"] <= 127
                    or type(n["velocity"]) is not int or not 1 <= n["velocity"] <= 127
                    or any(type(n[k]) not in (float, int) or not math.isfinite(n[k])
                           for k in ("start", "end"))
                    or not d["origin"] <= n["start"] < n["end"]):
                raise ValueError("草稿音符无效")
    return rows


def load_drafts(root, midi):
    path = _path(root, midi)
    if not path.is_file():
        return []
    try:
        return check_drafts(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, OverflowError):
        return []


def save_drafts(root, midi, rows):
    if midi is None:
        return
    path = _path(root, midi)
    if not rows:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + secrets.token_hex(6) + ".tmp")
    try:
        tmp.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
