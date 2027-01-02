"""启动器与主界面共享的本地用户偏好（存放于 .music2idea/app_prefs.json，不纳入 Git 跟踪）。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

PREFS_REL_PATH = Path(".music2idea") / "app_prefs.json"
VALID_UPDATE_SOURCES = ("auto", "github", "mirror")


@dataclass
class AppPrefs:
    """跨启动器与主界面的轻量全局偏好。"""

    auto_update: bool = False
    update_source: str = "auto"
    lock_official_source: bool = False

    def normalized(self) -> "AppPrefs":
        src = str(self.update_source or "auto").strip().lower()
        if src == "gitee":
            src = "mirror"
        if src not in VALID_UPDATE_SOURCES:
            src = "auto"
        return AppPrefs(
            auto_update=bool(self.auto_update),
            update_source=src,
            lock_official_source=bool(self.lock_official_source),
        )


def get_prefs_path(base_dir: str | Path) -> Path:
    """返回本地偏好文件绝对路径。"""
    return Path(base_dir) / PREFS_REL_PATH


def load_app_prefs(base_dir: str | Path) -> AppPrefs:
    """安全读取偏好文件；文件缺失或损坏时静默回退默认值。"""
    path = get_prefs_path(base_dir)
    if not path.is_file():
        return AppPrefs()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppPrefs()
        return AppPrefs(
            auto_update=bool(raw.get("autoUpdate", False)),
            update_source=str(raw.get("updateSource", "auto")),
            lock_official_source=bool(raw.get("lockOfficialSource", False)),
        ).normalized()
    except (OSError, ValueError, TypeError):
        return AppPrefs()


def save_app_prefs(base_dir: str | Path, prefs: AppPrefs) -> None:
    """以临时文件原子替换方式持久化偏好，避免中断写坏 JSON。"""
    norm = prefs.normalized()
    path = get_prefs_path(base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "autoUpdate": norm.auto_update,
        "updateSource": norm.update_source,
        "lockOfficialSource": norm.lock_official_source,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
