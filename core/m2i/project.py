"""面向零基础音乐创作者的 Music2Idea 工程目录自动建档与管理。

当外部 Agent 识别到用户希望“学习一首歌”或“基于某首歌做启发二创”时，
可调用 `m2i init "<歌名>"` 一键生成规范、易懂的音乐工程文件夹：
  projects/<slug>/
  ├── project.json   # 工程元信息（名称、目标、关联原音频/MIDI、创建时间）
  ├── source/        # 原曲与分轨音频
  ├── midi/          # 扒谱原版与精修 MIDI
  ├── drafts/        # AI 与创作者共创的灵感变奏草稿 MIDI
  └── notes.md       # 中文拆解笔记与可复用编曲公式卡片
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECTS_DIR_NAME = "projects"


def slugify_project_name(name: str) -> str:
    """保留中文与字母数字，清理 Windows 非法路径字符，生成整洁目录名。"""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned or f"song_{time.strftime('%Y%m%d_%H%M%S')}"


def init_music_project(
    repo_root: Path,
    name: str,
    *,
    goal: str = "learn",
    source_audio: Optional[Path] = None,
    source_midi: Optional[Path] = None,
    copy_files: bool = False,
) -> Dict[str, Any]:
    """在 `projects/<slug>/` 创建标准 Music2Idea 音乐学习与创作工程目录。"""
    slug = slugify_project_name(name)
    proj_dir = (Path(repo_root) / PROJECTS_DIR_NAME / slug).resolve()
    for sub in ("source", "midi", "drafts"):
        (proj_dir / sub).mkdir(parents=True, exist_ok=True)

    linked_audio = ""
    linked_midi = ""

    if source_audio is not None:
        src = Path(source_audio).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"找不到指定的参考音频：{src}")
        if copy_files:
            dst = proj_dir / "source" / src.name
            shutil.copy2(src, dst)
            linked_audio = str(dst)
        else:
            linked_audio = str(src)

    if source_midi is not None:
        src_m = Path(source_midi).expanduser().resolve()
        if not src_m.is_file():
            raise FileNotFoundError(f"找不到指定的 MIDI 文件：{src_m}")
        if copy_files:
            dst_m = proj_dir / "midi" / src_m.name
            shutil.copy2(src_m, dst_m)
            linked_midi = str(dst_m)
        else:
            linked_midi = str(src_m)

    meta_path = proj_dir / "project.json"
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    meta: Dict[str, Any] = {
        "schema_version": 1,
        "name": name.strip() or slug,
        "slug": slug,
        "goal": goal,  # "learn" | "remix" | "compose"
        "created_at": now_str,
        "updated_at": now_str,
        "source_audio": linked_audio,
        "source_midi": linked_midi,
        "tags": [],
    }
    if meta_path.is_file():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["created_at"] = old.get("created_at", now_str)
            if not linked_audio and old.get("source_audio"):
                meta["source_audio"] = old["source_audio"]
            if not linked_midi and old.get("source_midi"):
                meta["source_midi"] = old["source_midi"]
        except Exception:
            pass

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    notes_path = proj_dir / "notes.md"
    if not notes_path.is_file():
        goal_label = {"learn": "拆解学习", "remix": "启发与仿写变奏", "compose": "综合编曲创作"}.get(goal, goal)
        notes_path.write_text(
            f"# {meta['name']} — 音乐拆解与灵感笔记\n\n"
            f"- **创作目标**：{goal_label}\n"
            f"- **建立时间**：{now_str}\n"
            f"- **主 MIDI**：`{meta['source_midi'] or '（待导入或分轨扒谱后填入）'}`\n"
            f"- **参考音频**：`{meta['source_audio'] or '（可选）'}`\n\n"
            f"## 1. 全曲宏观结构与调性速览\n\n"
            f"（由 AI 助手运行 `m2i harmony` 与 `m2i inspect` 后自动整理）\n\n"
            f"## 2. 精选乐句拆解卡片\n\n"
            f"（在钢琴窗框选感兴趣的小节，直接让 AI 帮你拆解手法并记录于此）\n\n"
            f"## 3. 衍生灵感与变奏草稿\n\n"
            f"（生成的变奏草稿 MIDI 存放在 `drafts/` 目录）\n",
            encoding="utf-8",
        )

    return {
        "project_dir": str(proj_dir),
        "meta_file": str(meta_path),
        "notes_file": str(notes_path),
        "meta": meta,
    }


def list_music_projects(repo_root: Path) -> List[Dict[str, Any]]:
    """扫描 `projects/` 下所有 Music2Idea 音乐工程目录。"""
    root = Path(repo_root) / PROJECTS_DIR_NAME
    if not root.is_dir():
        return []

    items: List[Dict[str, Any]] = []
    for child in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not child.is_dir():
            continue
        meta_path = child / "project.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        midi_count = len(list((child / "midi").glob("*.mid"))) if (child / "midi").is_dir() else 0
        draft_count = len(list((child / "drafts").glob("*.mid"))) if (child / "drafts").is_dir() else 0
        items.append(
            {
                "slug": child.name,
                "name": str(meta.get("name") or child.name),
                "goal": str(meta.get("goal") or "learn"),
                "updated_at": str(meta.get("updated_at") or ""),
                "project_dir": str(child.resolve()),
                "source_midi": str(meta.get("source_midi") or ""),
                "midi_count": midi_count,
                "draft_count": draft_count,
            }
        )
    return items
