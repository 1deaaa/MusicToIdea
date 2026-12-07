"""`m2i init` 与 `m2i projects` — 自动为零基础音乐创作者创建与管理规范的音乐工程目录。"""

from __future__ import annotations

import argparse
from pathlib import Path

from core.m2i.project import init_music_project, list_music_projects
from core.m2i.registry import CommandContext, CommandResult, register_command


def _configure_init(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("name", help="歌曲或创作工程名称（支持中文，如 `夜曲学习`）")
    parser.add_argument(
        "--goal",
        choices=("learn", "remix", "compose"),
        default="learn",
        help="工程目标：learn(拆解学习) / remix(启发仿写) / compose(综合编曲)",
    )
    parser.add_argument("--audio", default=None, help="可选：关联原始或分轨参考音频路径")
    parser.add_argument("--midi", default=None, help="可选：关联已有 MIDI 乐谱路径")
    parser.add_argument("--copy", action="store_true", help="将关联音频/MIDI 复制归档到工程目录内")


@register_command(
    "init",
    summary="一键创建规范的 Music2Idea 音乐学习/创作工程文件夹（含 source/midi/drafts/notes.md）",
    category="04_project",
    configure_parser=_configure_init,
)
def handle_init(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    res = init_music_project(
        ctx.repo_root,
        args.name,
        goal=args.goal,
        source_audio=Path(args.audio) if args.audio else None,
        source_midi=Path(args.midi) if args.midi else None,
        copy_files=bool(args.copy),
    )
    text = "\n".join(
        [
            f"已创建 Music2Idea 音乐工程：**{res['meta']['name']}**",
            f"- 工程目录：`{res['project_dir']}`",
            f"- 拆解笔记：`{res['notes_file']}`",
            "- 子目录：`source/`（原声与分轨）、`midi/`（扒谱与精修乐谱）、`drafts/`（AI 灵感变奏草稿）",
        ]
    )
    return CommandResult(ok=True, data=res, text=text)


@register_command(
    "projects",
    summary="列出当前工作区内所有已建立的 Music2Idea 音乐工程",
    category="04_project",
)
def handle_projects(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    del args
    items = list_music_projects(ctx.repo_root)
    lines = [f"## Music2Idea 音乐工程列表（共 {len(items)} 个）"]
    if not items:
        lines.append("- 暂无工程。可运行 `m2i init \"歌曲名\"` 快速建立第一个学习或创作文件夹。")
    else:
        for it in items:
            lines.append(
                f"- **{it['name']}** (`{it['slug']}`) · 目标 `{it['goal']}` · "
                f"MIDI {it['midi_count']} / 草稿 {it['draft_count']} · `{it['project_dir']}`"
            )
    return CommandResult(ok=True, data={"projects": items}, text="\n".join(lines))
