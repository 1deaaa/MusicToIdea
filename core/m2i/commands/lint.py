"""`m2i lint` 提供可选的谱面复核线索。"""

from __future__ import annotations

import argparse

from core.m2i.document import load_score, parse_bar_range
from core.m2i.metrics import lint_midi_project
from core.m2i.registry import CommandContext, CommandResult, register_command


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bars", default=None, help="仅体检指定小节区间，例如 `1-32`")
    parser.add_argument(
        "--include-muted",
        action="store_true",
        help="是否一并体检默认静音的辅助/串音轨（默认仅体检开启发声的轨道）",
    )


@register_command(
    "lint",
    summary="检查主谱或指定文件的音域、力度、踏板和重叠线索，不读取未采纳候选",
    category="02_analysis",
    configure_parser=_configure,
)
def handle_lint(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx)
    bar_start, bar_end = parse_bar_range(args.bars)
    target_tracks = score.tracks
    skipped_muted = 0
    if not args.include_muted:
        active = [t for t in score.tracks if not t.default_muted]
        if active:
            skipped_muted = len(score.tracks) - len(active)
            target_tracks = active
    report = lint_midi_project(target_tracks, score.tempo_grid, bar_start=bar_start, bar_end=bar_end)
    report["file_name"] = score.file_name
    report["skipped_muted_tracks"] = skipped_muted

    lines = [
        f"## 谱面复核 — `{score.file_name}`",
        f"- **估算调性**：{report['key']} · **复核线索**：{report['issue_count']} 项（警告 {report['warnings']} / 提示 {report['infos']}）"
        + (f" · 已跳过 {skipped_muted} 条静音辅助轨" if skipped_muted else ""),
    ]
    if not report["issues"]:
        lines.append("- 本次规则没有命中。")
    else:
        for item in report["issues"]:
            badge = "⚠️ 警告" if item["severity"] == "warning" else "ℹ️ 提示"
            lines.append(
                f"- {badge} `[{item['code']}]` **{item['track']}** @ `{item['location']}`：{item['message']}"
            )

    return CommandResult(ok=True, data=report, text="\n".join(lines))
