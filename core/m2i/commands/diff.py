"""`m2i diff` — 对比同一首曲目两个段落（如主歌 1 vs 主歌 2）的乐器进退场、密度与和声差异。"""

from __future__ import annotations

import argparse

from core.m2i.document import load_score, parse_bar_range
from core.m2i.metrics import diff_bar_ranges
from core.m2i.registry import CommandContext, CommandResult, register_command


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--a", required=True, help="段落 A 小节区间，例如 `5-12`")
    parser.add_argument("--b", required=True, help="段落 B 小节区间，例如 `21-28`")


@register_command(
    "diff",
    summary="对比同曲两个段落的乐器进退场、织体密度、音域抬升与和声变化",
    category="02_analysis",
    configure_parser=_configure,
)
def handle_diff(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx)
    a_start, a_end = parse_bar_range(args.a)
    b_start, b_end = parse_bar_range(args.b)
    if a_start is None or a_end is None or b_start is None or b_end is None:
        return CommandResult(ok=False, error="请提供完整的小节区间，例如 `--a 5-12 --b 21-28`。", exit_code=1)

    report = diff_bar_ranges(
        score.tracks,
        score.tempo_grid,
        a_start=a_start,
        a_end=a_end,
        b_start=b_start,
        b_end=b_end,
    )
    report["file_name"] = score.file_name

    lines = [
        f"## 段落编曲对比 — `{score.file_name}` ({report['range_a']} vs {report['range_b']})",
        f"- **新增进场乐器**：{', '.join(report['entered_tracks']) or '无'}",
        f"- **退出留白乐器**：{', '.join(report['exited_tracks']) or '无'}",
        f"- **和声骨架变化**：{'有差异' if report['harmony_changed'] else '基本一致'}",
        f"  - {report['range_a']}: {' → '.join(report['chords_a'][:12]) or 'N.C.'}",
        f"  - {report['range_b']}: {' → '.join(report['chords_b'][:12]) or 'N.C.'}",
        "",
        "| 轨道 | 密度 A→B (音/小节) | 均力度 A→B | 音域 A | 音域 B |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for d in report["track_deltas"]:
        sign = "+" if d["density_delta"] > 0 else ""
        lines.append(
            f"| **{d['track']}** | {d['notes_per_bar_a']} → {d['notes_per_bar_b']} ({sign}{d['density_delta']}) "
            f"| {d['vel_a']} → {d['vel_b']} | `{d['range_a']}` | `{d['range_b']}` |"
        )

    return CommandResult(ok=True, data=report, text="\n".join(lines))
