"""`m2i diff` — 对比同一首曲目两个段落（如主歌 1 vs 主歌 2）的乐器进退场、密度与和声差异。"""

from __future__ import annotations

import argparse

from core.m2i.document import load_score, parse_bar_range
from core.m2i.metrics import diff_bar_ranges
from core.m2i.registry import CommandContext, CommandResult, register_command


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--texture", action="store_true", help="附加两个段落的逐小节织体证据，忽略静音轨")
    parser.add_argument("--notes", action="store_true", help="逐音比较相同相对拍位的力度、音高、起止差异")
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

    if args.texture and (min(a_start,b_start)<1 or max(a_end-a_start,b_end-b_start)>=512):
        raise ValueError("织体对比每段需限定在 1 至 512 小节")
    active = [tr for tr in score.tracks if not tr.default_muted] if args.texture else score.tracks
    report = diff_bar_ranges(
        active,
        score.tempo_grid,
        a_start=a_start,
        a_end=a_end,
        b_start=b_start,
        b_end=b_end,
    )
    report["file_name"] = score.file_name
    if args.texture:
        from core.m2i.texture import texture
        report["texture"] = {
            "a": texture(score.tracks,score.tempo_grid,a_start,a_end),
            "b": texture(score.tracks,score.tempo_grid,b_start,b_end),
        }
        # 段落进退按发声区间判断，跨过段落边界的长音不能记成退场。
        a,b = [set(i for row in report["texture"][k]["bars"] for i in row["tracks"]) for k in ("a","b")]
        report["entered_tracks"] = [score.tracks[i].name for i in sorted(b-a)]
        report["exited_tracks"] = [score.tracks[i].name for i in sorted(a-b)]
    if args.notes:
        from core.m2i.theory import compile_semantic_notes
        from itertools import zip_longest
        from collections import defaultdict
        groups = defaultdict(lambda: [[], []])
        for n in compile_semantic_notes(score.tracks, score.tempo_grid):
            if args.texture and score.tracks[n.track_index].default_muted:
                continue
            for i,(first,last) in enumerate(((a_start,a_end),(b_start,b_end))):
                if first <= n.bar <= last:
                    groups[n.track_index,n.bar-first,round(n.beat*4)][i].append(
                        (n.pitch,n.velocity,n.beat,n.duration_beats))
        report["changes"] = [dict(position=pos,a=x,b=y) for pos,(a,b) in groups.items()
                             for x,y in zip_longest(sorted(a),sorted(b)) if x!=y]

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

    if args.texture:
        import json
        lines.append(json.dumps(report["texture"],ensure_ascii=False))
    if args.notes:
        lines.extend(str(change) for change in report["changes"])
    return CommandResult(ok=True, data=report, text="\n".join(lines))
