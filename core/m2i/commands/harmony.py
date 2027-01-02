"""`m2i harmony` — 踏板感知的确定性调性、和弦进行、罗马级数与和弦外音分析。"""

from __future__ import annotations

import argparse
from typing import List

from core.m2i.document import load_score, parse_bar_range
from core.m2i.registry import CommandContext, CommandResult, register_command
from core.m2i.theory import (
    analyze_harmony,
    chord_tone_roles,
    compile_semantic_notes,
    estimate_key,
    format_bar_beat,
    pitch_to_name,
    quarter_position,
)


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bars", default=None, help="小节范围，例如 `1-16` 或 `17-24`")
    parser.add_argument(
        "--selection",
        action="store_true",
        help="按当前钢琴窗选区覆盖的小节范围分析和声",
    )
    parser.add_argument(
        "--snapshot",
        default=None,
        help="按指定冻结选区快照（如 `s01`）覆盖的小节范围分析",
    )
    parser.add_argument(
        "--bass",
        action="store_true",
        help="展开低音区时间顺序（八小节以内的指定范围自动展开）",
    )
    parser.add_argument(
        "--local", action="store_true", help="按当前分析范围内的音符估计调性"
    )
    parser.add_argument(
        "--step",
        type=float,
        default=2.0,
        help="和声切片步长（单位：拍，默认 2.0 即半小节，细节可用 1.0）",
    )


@register_command(
    "harmony",
    summary="估计调性、和弦级数与备选解释。选区限定所在小节，分析未默认静音的合奏",
    category="02_analysis",
    configure_parser=_configure,
)
def handle_harmony(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx, snapshot_id=args.snapshot)
    bar_start, bar_end = parse_bar_range(args.bars)

    if args.selection or args.snapshot:
        sel_ids = set((score.ui_context or {}).get("selected_note_ids") or [])
        if not sel_ids:
            return CommandResult(
                ok=False,
                error="当前未选中任何音符，请改用 `--bars <起-止>`。",
                exit_code=1,
            )
        sem = compile_semantic_notes(
            score.tracks, score.tempo_grid, note_id_map=score.note_id_map
        )
        hit = [n for n in sem if n.note_id in sel_ids]
        if {n.note_id for n in hit} != sel_ids:
            raise ValueError("选区与当前谱面不一致，请重新框选")
        bar_start = min(n.bar for n in hit)
        bar_end = max(n.bar for n in hit)

    from dataclasses import replace
    from core.m2i.theory import time_to_bar_beat

    source = [t for t in score.tracks if not t.default_muted]
    if args.local:
        source = [
            replace(
                t,
                notes=[
                    n
                    for n in t.notes
                    if (bar_start or 1)
                    <= time_to_bar_beat(n.start, score.tempo_grid)[0]
                    <= (bar_end or float("inf"))
                ],
            )
            for t in source
        ]
    key = estimate_key(source)
    show_bass = args.bass or (
        bar_start is not None and bar_end is not None and bar_end - bar_start < 8
    )
    resolved_key, chords = analyze_harmony(
        [t for t in score.tracks if not t.default_muted],
        score.tempo_grid,
        key,
        bar_start=bar_start,
        bar_end=bar_end,
        step_beats=args.step,
        include_bass=show_bass,
    )

    def position(q):
        return format_bar_beat(*quarter_position(q, score.tempo_grid))

    data = {
        "scope": dict(bars=[bar_start, bar_end], selection_sets_bar_range=bool(args.selection or args.snapshot),
                      tracks=[i for i, t in enumerate(score.tracks) if not t.default_muted],
                      key_scope="bars" if args.local else "score"),
        "bass_guide": (
            "bass 是整窗和声估计。low_register 按时间列出 C4 以下音符，同行才同时发声，含踏板。"
            if show_bass
            else "bass 是整窗和声估计。加 --bass 可展开低音区发声顺序。"
        ),
        "file_name": score.file_name,
        "key": resolved_key.name,
        "key_confidence": resolved_key.confidence,
        "key_candidates": resolved_key.top_candidates,
        "step_beats": args.step,
        "chords": [
            {
                "span": f"{format_bar_beat(c.start_bar, c.start_beat)}-{format_bar_beat(c.end_bar, c.end_beat)}",
                "start_bar": c.start_bar,
                "start_beat": c.start_beat,
                "symbol": c.symbol,
                "roman": c.roman,
                "bass": c.bass_name,
                "low_register": [
                    [
                        position(start),
                        position(end),
                        *[
                            pitch_to_name(p, prefer_flats=resolved_key.prefer_flats)
                            for p in pitches
                        ],
                    ]
                    for start, end, pitches in c.bass_spans
                ],
                "confidence": c.confidence,
                "runner_up": c.runner_up,
                "chord_tones": list(c.chord_tones),
                "template_roles": chord_tone_roles(
                    c.root_pc, c.quality, prefer_flats=resolved_key.prefer_flats
                ),
                "non_chord_tones": list(c.non_chord_tones),
            }
            for c in chords
        ],
    }

    lines: List[str] = [
        f"## 确定性和声与级数分析 — `{score.file_name}`",
        f"- **估算调性**：{resolved_key.name}（置信度 {resolved_key.confidence:.2f}；候选：{', '.join(f'{k}({r})' for k, r in resolved_key.top_candidates)}）",
        f"- **切片精度**：每 {args.step:g} 拍（已合并 CC64 延音踏板并过滤极短扒谱杂音）",
        "",
        data["bass_guide"],
        "",
        "| 小节区间 | 和弦符号 | 调内级数 | 低音 | 置信度 | 备选二义 | 外音/延伸 | 模板音及功能 |"
        + (" 低音区时间顺序 |" if show_bass else ""),
        "|" + " :--- |" * (9 if show_bass else 8),
    ]
    for c, row in zip(chords, data["chords"]):
        span = f"{format_bar_beat(c.start_bar, c.start_beat)}–{format_bar_beat(c.end_bar, c.end_beat)}"
        alt = c.runner_up or "-"
        nct = ",".join(c.non_chord_tones) if c.non_chord_tones else "-"
        roles = (
            "、".join(
                f"{name} {label}" for name, label in row["template_roles"].items()
            )
            or "-"
        )
        low = (
            " → ".join(
                f"{a}–{b} {'+'.join(names)}" for a, b, *names in row["low_register"]
            )
            or "-"
        )
        lines.append(
            f"| {span} | **{c.symbol}** | `{c.roman}` | {c.bass_name} | {c.confidence:.2f} | {alt} | {nct} | {roles} |"
            + (f" {low} |" if show_bass else "")
        )
        if not show_bass:
            row.pop("low_register")

    if not chords:
        lines.append("> 所选区间内未检测到有效和声音符。")

    return CommandResult(ok=True, data=data, text="\n".join(lines))
