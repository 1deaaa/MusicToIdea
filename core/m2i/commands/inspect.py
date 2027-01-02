"""`m2i inspect` — 确定性读谱视图（精确小节.拍位、调号拼写、踏板延音与扒谱伪影标记）。"""

from __future__ import annotations

import argparse
from typing import Dict, List

from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.note_edits import edit_key
from core.m2i.metrics import summarize_track_texture
from core.m2i.registry import CommandContext, CommandResult, register_command
from core.m2i.theory import (
    SemanticNote,
    compile_semantic_notes,
    estimate_key,
    format_bar_beat,
)


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--view", choices=["full","compact","melody","rhythm","velocity","vertical","events"], default="full")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--bars", default=None, help="小节范围，例如 `1-8` 或 `17-24`")
    parser.add_argument("--track", default=None, help="筛选轨道（索引如 `0` 或名称关键词如 `Piano`、`钢琴`）")
    parser.add_argument("--selection", action="store_true", help="仅读取钢琴窗当前选中的音符")
    parser.add_argument("--snapshot", default=None, help="读取指定冻结选区快照（如 `s01`）")
    parser.add_argument("--include-artifacts", action="store_true", help="展开显示疑似扒谱鬼音/串音（默认折叠统计）")
    parser.add_argument("--max-notes", type=int, default=160, help="最多输出的音符行数，防止超大曲目撑爆上下文（默认 160）")


@register_command(
    "inspect",
    summary="输出确定性读谱事实表（小节.拍位、规范音名与级数、踏板、切分与鬼音标注）",
    category="02_analysis",
    configure_parser=_configure,
)
def handle_inspect(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx, snapshot_id=args.snapshot)
    key = estimate_key([t for t in score.tracks if not t.default_muted])
    all_notes = compile_semantic_notes(score.tracks, score.tempo_grid, key, note_id_map=score.note_id_map)

    use_sel = bool(args.selection or args.snapshot)
    bar_start, bar_end = parse_bar_range(args.bars)
    track_indices = set(resolve_track_indices(score.tracks, args.track))

    filtered: List[SemanticNote] = []
    if use_sel:
        sel_ids = set((score.ui_context or {}).get("selected_note_ids") or [])
        if not sel_ids:
            return CommandResult(
                ok=False,
                error="当前钢琴窗未选中任何音符（或指定快照不存在）。请先框选音符或改用 `--bars 1-8`。",
                exit_code=1,
            )
        filtered = [n for n in all_notes if n.note_id in sel_ids]
        if args.track:
            filtered = [n for n in filtered if n.track_index in track_indices]
    else:
        filtered = [n for n in all_notes if n.track_index in track_indices]
        if bar_start is not None:
            filtered = [n for n in filtered if n.bar >= bar_start]
        if bar_end is not None:
            filtered = [n for n in filtered if n.bar <= bar_end]

    artifact_notes = [n for n in filtered if n.artifact_flags]
    shown_notes = filtered if args.include_artifacts else [n for n in filtered if not n.artifact_flags]
    max_notes = max(1, int(args.max_notes or 160))
    offset = max(0,args.offset)
    truncated = len(shown_notes) > offset + max_notes
    if args.view == "vertical":
        shown_notes = sorted(shown_notes, key=lambda n: (n.start_sec, n.track_index))
    display_notes = shown_notes[offset:offset+max_notes]

    eff_b_start = min((n.bar for n in filtered), default=bar_start)
    eff_b_end = max((n.bar for n in filtered), default=bar_end)
    texture = summarize_track_texture(
        score.tracks, score.tempo_grid, key, bar_start=eff_b_start, bar_end=eff_b_end
    )
    texture = [t for t in texture if t["track_index"] in track_indices and t["note_count"] > 0]

    data = {
        "file_name": score.file_name,
        "key": key.name,
        "key_confidence": key.confidence,
        "bpm": score.tempo_grid.bpm,
        "beats_per_bar": score.tempo_grid.beats_per_bar,
        "bar_range": f"B{eff_b_start}-B{eff_b_end}" if eff_b_start and eff_b_end else "empty",
        "total_matched_notes": len(filtered),
        "artifact_count": len(artifact_notes),
        "truncated": truncated,
        "texture": texture,
        "notes": [
            {
                "id": n.note_id,
                "key": edit_key(n.track_index, score.tracks[n.track_index], n.note_id,
                                n.pitch, n.start_sec, n.end_sec, n.velocity),
                "track_index": n.track_index,
                "start": n.start_sec,
                "end": n.end_sec,
                "track": n.track_name,
                "bar": n.bar,
                "beat": n.beat,
                "pos": format_bar_beat(n.bar, n.beat),
                "pitch": n.pitch,
                "name": n.pitch_name,
                "degree": n.degree,
                "dur_beats": n.duration_beats,
                "eff_dur_beats": n.effective_duration_beats,
                "vel": n.velocity,
                "pedal": n.pedal_sustained,
                "syncopated": n.is_syncopated,
                "artifacts": list(n.artifact_flags),
            }
            for n in display_notes
        ],
    }

    data["meters"] = score.tempo_grid.meters
    data["next_offset"] = offset+max_notes if truncated else None
    if args.view != "full":
        from core.m2i.views import compact
        if use_sel:
            track_indices = {n.track_index for n in filtered}
            bar_start, bar_end = eff_b_start, eff_b_end
        return compact(data, args.view, score, track_indices, bar_start, bar_end, offset, max_notes)
    lines = [
        f"## 确定性读谱视图 — `{score.file_name}` ({data['bar_range']})",
        f"- **调性**：{key.name} (置信度 {key.confidence:.2f}) · **速度**：{score.tempo_grid.bpm:.1f} BPM · {score.tempo_grid.beats_per_bar}/{score.tempo_grid.meters[0][2] if score.tempo_grid.meters else 4}",
        f"- **音符统计**：匹配 {len(filtered)} 个"
        + (f"（含 {len(artifact_notes)} 个疑似扒谱伪影已{'标出' if args.include_artifacts else '过滤折叠'}）" if artifact_notes else ""),
    ]

    if texture:
        lines.append("\n### 织体速览")
        for t in texture:
            lines.append(
                f"- **{t['name']}**：{t['texture_hint']} | 音域 `{t['pitch_min']}~{t['pitch_max']}` | "
                f"密度 {t['notes_per_bar']}/小节 | 均力度 {t['avg_velocity']} (σ={t['velocity_std']}) | 切分比 {t['syncopation_ratio']*100:.0f}%"
            )

    lines.append("\n### 分轨按小节音符明细")
    grouped: Dict[str, Dict[int, List[SemanticNote]]] = {}
    for n in display_notes:
        grouped.setdefault(n.track_name, {}).setdefault(n.bar, []).append(n)

    for tr_name, bars_map in grouped.items():
        lines.append(f"#### 轨道：{tr_name}")
        for b_num in sorted(bars_map.keys()):
            tokens = []
            for n in bars_map[b_num]:
                tags = []
                if n.pedal_sustained:
                    tags.append("ped")
                if n.is_syncopated:
                    tags.append("sync")
                if n.artifact_flags:
                    tags.append("ARTIFACT:" + "+".join(n.artifact_flags))
                tag_str = f"[{','.join(tags)}]" if tags else ""
                deg_str = f"({n.degree})" if not n.is_drum else ""
                tokens.append(
                    f"{format_bar_beat(n.bar, n.beat)} {n.pitch_name}{deg_str} {n.duration_beats:.2g}b v{n.velocity}{tag_str}"
                )
            lines.append(f"- **Bar {b_num}**: " + " | ".join(tokens))

    if truncated:
        lines.append(
            f"\n> 提示：已截断显示前 {max_notes} / {len(shown_notes)} 个音符；请使用 `--bars <起-止>` 或 `--track <轨名>` 缩小查看区间。"
        )

    return CommandResult(ok=True, data=data, text="\n".join(lines))
