"""`m2i context` — 获取当前钢琴窗实时选区、激活轨、播放头、循环区与工程概况。"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Any, Dict, List

from core.m2i.document import load_score
from core.m2i.operations import DRUMS
from core.m2i.registry import CommandContext, CommandResult, register_command
from core.m2i.theory import (
    compile_semantic_notes,
    estimate_key,
    format_bar_beat,
    time_to_bar_beat,
)


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--snapshot", default=None, help="查看指定冻结选区快照（如 s01）")


@register_command(
    "context",
    summary="查看当前活跃钢琴窗上下文（选区音符、激活轨、播放头、轨道目录与快照）",
    category="01_context",
    configure_parser=_configure,
    aliases=("ctx",),
)
def handle_context(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx, snapshot_id=args.snapshot)
    key = estimate_key([t for t in score.tracks if not t.default_muted])
    ui = score.ui_context or {}

    track_rows: List[Dict[str, Any]] = []
    for idx, tr in enumerate(score.tracks):
        extent = None
        if tr.notes:
            times = [n.start for n in tr.notes]
            extent = [time_to_bar_beat(t, score.tempo_grid)[0] for t in (min(times), max(times))]
        drums = {}
        if tr.is_drum:
            counts = Counter(n.pitch for n in tr.notes)
            drums = {k: sum(counts[p] for p in pitches) for k, pitches in DRUMS.items()
                     if any(counts[p] for p in pitches)}
        track_rows.append(
            {
                "index": idx,
                "muted": tr.default_muted, "role": tr.role,
                "pitch_bends": len(tr.pitch_bends),
                "name": tr.name,
                "program": tr.program,
                "is_drum": tr.is_drum,
                "note_count": len(tr.notes),
                "onset_bars": extent,
                **({"drum_parts": drums} if tr.is_drum else {}),
                "has_cc64": any(cc.number == 64 for cc in tr.control_changes),
            }
        )

    sel_ids: List[str] = list(ui.get("selected_note_ids") or [])
    active_track_idx = int(ui.get("active_track_index") or 0)
    playhead_sec = float(ui.get("playhead_sec") or 0.0)
    ph_bar, ph_beat = time_to_bar_beat(playhead_sec, score.tempo_grid)

    selected_summary: Dict[str, Any] = {"count": 0, "bar_range": None, "sample_notes": []}
    if sel_ids:
        sel_set = set(sel_ids)
        sem = compile_semantic_notes(score.tracks, score.tempo_grid, key, note_id_map=score.note_id_map)
        hit = [n for n in sem if n.note_id in sel_set]
        if hit:
            b_min = min(n.bar for n in hit)
            b_max = max(n.bar for n in hit)
            selected_summary = {
                "count": len(hit),
                "bar_range": f"B{b_min}-B{b_max}",
                "tracks": sorted({n.track_name for n in hit}),
                "sample_notes": [
                    f"{format_bar_beat(n.bar, n.beat)} {n.pitch_name}({n.degree})" for n in hit[:12]
                ],
            }

    data = {
        "source_mode": score.source_mode,
        "score_id": score.score_id,
        "document_version": score.document_version,
        "file_name": score.file_name,
        "file_path": str(score.file_path) if score.file_path else "",
        "bpm": score.tempo_grid.bpm,
        "meters": score.tempo_grid.meters,
        "beats_per_bar": score.tempo_grid.beats_per_bar,
        "steady_tempo": score.tempo_grid.steady,
        "estimated_key": {
            "name": key.name,
            "confidence": key.confidence,
            "candidates": key.top_candidates,
        },
        "tracks": track_rows,
        "review": {k: len(score.review.get(k, [])) for k in ("notes", "changes", "held")},
        "active_track_index": active_track_idx,
        "active_track_name": score.tracks[active_track_idx].name if 0 <= active_track_idx < len(score.tracks) else "",
        "playhead": {"sec": round(playhead_sec, 3), "bar_beat": format_bar_beat(ph_bar, ph_beat)},
        "loop": ui.get("loop") or {"enabled": False},
        "selection": selected_summary,
        "previews": ui.get("previews", []),
        "score_preview": ui.get("score_preview"),
        "snapshot_id": args.snapshot or ui.get("snapshot_id"),
        "available_snapshots": ui.get("available_snapshots") or [],
    }

    lines = [
        f"## Music2Idea 当前上下文（{'实时钢琴窗' if score.source_mode == 'live' else '离线 MIDI 文件'}）",
        f"- **文件**：`{score.file_name}`" + (f" (`{score.file_path}`)" if score.file_path else ""),
        f"- **速度与拍号**：{score.tempo_grid.bpm:.1f} BPM · {score.tempo_grid.beats_per_bar}/{score.tempo_grid.meters[0][2] if score.tempo_grid.meters else 4} · {'恒速' if score.tempo_grid.steady else '动态变速'}",
        f"- **估算调性**：{key.name}（置信度 {key.confidence:.2f}；候选：{', '.join(f'{k}({r})' for k, r in key.top_candidates)}）",
    ]
    if score.source_mode == "live":
        lines.append(
            f"- **钢琴窗状态**：激活轨 `[{active_track_idx}] {data['active_track_name']}` · 播放头 `{data['playhead']['bar_beat']}`"
        )
        if isinstance(data["score_preview"], dict):
            candidate = data["score_preview"]
            lines.append(f"整谱候选 {candidate.get('name')}，当前试听 {candidate.get('listening')}，主谱未改")
        if data["previews"]:
            names = [str(p.get("name", "")) for p in data["previews"] if isinstance(p, dict)]
            lines.append("预览窗候选（未写入主谱） " + "、".join(names))
        if selected_summary["count"] > 0:
            lines.append(
                f"- **当前选区**：{selected_summary['count']} 个音符 · 范围 `{selected_summary['bar_range']}` · 轨 {', '.join(selected_summary['tracks'])}"
            )
            lines.append(f"  - 样例音符：{', '.join(selected_summary['sample_notes'])}")
        else:
            lines.append("- **当前选区**：未框选音符，可直接在钢琴窗框选")
        if data["available_snapshots"]:
            lines.append(f"- **已冻结选区快照**：{', '.join(data['available_snapshots'])}")

    lines.append("\n### 轨道清单")
    if any(data["review"].values()):
        counts = data["review"]
        lines.append(f"转谱时留存 {counts['notes']} 个待补音、{counts['changes']} 条归属处理记录。"
                     "按范围查 review 或 review --kind changes。")
        if counts["held"]:
            lines.append(f"原轨暂存 {counts['held']} 个音，默认不发声。用 review --kind held 查询与预听，勿按漏音重复添加。")
    for row in track_rows:
        flags = [f"GM {row['program']}"]
        if row["muted"]:
            flags.append("静音")
        if row["is_drum"]:
            flags.append("鼓组 " + " ".join(row["drum_parts"]))
        if row["onset_bars"]:
            first, last = row["onset_bars"]
            flags.append(f"首末起音 B{first}–{last}")
        if row["has_cc64"]:
            flags.append("含踏板CC64")
        flag_str = f" [{' · '.join(flags)}]" if flags else ""
        lines.append(f"- `[{row['index']}]` **{row['name']}** — {row['note_count']} 音符{flag_str}")

    return CommandResult(ok=True, data=data, text="\n".join(lines))
