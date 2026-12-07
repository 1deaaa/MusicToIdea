"""`m2i focus` 与 `m2i propose-track` — 反向联动实时钢琴窗（高亮讲解音符 / 写入非破坏 AI 灵感草稿轨）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.metrics import lint_midi_project
from core.m2i.registry import CommandContext, CommandResult, register_command
from core.m2i.theory import bar_beat_to_time
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack


def _configure_focus(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bars", required=True, help="高亮并滚动定位到的小节范围，例如 `17-20`")
    parser.add_argument("--track", default=None, help="可选：同时切换激活轨道（名称或索引）")
    parser.add_argument("--label", default="", help="可选：在钢琴窗状态栏展示的简短讲解提示")


@register_command(
    "focus",
    summary="在运行中的钢琴窗内自动滚动定位并高亮指定小节与轨道（讲谱教学联动）",
    category="03_live_ui",
    configure_parser=_configure_focus,
)
def handle_focus(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx)
    if score.live_client is None:
        return CommandResult(ok=False, error="`m2i focus` 需要 Music2Idea 钢琴窗处于打开状态。", exit_code=1)

    bar_start, bar_end = parse_bar_range(args.bars)
    if bar_start is None or bar_end is None:
        return CommandResult(ok=False, error="请指定有效的小节范围，如 `--bars 17-20`。", exit_code=1)

    start_sec = bar_beat_to_time(bar_start, 1.0, score.tempo_grid)
    end_sec = bar_beat_to_time(bar_end + 1, 1.0, score.tempo_grid)
    track_idx = None
    if args.track:
        hits = resolve_track_indices(score.tracks, args.track)
        if hits:
            track_idx = hits[0]

    resp = score.live_client.send_ui_command(
        "focus_range",
        {
            "start_sec": round(start_sec, 4),
            "end_sec": round(end_sec, 4),
            "bar_start": bar_start,
            "bar_end": bar_end,
            "track_index": track_idx,
            "label": str(args.label or f"AI 聚焦：第 {bar_start}–{bar_end} 小节"),
        },
    )
    return CommandResult(
        ok=True,
        data=resp,
        text=f"已在钢琴窗聚焦并高亮第 {bar_start}–{bar_end} 小节" + (f"（轨 #{track_idx}）" if track_idx is not None else "") + "。",
    )


def _configure_propose(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", required=True, help="新增草稿轨名称，例如 `AI变奏-钢琴CityPop`")
    parser.add_argument("--notes-json", required=True, help="音符 JSON 文件路径或内联 JSON 数组（每项支持 pitch, bar, beat, duration_beats, velocity）")
    parser.add_argument("--program", type=int, default=0, help="GM 乐器号（0=钢琴, 4=电钢, 24=吉他, 33=贝斯, 48=弦乐）")
    parser.add_argument("--drum", action="store_true", help="标记为鼓组通道（GM Channel 10）")
    parser.add_argument("--out", default=None, help="离线模式（或同时备份）保存草稿为独立 .mid 文件路径")


def _parse_notes_input(raw_spec: str) -> List[Dict[str, Any]]:
    cand = Path(raw_spec)
    if cand.is_file():
        data = json.loads(cand.read_text(encoding="utf-8"))
    else:
        data = json.loads(raw_spec)
    if isinstance(data, dict) and "notes" in data:
        data = data["notes"]
    if not isinstance(data, list) or not data:
        raise ValueError("notes-json 必须是非空 JSON 数组。")
    return data


@register_command(
    "propose-track",
    summary="向实时钢琴窗写入一条非破坏性 AI 灵感草稿轨（自动跑 lint 体检并支持 Ctrl+Z 撤销）",
    category="03_live_ui",
    configure_parser=_configure_propose,
)
def handle_propose_track(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx)
    raw_notes = _parse_notes_input(args.notes_json)

    converted_notes: List[CanonicalNote] = []
    wire_notes: List[Dict[str, Any]] = []
    for item in raw_notes:
        pitch = max(0, min(127, int(item["pitch"])))
        vel = max(1, min(127, int(item.get("velocity", 82))))
        if "start" in item and "end" in item:
            s_sec = max(0.0, float(item["start"]))
            e_sec = max(s_sec + 0.03, float(item["end"]))
        else:
            bar = max(1, int(item.get("bar", 1)))
            beat = max(1.0, float(item.get("beat", 1.0)))
            dur_b = max(0.0625, float(item.get("duration_beats", 1.0)))
            s_sec = bar_beat_to_time(bar, beat, score.tempo_grid)
            e_sec = bar_beat_to_time(bar, beat + dur_b, score.tempo_grid)
        converted_notes.append(CanonicalNote(pitch=pitch, start=s_sec, end=e_sec, velocity=vel))
        wire_notes.append({"pitch": pitch, "start": round(s_sec, 4), "end": round(e_sec, 4), "velocity": vel})

    draft_track = CanonicalTrack(
        name=str(args.name),
        program=max(0, min(127, int(args.program))),
        is_drum=bool(args.drum),
        notes=converted_notes,
        role="drums" if args.drum else "other",
    )

    # 写入前先针对新轨执行确定性 lint 自检，向 Agent 汇报潜在问题
    lint_report = lint_midi_project([*score.tracks, draft_track], score.tempo_grid)
    pushed_live = False
    if score.live_client is not None:
        score.live_client.send_ui_command(
            "add_draft_track",
            {
                "name": draft_track.name,
                "program": draft_track.program,
                "is_drum": draft_track.is_drum,
                "notes": wire_notes,
            },
        )
        pushed_live = True

    saved_path = ""
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        export_canonical_tracks_to_midi([draft_track], out_path, tempo_grid=score.tempo_grid)
        saved_path = str(out_path)
    elif not pushed_live:
        return CommandResult(
            ok=False,
            error="未检测到活跃钢琴窗，离线模式请指定 `--out <draft.mid>` 以导出草稿文件。",
            exit_code=1,
        )

    data = {
        "track_name": draft_track.name,
        "note_count": len(converted_notes),
        "pushed_live": pushed_live,
        "saved_path": saved_path,
        "lint_warnings": lint_report["warnings"],
        "lint_issues": lint_report["issues"],
    }
    lines = [
        f"已生成 AI 灵感草稿轨 **{draft_track.name}**（{len(converted_notes)} 个音符）。",
        f"- 实时推送至钢琴窗：{'是（支持 Ctrl+Z 撤销）' if pushed_live else '否'}",
    ]
    if saved_path:
        lines.append(f"- 同步导出草稿文件：`{saved_path}`")
    if lint_report["issues"]:
        lines.append(f"- 自动体检提示（{lint_report['issue_count']} 项）：")
        for iss in lint_report["issues"][:4]:
            lines.append(f"  - `[{iss['code']}]` {iss['track']} @ `{iss['location']}`: {iss['message']}")
    return CommandResult(ok=True, data=data, text="\n".join(lines))
