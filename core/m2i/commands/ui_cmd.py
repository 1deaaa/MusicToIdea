"""`m2i focus` 与 `m2i propose-track` — 反向联动实时钢琴窗（高亮讲解音符 / 写入非破坏 AI 灵感草稿轨）。"""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path

from core.m2i.phrases import proposal_lint_target, send_variants, validate_preview_selection, wire_phrase
from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.json_input import read_json_input
from core.m2i.metrics import lint_midi_project
from core.m2i.operations import parse_note, validate, curve
from core.midi.automation import read_automation
from core.m2i.registry import CommandContext, CommandResult, register_command
from core.m2i.theory import bar_beat_to_time
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalTrack


def _configure_focus(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bars", required=True, help="高亮并滚动定位到的小节范围，例如 `17-20`"
    )
    parser.add_argument(
        "--track", default=None, help="可选：同时切换激活轨道（名称或索引）"
    )
    parser.add_argument(
        "--label", default="", help="可选：在钢琴窗状态栏展示的简短讲解提示"
    )


@register_command(
    "focus",
    summary="在运行中的钢琴窗内自动滚动定位并高亮指定小节与轨道（讲谱教学联动）",
    category="03_live_ui",
    configure_parser=_configure_focus,
)
def handle_focus(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx)
    if score.live_client is None:
        return CommandResult(
            ok=False,
            error="`m2i focus` 需要 Music2Idea 钢琴窗处于打开状态。",
            exit_code=1,
        )

    bar_start, bar_end = parse_bar_range(args.bars)
    if bar_start is None or bar_end is None:
        return CommandResult(
            ok=False, error="请指定有效的小节范围，如 `--bars 17-20`。", exit_code=1
        )

    start_sec = bar_beat_to_time(bar_start, 1.0, score.tempo_grid)
    end_sec = bar_beat_to_time(bar_end + 1, 1.0, score.tempo_grid)
    track_idx = None
    if args.track:
        hits = resolve_track_indices(score.tracks, args.track)
        if len(hits) != 1:
            raise ValueError("请用 --track 指定唯一轨号，轨道名可能匹配多条轨道")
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
        text=f"已在钢琴窗聚焦并高亮第 {bar_start}–{bar_end} 小节"
        + (f"（轨 #{track_idx}）" if track_idx is not None else "")
        + "。",
    )


def _configure_propose(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lint", action="store_true", help="按候选模拟检查谱面，提示不影响推送。默认只验证输入和绑定")
    parser.add_argument(
        "--name", default=None, help="新增草稿轨名称，例如 `AI变奏-钢琴CityPop`"
    )
    parser.add_argument(
        "--notes-json",
        required=True,
        help="音符数组、文件或标准输入 -。多方案用含 variants 数组的对象，见 schema propose-track",
    )
    parser.add_argument(
        "--program",
        type=int,
        default=0,
        help="GM 乐器号（0=钢琴, 4=电钢, 24=吉他, 33=贝斯, 48=弦乐）",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="先在选区旁预览，支持多方案和滑音表情，见 schema propose-track",
    )
    parser.add_argument(
        "--drum", action="store_true", help="标记为鼓组通道（GM Channel 10）"
    )
    parser.add_argument(
        "--out", default=None, help="离线模式（或同时备份）保存草稿为独立 .mid 文件路径"
    )


def _parse_notes_input(raw_spec):
    data = read_json_input(raw_spec, "--notes-json")
    if isinstance(data, dict) and set(data) == {"notes"}:
        data = data["notes"]
    if isinstance(data, dict) or isinstance(data, list) and data:
        return data
    raise ValueError("请提供非空音符数组、单份方案或 variants 对象")


def _draft(item, args, grid):
    if not isinstance(item, dict) or set(item) - {
        "name", "notes", "program", "drum", "automation", "pitch_bends", "control_changes"
    }:
        raise ValueError("每份方案可指定 name、notes、program、drum、automation、pitch_bends 和 control_changes")
    name = item.get("name", args.name)
    program = item.get("program", args.program)
    drum = item.get("drum", args.drum)
    notes = item.get("notes")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("请用 --name 或方案的 name 指定名称")
    if type(program) is not int or not 0 <= program <= 127 or type(drum) is not bool:
        raise ValueError("program 应为 0 至 127 的整数，drum 应为布尔值")
    if not isinstance(notes, list) or not notes:
        raise ValueError("每份方案需要非空音符数组")
    parsed = []
    for j, n in enumerate(notes, 1):
        try:
            parsed.append(parse_note(n, grid, 82))
        except ValueError as exc:
            raise ValueError(f"第 {j} 音，{exc}") from exc
    draft = CanonicalTrack(
        name.strip(),
        program,
        is_drum=drum,
        notes=parsed,
        role="drums" if drum else "other",
    )
    draft.pitch_bends, draft.control_changes = read_automation(item)
    if drum and draft.pitch_bends:
        raise ValueError("鼓组不能添加弯音")
    ops = item.get("automation", [])
    if not isinstance(ops, list):
        raise ValueError("automation 需要 glide 或 cc_curve 操作数组")
    for i, op in enumerate(ops, 1):
        if (not isinstance(op, dict) or op.get("op") not in ("glide", "cc_curve")
                or str(op.get("track", 0)) != "0"):
            raise ValueError(f"第 {i} 条 automation 需要本轨 glide 或 cc_curve")
        curve(draft, validate(dict(op, track=0)))
    return draft


@register_command(
    "propose-track",
    summary="在钢琴窗预览一个或多个候选乐句，也可直接增加单轨或导出独立 MIDI",
    category="03_live_ui",
    configure_parser=_configure_propose,
)
def handle_propose_track(
    ctx: CommandContext, args: argparse.Namespace
) -> CommandResult:
    raw = _parse_notes_input(args.notes_json)
    batch = isinstance(raw, dict) and "variants" in raw
    if batch:
        items = raw["variants"]
        if len(raw) != 1 or not isinstance(items, list) or not items:
            raise ValueError("多方案输入应为只含非空 variants 数组的对象")
        if not args.preview or args.out:
            raise ValueError("多方案需使用 --preview，独立 MIDI 请按方案分别导出")
    else:
        items = [{"notes": raw}] if isinstance(raw, list) else [raw]
    score = load_score(ctx)
    if not score.live_client and (not args.out or batch):
        raise ValueError("预览需要打开钢琴窗。离线导出单轨请指定 --out。")
    drafts = []
    for i, item in enumerate(items, 1):
        try:
            drafts.append(_draft(item, args, score.tempo_grid))
        except ValueError as exc:
            raise ValueError(f"第 {i} 份方案，{exc}") from exc
    preview = bool(score.live_client and args.preview)
    if preview:
        validate_preview_selection(score)
    results = []
    for draft in drafts:
        row = dict(track_name=draft.name, note_count=len(draft.notes),
                   pitch_bends=len(draft.pitch_bends), control_changes=len(draft.control_changes),
                   lint_scope=None, lint_warnings=None, lint_issues=None)
        if args.lint:
            scope, target = proposal_lint_target(score, draft, preview)
            report = lint_midi_project(target, score.tempo_grid)
            row.update(lint_scope=scope, lint_warnings=report["warnings"], lint_issues=report["issues"])
        results.append(row)
    path = ""
    if args.out:
        out = Path(args.out).expanduser().resolve()
        if score.file_path and out == Path(score.file_path).resolve():
            raise ValueError("草稿不能覆盖当前主谱，请使用新文件名")
        export_canonical_tracks_to_midi(drafts, out, tempo_grid=score.tempo_grid)
        path = str(out)
    if score.live_client:
        payload = {
            "document_version": score.document_version,
            "source_track": score.ui_context.get("active_track_index"),
            "source_ids": score.ui_context.get("selected_note_ids", []),
            "preview": preview,
        }
        if batch:
            ids = send_variants(score, drafts, source_track=payload["source_track"], source_ids=payload["source_ids"])
            for result, pid in zip(results, ids):
                result["preview_id"] = pid
        else:
            payload.update(wire_phrase(drafts[0]))
            if preview:
                payload["preview_id"] = results[0]["preview_id"] = secrets.token_hex(6)
            score.live_client.send_ui_command("add_draft_track", payload)
    data = {
        "pushed_live": bool(score.live_client),
        "preview": preview,
        "saved_path": path,
        **({"variants": results} if batch else results[0]),
    }
    lines = []
    if preview:
        lines.append(f"已发送 {len(results)} 份预览，主谱未修改。用 context 核对候选。")
    elif score.live_client:
        lines.append("新增轨道请求已发送，请读回确认。")
    if path:
        lines.append(f"草稿已导出至 {path}")
    for row in results:
        detail = f" · 体检范围 {row['lint_scope']}" if args.lint else ""
        if row.get("preview_id"):
            detail += f" · {row['preview_id']}"
        lines.append(f"{row['track_name']} · {row['note_count']} 音{detail}")
        for issue in (row["lint_issues"] or [])[:4]:
            lines.append(
                f"  [{issue['code']}] {issue['track']} @ {issue['location']} {issue['message']}"
            )
    return CommandResult(data=data, text="\n".join(lines))
