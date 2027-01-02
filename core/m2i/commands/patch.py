"""`m2i patch` — 修谱、预演与整谱试听，可选谱面检查和声学对比。"""

from __future__ import annotations

import argparse
import secrets
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from core.m2i.acoustic_audit import audit_midi_against_audio
from core.m2i.json_input import load_patch_spec as _load_patch_spec
from core.m2i.document import load_score, reference_audio, parse_bar_range, write_new_midi
from core.m2i.metrics import lint_midi_project
from core.m2i.patcher import DELTA_OPS, apply_score_patch
from core.m2i.phrases import wire_phrase, preview_selection
from core.m2i.registry import CommandContext, CommandResult, register_command
from core.midi.event_patch import prepare_note_edits
from core.midi.exporter import export_canonical_tracks_to_midi


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--patch",
        required=True,
        help="修谱补丁 JSON 文件、数组或标准输入 -，完整操作与示例见 m2i schema",
    )
    parser.add_argument("--out", default=None, help="非破坏性导出精修后的 .mid 文件路径")
    parser.add_argument("--preview", action="store_true", help="将当前选区的逐音变化送入候选窗试听，不改主谱")
    parser.add_argument("--preview-score", action="store_true", help="整谱 A/B 试听，用户采纳前不改主谱")
    parser.add_argument("--brief", action="store_true", help="JSON 只列统计与操作摘要，省略逐音差量")
    parser.add_argument("--name", help="选区或整谱试听方案名")
    parser.add_argument("--apply-live", action="store_true", help="将精修结果推送至活跃钢琴窗（支持单步 Ctrl+Z 撤销）")
    parser.add_argument("--dry-run", action="store_true", help="预演操作并报告差异，不写入文件或钢琴窗")
    parser.add_argument("--lint", action="store_true", help="比较修改前后的谱面提示，默认不做音乐判断")
    parser.add_argument("--audit", action="store_true", help="尝试查找关联原声并做前后声学对比，适合还原转谱")
    parser.add_argument("--audio", help="指定原声并启用前后声学对比")
    parser.add_argument("--verify-bars", help="限制检查范围，如 1-8。单独使用时检查谱面，不限制补丁范围")
    parser.add_argument("--no-audit", action="store_true", help="兼容旧命令，默认已跳过声学对比")


def _score_params(res, version):
    tracks = [
        {**wire_phrase(tr), "muted": tr.default_muted, "is_aux": tr.default_muted and bool(tr.aux_reason),
         "aux_reason": tr.aux_reason, "role": tr.role, "source_index": source}
        for tr, source in zip(res.tracks, res.sources, strict=True)
    ]
    params = dict(tracks=tracks, document_version=version,
                  summary=f"AI 乐理精修已应用（{len(res.op_results)} 项操作 · Ctrl+Z 可撤销）")
    if any(r.op == "align_grid" for r in res.op_results):
        params["tempo_grid"] = asdict(res.grid)
    if res.review is not None:
        params["review"] = res.review
    return params


def _send_live_patch(client, res, version, original) -> bool:
    if res.op_results and all(r.op == "set_program" for r in res.op_results):
        changes = [
            {"track": i, "program": tr.program, **({"name": tr.name} if tr.name != old.name else {})}
            for i, (old, tr) in enumerate(zip(original, res.tracks, strict=True))
            if (old.program, old.name) != (tr.program, tr.name)
        ]
        if changes:
            client.send_ui_command("set_program", {"changes": changes, "document_version": version})
        return bool(changes)
    if res.moves:
        client.send_ui_command("move_notes", {"moves": res.moves, "document_version": version})
        return True
    if res.note_delta and not any(r.op in ("glide", "cc_curve") for r in res.op_results):
        client.send_ui_command("edit_notes", {"edits": res.note_delta, "document_version": version})
        return True
    params = _score_params(res, version)
    params["automation_only"] = all(r.op in ("glide", "cc_curve") for r in res.op_results)
    client.send_ui_command("apply_score_patch", params)
    return True


@register_command(
    "patch",
    summary="多轨批量修谱、预演与试听。按需加 --lint 查谱面或 --audit 对比原声",
    category="03_live_ui",
    configure_parser=_configure,
)
def handle_patch(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx)
    operations = _load_patch_spec(args.patch)
    for item in operations:
        if isinstance(item, dict) and item.get("op") == "edit_notes" and "view" in item:
            from core.m2i.views import note_index
            view, mapping = note_index(score)
            if view != item["view"]:
                raise ValueError("乐谱版本已变化，请重读紧凑视图")
            for change in item["edits"]:
                if not isinstance(change, dict) or change.get("key") not in mapping:
                    raise ValueError("无效的短编号，请重新读取 inspect --view compact")
                change["key"] = mapping[change["key"]]
    preview = args.preview or args.preview_score
    if args.preview and args.preview_score:
        raise ValueError("请选择选区试听或整谱试听中的一种")
    if args.name is not None and (not preview or not args.name.strip()):
        raise ValueError("--name 需要配合试听指定非空名称")
    if preview and (args.dry_run or args.out or args.apply_live):
        raise ValueError("试听请单独使用，不可同时导出或写入主谱")
    if not (args.dry_run or args.out or args.apply_live or preview):
        raise ValueError("请指定 --dry-run、--out、--preview、--preview-score 或 --apply-live")
    if (args.apply_live or preview) and not score.live_client:
        raise ValueError("实时操作请打开钢琴窗，省略 --file")

    # 1. 执行纯函数外科修谱
    res = apply_score_patch(score.tracks, score.tempo_grid, operations, note_id_map=score.note_id_map,
                            selection=set(score.ui_context.get("selected_note_ids", [])), review=score.review)

    events = None
    append_only = all(op.get("append_only") for op in operations)
    if score.source_mode == "file" and all(r.op in DELTA_OPS or r.op == "edit_notes" for r in res.op_results):
        events = prepare_note_edits(score.file_path, score.tracks, res.note_delta)
    elif score.source_mode == "file" and append_only:
        additions = {i: target.notes[len(source.notes):]
                     for i, (source, target) in enumerate(zip(score.tracks, res.tracks, strict=True))
                     if len(target.notes) > len(source.notes)}
        events = prepare_note_edits(score.file_path, score.tracks, [], appended=additions)

    # 分析是可选的，预演和写入共用同一套补丁校验。
    audit = args.audit or args.audio is not None
    if args.no_audit and audit:
        raise ValueError("--no-audit 与 --audit 或 --audio 不能同时使用")
    lint = args.lint or (args.verify_bars is not None and not audit)
    bar_start, bar_end = parse_bar_range(args.verify_bars)
    if lint or audit:
        before_active = [t for t in score.tracks if not t.default_muted] or list(score.tracks)
        after_active = [t for t in res.tracks if not t.default_muted] or list(res.tracks)
    lint_before = lint_after = None
    if lint:
        lint_before = lint_midi_project(before_active, score.tempo_grid, bar_start=bar_start, bar_end=bar_end)
        lint_after = lint_midi_project(after_active, res.grid, bar_start=bar_start, bar_end=bar_end)

    audit_delta: Optional[Dict[str, Any]] = None
    if audit:
        audio_path = reference_audio(score, args.audio)
        if audio_path is not None:
            aud_b = audit_midi_against_audio(
                before_active, score.tempo_grid, audio_path=audio_path, bar_start=bar_start, bar_end=bar_end
            )
            aud_a = audit_midi_against_audio(
                after_active, res.grid, audio_path=audio_path, bar_start=bar_start, bar_end=bar_end
            )
            ov_b, ov_a = aud_b["overall"], aud_a["overall"]
            audit_delta = {
                "audio_name": audio_path.name,
                "bar_range": aud_a["bar_range"],
                "fidelity_before": ov_b["fidelity_score"],
                "fidelity_after": ov_a["fidelity_score"],
                "fidelity_delta": round(ov_a["fidelity_score"] - ov_b["fidelity_score"], 2),
                "chroma_before": ov_b["chroma_similarity"],
                "chroma_after": ov_a["chroma_similarity"],
                "onset_f1_before": ov_b["onset_f1"],
                "onset_f1_after": ov_a["onset_f1"],
                "energy_corr_before": ov_b["energy_correlation"],
                "energy_corr_after": ov_a["energy_correlation"],
                "roughness_before": ov_b["avg_roughness"],
                "roughness_after": ov_a["avg_roughness"],
                "worst_bars_after": aud_a.get("worst_bars", [])[:6],
            }

    # 4. 非 dry-run 模式下导出文件或推送至实时钢琴窗
    saved_path = ""
    pushed_live = False
    preview_id = None
    if args.preview_score:
        preview_id = secrets.token_hex(6)
        params = _score_params(res, score.document_version)
        params.update(preview_id=preview_id, name=args.name or "整谱修订", score_id=score.score_id)
        score.live_client.send_ui_command("preview_score", params)
    elif args.preview:
        preview_id = preview_selection(score, res, args.name, operations)
    elif not args.dry_run:
        if args.out:
            out_p = Path(args.out).expanduser().resolve()
            if score.file_path and out_p == score.file_path.resolve():
                raise ValueError("请为精修版指定不同的输出文件名。")
            if append_only:
                write_new_midi(out_p, events.save if events is not None else
                               lambda path: export_canonical_tracks_to_midi(
                                   res.tracks, path, tempo_grid=res.grid, review=res.review))
            elif events is not None:
                out_p.parent.mkdir(parents=True, exist_ok=True)
                events.save(str(out_p))
            else:
                export_canonical_tracks_to_midi(res.tracks, out_p, tempo_grid=res.grid, review=res.review)
            saved_path = str(out_p)
        if args.apply_live and (res.note_delta or any(r.op not in DELTA_OPS for r in res.op_results)):
            if score.live_client is None:
                return CommandResult(
                    ok=False,
                    error="指定了 `--apply-live`，但未检测到活跃钢琴窗会话。",
                    exit_code=1,
                )
            pushed_live = _send_live_patch(score.live_client, res, score.document_version, score.tracks)

    data = {
        "dry_run": bool(args.dry_run),
        "preview_id": preview_id,
        "note_delta": res.note_delta,
        "moves": res.moves,
        "operations": [
            {
                "index": r.index,
                "op": r.op,
                "summary": r.summary,
                "affected_notes": r.affected_notes,
                "affected_tracks": r.affected_tracks,
                **({"metrics": r.metrics} if r.metrics else {}),
            }
            for r in res.op_results
        ],
        "notes_before": res.notes_before,
        "notes_after": res.notes_after,
        "active_tracks_before": res.active_tracks_before,
        "active_tracks_after": res.active_tracks_after,
        "lint_warnings_before": lint_before["warnings"] if lint else None,
        "lint_warnings_after": lint_after["warnings"] if lint else None,
        "audit_status": "completed" if audit_delta is not None else "unavailable" if audit else "skipped",
        "audit_delta": audit_delta,
        "saved_path": saved_path,
        "pushed_live": pushed_live,
    }

    if lint and not args.brief:
        data.update(lint_before=lint_before, lint_after=lint_after)
    if args.brief:
        data["changed_notes"] = len(data.pop("note_delta"))
        data["moved_notes"] = len(data.pop("moves"))
    mode_tag = "【预演模式】" if args.dry_run else "【已执行】"
    if preview_id:
        mode_tag = f"【已发送试听 {preview_id}，主谱未改】"
    lines = [
        f"## 乐谱外科精修报告 {mode_tag} — `{score.file_name}`",
        f"- **音符总数**：`{res.notes_before}` → `{res.notes_after}`（Δ `{res.notes_after - res.notes_before:+d}`） · **开启轨数**：`{res.active_tracks_before}` → `{res.active_tracks_after}`",
    ]
    if lint:
        lines.append(f"- 谱面警告 {lint_before['warnings']} → {lint_after['warnings']}，请按音乐意图判断。")
        if not args.brief:
            for issue in lint_after["issues"][:4]:
                lines.append(f"  {issue['track']} @ {issue['location']} {issue['message']}")
    if audit and audit_delta is None:
        lines.append("- 未找到关联原声，未做声学对比。")
    if audit_delta is not None:
        lines.append(
            f"- **代理听觉前后对照**（`{audit_delta['audio_name']}` · {audit_delta['bar_range']}）："
            f"综合保真分 **`{audit_delta['fidelity_before']}` → `{audit_delta['fidelity_after']}` ({audit_delta['fidelity_delta']:+.2f})**"
            f" · 色度 `{audit_delta['chroma_before']:.3f}→{audit_delta['chroma_after']:.3f}`"
            f" · 起音F1 `{audit_delta['onset_f1_before']:.3f}→{audit_delta['onset_f1_after']:.3f}`"
            f" · 粗糙度 `{audit_delta['roughness_before']:.3f}→{audit_delta['roughness_after']:.3f}`"
        )
    lines.append("\n### 执行操作清单")
    for r in res.op_results:
        lines.append(f"{r.index + 1}. `[{r.op}]` {r.summary}")
    if saved_path:
        lines.append(f"\n- 已导出精修总谱：`{saved_path}`")
    if pushed_live:
        lines.append("- 已推送至实时钢琴窗（按 `Ctrl+Z` 可一键整批撤销）。")

    return CommandResult(ok=True, data=data, text="\n".join(lines))
