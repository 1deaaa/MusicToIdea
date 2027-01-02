"""读取预览窗中用户调整过的乐句，按版本派生候选。"""

import json
from pathlib import Path

from core.m2i.document import load_score
from core.m2i.json_input import load_patch_spec
from core.m2i.metrics import lint_midi_project
from core.m2i.patcher import DELTA_OPS, apply_score_patch
from core.m2i.phrases import send_phrase, take_bars
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import pitch_to_name, time_to_bar_beat
from core.m2i.views import track_index
from core.midi.automation import read_automation, wire_automation
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack


def configure(parser):
    parser.add_argument("id", nargs="?", default="", help="候选编号，省略时读当前标签")
    parser.add_argument("--offset", type=int, default=0, help="跳过的音符数")
    parser.add_argument("--limit", type=int, default=96, help="每页音符数，1–512")
    parser.add_argument("--patch", help="从当前草稿派生新候选，使用 patch 数组，轨号为 0")
    parser.add_argument("--take", help="从同乐器的另一份候选取用一段，指定候选编号")
    parser.add_argument("--take-view", help="第二份候选的版本")
    parser.add_argument("--bars", help="从第二份候选取用的连续小节，沿用两份草稿的小节号")
    parser.add_argument("--view", help="修订必填，使用 draft 返回的版本")
    parser.add_argument("--lint", action="store_true", help="只读检查当前候选整轨，包含编辑后的音，不模拟主谱")
    parser.add_argument("--name", help="新候选名称")
    parser.add_argument("--out", help="将当前草稿按工程时间轴另存为独立 MIDI")


def _track(row):
    bends, ccs = read_automation(row)
    return CanonicalTrack(row["name"], row["program"], is_drum=row["is_drum"],
                          pitch_bends=bends, control_changes=ccs,
                          notes=[CanonicalNote(**n) for n in row["notes"]])


def _patch(track, grid, args):
    ops = load_patch_spec(args.patch)
    for op in ops:
        if (not isinstance(op, dict) or op.get("op") not in DELTA_OPS | {"edit_notes", "add_notes", "glide", "cc_curve"}
                or op.get("selection") or op.get("op") in {"dedup_against_tracks", "match_groove"}):
            raise ValueError("草稿仅支持本轨音符操作，请用轨 0 或 edit_notes，不要使用主谱选区")
        if op["op"] == "edit_notes":
            if op.pop("view", args.view) != args.view:
                raise ValueError("逐音修改的 view 与当前草稿不一致")
            _, mapping = track_index([track], {})
            for change in op.get("edits") or []:
                if not isinstance(change, dict) or change.get("key") not in mapping:
                    raise ValueError("使用 draft 返回的短编号，如 n1")
                change["key"] = mapping[change["key"]]
        else:
            op.setdefault("track", 0)
            if str(op["track"]) != "0":
                raise ValueError("独立草稿的轨号为 0")
    return apply_score_patch([track], grid, ops).tracks[0]


def _derive(score, row, track, args):
    if args.view != row["version"]:
        raise ValueError("请重新读取 draft 并携带最新 --view，草稿可能已被编辑")
    if args.name is not None and not args.name.strip():
        raise ValueError("新候选名称不能为空")
    extra = {}
    if args.take:
        other = score.live_client.get_draft(args.take)
        donor = other.get("draft")
        if (other["score_id"] != score.score_id or not donor
                or donor["version"] != args.take_view or args.take == row["preview_id"]):
            raise ValueError("请重新读取另一份候选的编号和版本")
        if row["absolute"] != donor["absolute"]:
            raise ValueError("两份候选的时间基准不一致")
        updated = take_bars(track, _track(donor), args.bars, score.tempo_grid)
        extra = dict(take_id=args.take, take_version=args.take_view)
    else:
        updated = _patch(track, score.tempo_grid, args)
    if not updated.notes or updated == track:
        raise ValueError("修订后没有音符或没有变化")
    updated.name = args.name or track.name + " · 修订"
    preview_id = send_phrase(
        score, updated, parent_id=row["preview_id"], parent_version=args.view,
        origin=row["origin"], absolute=row["absolute"], **extra,
    )
    return CommandResult(
        data=dict(preview_id=preview_id, parent_id=row["preview_id"], count=len(updated.notes)),
        text=f"已发送新候选 {preview_id}，原草稿保留。用 context 确认到达。",
    )


@register_command(
    "draft", summary="读取当前乐句、选中的音与版本，派生新候选、按小节拼接或导出 MIDI",
    category="03_live_ui", configure_parser=configure,
)
def handle(ctx, args):
    if args.offset < 0 or not 1 <= args.limit <= 512:
        raise ValueError("offset 从 0 起，limit 范围 1–512")
    if any((args.take, args.take_view, args.bars)) and not all((args.take, args.take_view, args.bars)):
        raise ValueError("拼接需要 --take、--take-view 和 --bars")
    if sum(map(bool, [args.patch, args.take, args.out, args.lint])) > 1:
        raise ValueError("修订、拼接、导出与只读检查请分开执行")
    if args.name is not None and not (args.patch or args.take):
        raise ValueError("--name 仅用于新候选")
    score = load_score(ctx)
    if not score.live_client:
        raise ValueError("draft 需要打开钢琴窗")
    data = score.live_client.get_draft(args.id)
    row = data.get("draft")
    if not row or data["score_id"] != score.score_id:
        raise ValueError("未找到可编辑草稿，用 context 查看当前工程的候选编号")
    if args.view and args.view != row["version"]:
        raise ValueError("草稿已变化，请重新运行 draft")
    track = _track(row)
    if args.lint:
        report = dict(id=row["preview_id"], view=row["version"], lint_scope="standalone",
                      lint=lint_midi_project([track], score.tempo_grid))
        return CommandResult(data=report, text=json.dumps(report, ensure_ascii=False))
    if args.patch or args.take:
        return _derive(score, row, track, args)
    if args.out:
        path = Path(args.out).expanduser().resolve()
        if path.exists() or path.suffix.lower() not in {".mid", ".midi"}:
            raise ValueError("请指定尚不存在的 .mid 文件名")
        path.parent.mkdir(parents=True, exist_ok=True)
        export_canonical_tracks_to_midi([track], path, tempo_grid=score.tempo_grid)
        return CommandResult(data=dict(saved_path=str(path)), text=f"已导出草稿至 {path}")
    notes = []
    stop = args.offset + args.limit
    for i, n in enumerate(track.notes[args.offset:stop], args.offset):
        bar, beat = time_to_bar_beat(n.start, score.tempo_grid)
        notes.append([f"n{i+1}", bar, round(beat, 4),
                      pitch_to_name(n.pitch, is_drum=track.is_drum), n.pitch,
                      round(n.start, 6), round(n.end, 6), n.velocity])
    picked = data.get("picked")
    result = dict(
        id=row["preview_id"], view=row["version"], name=track.name, program=track.program,
        drum=track.is_drum, edited=row["edited"], count=len(track.notes),
        origin=row["origin"], absolute=row["absolute"],
        picked=f"n{picked+1}" if isinstance(picked, int) and 0 <= picked < len(track.notes) else None,
        next_offset=stop if stop < len(track.notes) else None,
        columns=["key", "bar", "beat", "name", "pitch", "start", "end", "velocity"],
        rows=notes, **wire_automation(track),
    )
    return CommandResult(data=result, text=json.dumps(result, ensure_ascii=False))
