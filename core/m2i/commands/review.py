"""按当前谱面查询转谱时保留的补音与管弦归属记录。"""

from collections import defaultdict

from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import (
    bar_beat_to_time,
    format_bar_beat,
    pitch_to_name,
    time_to_bar_beat,
)
from core.m2i.views import note_index


def configure(parser):
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--bars", help="按起音所在小节筛选，例如 3-8")
    region.add_argument("--selection", action="store_true", help="框选音符的起止时间")
    parser.add_argument("--kind", choices=("notes", "changes", "held"), default="notes")
    parser.add_argument("--track", help="暂存原音的来源轨道，可按名称或索引选择")
    parser.add_argument(
        "--restore", help="仅实时恢复明确指定的暂存编号，如 h3,h6，须提供 --version"
    )
    parser.add_argument("--version", help="上次查询的暂存文档版本")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--preview", action="store_true", help="在钢琴窗单听本页候选")
    parser.add_argument(
        "--program", type=int, default=0, help="试听用 GM 音色，0 到 127"
    )
    parser.add_argument(
        "--skip-octaves", action="store_true", help="排除有低八度同时起音的候选"
    )


def _region(score, args):
    if args.selection:
        ids = set(map(str, score.ui_context.get("selected_note_ids", [])))
        selected = [
            score.tracks[i].notes[j]
            for (i, j), key in score.note_id_map.items()
            if str(key) in ids
        ]
        if not selected:
            raise ValueError("请先框选音符，离线文件请使用 --bars。")
        return min(n.start for n in selected), max(n.end for n in selected)
    lo, hi = parse_bar_range(args.bars)
    if (lo is not None and lo < 1) or (hi is not None and hi < 1):
        raise ValueError("小节从 1 开始。")
    return (
        bar_beat_to_time(lo, 1, score.tempo_grid) if lo else 0,
        bar_beat_to_time(hi + 1, 1, score.tempo_grid) if hi else float("inf"),
    )


@register_command(
    "review",
    summary="查静默补音、原轨暂存与管弦调整记录，支持片段试听和按编号恢复",
    configure_parser=configure,
)
def handle(ctx, args):
    if not 1 <= args.limit <= 128 or args.offset < 0 or not 0 <= args.program <= 127:
        raise ValueError("limit 为 1 到 128，offset 非负，program 为 0 到 127。")
    changes = args.kind == "changes"
    if args.kind == "held":
        if args.skip_octaves or args.program:
            raise ValueError("暂存音沿用原音色，请用 --track 选择来源轨道。")
        return held_review(load_score(ctx), args)
    if args.track or args.restore or args.version:
        raise ValueError("--track、--restore、--version 仅适用于 --kind held")
    if changes and (args.preview or args.skip_octaves):
        raise ValueError("归属处理记录只供核对，试听与八度过滤适用于补音候选。")
    score = load_score(ctx)
    start, end = _region(score, args)
    by_pitch = defaultdict(list)
    intervals = defaultdict(list)
    ordinal = 0
    for tr in score.tracks:
        for n in tr.notes:
            ordinal += 1
            if not tr.is_drum and not tr.default_muted:
                if changes:
                    by_pitch[n.pitch].append((tr.name, n, f"n{ordinal}"))
                else:
                    intervals[n.pitch].append((n.start, n.end))
    if not changes:
        for n in score.review.get("held", []):
            intervals[n["pitch"]].append((n["start"], n["end"]))
    rows = []
    for row in score.review.get(args.kind, []):
        t = row["start"]
        if not start <= t < end or (args.skip_octaves and row["octave"]):
            continue
        peers = by_pitch[row["pitch"]]
        if changes:
            name = row["target"] or row["source"]
            matches = [
                key
                for track, n, key in peers
                if name == track
                and abs(n.start - t) < 0.01
                and abs(n.end - row["end"]) < 0.02
                and n.velocity == row["after"]
            ]
            extra = {"current": matches[0] if len(matches) == 1 else None}
        else:
            if any(
                abs(a - t) <= 0.08 or (a < row["end"] and b > t)
                for a, b in intervals[row["pitch"]]
            ):
                continue
            extra = {}
        pos = format_bar_beat(*time_to_bar_beat(t, score.tempo_grid))
        rows.append(dict(row, position=pos, name=pitch_to_name(row["pitch"]), **extra))
    rows.sort(key=lambda r: (r["start"], r["pitch"]))
    page = rows[args.offset : args.offset + args.limit]
    data = {
        "kind": args.kind,
        "total": len(rows),
        "offset": args.offset,
        "rows": page,
        "preview": False,
    }
    if changes:
        data["view"] = note_index(score)[0]
        lines = [
            f"转谱处理记录 {len(rows)} 条，current 仅标记仍与原记录吻合的音。view={data['view']}"
        ]
        for r in page:
            lines.append(
                f"{r['position']} {r['name']} {r['source']}→{r['target'] or '原轨'} 力度 {r['velocity']}→{r['after']} "
                f"弦相对管 {r['strings_db']:+.1f} dB，起音支持（混/弦/管）{int(r['mix_onset'])}/{int(r['strings_onset'])}/{int(r['wind_onset'])} {r['current'] or '需重新定位'}"
            )
    else:
        lines = [f"未采纳的静默候选 {len(rows)} 音，音色未定，低八度同起需排查倍频。"]
        for r in page:
            lines.append(
                f"{r['position']} {r['name']} {r['start']:.3f}–{r['end']:.3f}s 力度 {r['velocity']}"
                + (" 低八度同起" if r["octave"] else "")
            )
    if args.preview:
        if not score.live_client or not page:
            raise ValueError("试听需要实时钢琴窗及非空候选页。")
        score.live_client.send_ui_command(
            "add_draft_track",
            {
                "preview": True,
                "reference": True,
                "document_version": score.document_version,
                "name": "补音参考",
                "program": args.program,
                "is_drum": False,
                "notes": [
                    {k: r[k] for k in ("pitch", "start", "end", "velocity")}
                    for r in page
                ],
            },
        )
        data["preview"] = True
        lines.append("已发送本页试听，尚未写入主谱。")
    return CommandResult(ok=True, data=data, text="\n".join(lines))


def held_review(score, args):
    """按原轨定位暂存音，与无来源的补音候选分开。"""
    if args.restore is not None and (
        not args.restore or not args.version or args.preview
    ):
        raise ValueError("恢复须明确提供暂存编号与 --version，不可同时 --preview")
    if args.version and args.version != score.document_version:
        raise ValueError("暂存版本已变化，请重新读取 review --kind held")
    start, end = _region(score, args)
    allowed = set(resolve_track_indices(score.tracks, args.track))
    targets = defaultdict(list)
    for i, tr in enumerate(score.tracks):
        if not tr.is_drum:
            targets[tr.name, tr.program].append(i)
    rows = []
    for j, row in enumerate(score.review.get("held", [])):
        t = row["start"]
        if not start <= t < end:
            continue
        choices = targets[row["source"], row["program"]]
        track = choices[0] if len(choices) == 1 else None
        if args.track and track not in allowed:
            continue
        conflict = track is None or any(
            n.pitch == row["pitch"] and min(n.end, row["end"]) - max(n.start, t) > 0.001
            for n in score.tracks[track].notes
        )
        rows.append(
            dict(
                row,
                reason_text=(
                    "其他伴奏里的钢琴音，原曲前后 100 毫秒内没有检测到同音高起音"
                    if row.get("reason") == "other_piano"
                    else "其他伴奏的密集和弦，原曲与侧声道未检测到对应音高，请对照原曲判断是否恢复"
                    if row.get("reason") == "other_chord"
                    else "合成器与接回的电吉他反复同度起音，请核对是否为真实齐奏"
                    if row.get("reason") == "guitar_double"
                    else "疑似高音加倍，管乐分轨较弱，其他声部已有同音"
                    if row.get("reason") == "upper_double"
                    else "原曲和分轨均弱"
                ),
                record=j,
                id=f"h{j + 1}",
                track=track,
                conflict=conflict,
                position=format_bar_beat(*time_to_bar_beat(t, score.tempo_grid)),
                name=pitch_to_name(row["pitch"]),
            )
        )
    rows.sort(key=lambda r: (r["start"], r["pitch"]))
    page = rows[args.offset : args.offset + args.limit]
    if args.restore:
        ids = [s.strip() for s in args.restore.split(",")]
        if len(set(ids)) != len(ids) or len(ids) > 128:
            raise ValueError("一次恢复 1 至 128 个不同编号")
        page = [r for r in rows if r["id"] in ids]
        if len(page) != len(ids) or any(r["conflict"] for r in page):
            raise ValueError("编号已变化、超出范围或原轨有冲突，请重新读取")
    data = {
        "kind": "held",
        "version": score.document_version if score.live_client else None,
        "total": len(rows),
        "offset": args.offset,
        "rows": page,
        "preview": False,
        "sounding": False,
        "reason": "暂存音请按每条记录的原因复核，恢复时应回原轨，避免按漏音重复新增。",
    }
    lines = [
        f"暂存原音 {len(rows)} 个，未播放。分数依次为原曲和分轨峰值。恢复到原轨，不新增乐器。"
    ]
    if data["version"]:
        lines.append(f"文档版本 {score.document_version}")
    for r in page:
        status = "需重新定位" if r["conflict"] else f"轨 {r['track']}"
        evidence = "" if r["mix"] is None else f" 证据 {r['mix']:.4f}/{r['stem']:.4f}"
        lines.append(
            f"{r['id']} {r['position']} {r['source']}（{status}）{r['name']} {r['start']:.3f}–{r['end']:.3f}s 力度 {r['velocity']}{evidence} · {r['reason_text']}"
        )
    if args.preview or args.restore:
        if not score.live_client or not page:
            raise ValueError("试听或恢复需要实时钢琴窗及非空暂存记录。")
        if len({(r["source"], r["program"]) for r in page}) != 1:
            raise ValueError("同一页包含多种来源，请用 --track 选择单一原轨。")
        score.live_client.send_ui_command(
            "restore_held" if args.restore else "preview_held",
            {
                "indices": [r["record"] for r in page],
                "document_version": score.document_version,
            },
        )
        data["preview"] = args.preview
        if args.restore:
            data["restore_requested"] = len(page)
            lines.append("恢复请求已入队，需读回原轨确认。")
        else:
            lines.append("已请求按原音色试听。确认后可在钢琴窗恢复原轨。")
    return CommandResult(data=data, text="\n".join(lines))
