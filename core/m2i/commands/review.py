"""按当前谱面查询转谱时保留的补音与管弦归属记录。"""

from collections import defaultdict

from core.m2i.document import load_score, parse_bar_range
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import (
    time_to_bar_beat,
    format_bar_beat,
    pitch_to_name,
    bar_beat_to_time,
)
from core.m2i.views import note_index


def configure(parser):
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--bars", help="按起音所在小节筛选，例如 3-8")
    region.add_argument("--selection", action="store_true", help="框选音符的起止时间")
    parser.add_argument("--kind", choices=("notes", "changes"), default="notes")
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
    summary="查静默补音候选或管弦归属与力度处理记录，可推送片段试听",
    configure_parser=configure,
)
def handle(ctx, args):
    if not 1 <= args.limit <= 128 or args.offset < 0 or not 0 <= args.program <= 127:
        raise ValueError("limit 为 1 到 128，offset 非负，program 为 0 到 127。")
    changes = args.kind == "changes"
    if changes and (args.preview or args.skip_octaves):
        raise ValueError("归属处理记录只供核对，试听与八度过滤适用于补音候选。")
    score = load_score(ctx)
    start, end = _region(score, args)
    by_pitch = defaultdict(list)
    ordinal = 0
    for tr in score.tracks:
        for n in tr.notes:
            ordinal += 1
            if not tr.is_drum and not tr.default_muted:
                by_pitch[n.pitch].append((tr.name, n, f"n{ordinal}"))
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
            extra = dict(current=matches[0] if len(matches) == 1 else None)
        else:
            if any(
                abs(n.start - t) <= 0.08 or (n.start < row["end"] and n.end > t)
                for _, n, _ in peers
            ):
                continue
            extra = {}
        pos = format_bar_beat(*time_to_bar_beat(t, score.tempo_grid))
        rows.append(dict(row, position=pos, name=pitch_to_name(row["pitch"]), **extra))
    rows.sort(key=lambda r: (r["start"], r["pitch"]))
    page = rows[args.offset : args.offset + args.limit]
    data = dict(
        kind=args.kind, total=len(rows), offset=args.offset, rows=page, preview=False
    )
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
            dict(
                preview=True,
                reference=True,
                document_version=score.document_version,
                name="补音参考",
                program=args.program,
                is_drum=False,
                notes=[
                    {k: r[k] for k in ("pitch", "start", "end", "velocity")}
                    for r in page
                ],
            ),
        )
        data["preview"] = True
        lines.append("已发送本页试听，尚未写入主谱。")
    return CommandResult(ok=True, data=data, text="\n".join(lines))
