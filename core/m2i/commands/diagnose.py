"""为乐句校谱提供候选、反例和上下文。"""

from collections import defaultdict, Counter
import json

from core.m2i.document import load_score, resolve_track_indices, parse_bar_range
from core.m2i.operations import reference_levels
from core.m2i.registry import register_command, CommandResult
from core.m2i.theory import time_to_bar_beat, pitch_to_name, compile_semantic_notes
from core.m2i.views import note_index


def configure(parser):
    parser.add_argument("--track", help="轨道编号或名称，编号从 0 开始")
    parser.add_argument("--bars", help="限制小节范围，如 1-8")
    parser.add_argument("--selection", action="store_true", help="复核当前框选音符")
    parser.add_argument("--limit", type=int, default=30, help="每页条数，默认 30")
    parser.add_argument("--offset", type=int, default=0, help="上一页返回的 next_offset")


def analyze(score, args, mode):
    if args.limit < 1 or args.offset < 0:
        raise ValueError("limit 须为正整数，offset 不能为负")
    lo, hi = parse_bar_range(args.bars)
    selected = set(score.ui_context.get("selected_note_ids", []))
    if args.selection and not selected:
        raise ValueError("没有选中音符")
    view, _ = note_index(score)
    fields = compile_semantic_notes(
        score.tracks, score.tempo_grid, note_id_map=score.note_id_map
    )
    flags = {
        (n.track_index, n.note_id): n.artifact_flags for n in fields if n.artifact_flags
    }
    findings = []
    tracks = resolve_track_indices(score.tracks, args.track)
    serial = 0
    for i, tr in enumerate(score.tracks):
        serial += len(tr.notes)
        if i not in tracks or (tr.default_muted and args.track is None):
            continue
        rows = [(n, *time_to_bar_beat(n.start, score.tempo_grid)) for n in tr.notes]
        levels = reference_levels(rows, drums=tr.is_drum)
        keys = {
            id(n): f"n{serial - len(rows) + j + 1}" for j, (n, _, _) in enumerate(rows)
        }
        bars = defaultdict(list)
        visible = set()
        for j, (n, b, t) in enumerate(rows):
            bars[b].append((t, n))
            nid = score.note_id_map.get((i, j), f"t{i}_n{j}")
            if (
                (lo and b < lo)
                or (hi and b > hi)
                or (args.selection and nid not in selected)
            ):
                continue
            visible.add(id(n))
            base = dict(
                track=i,
                bar=b,
                beat=t,
                id=keys[id(n)],
                pitch=n.pitch,
                velocity=n.velocity,
            )
            if mode != "motifs" and id(n) in levels:
                target, count = levels[id(n)]
                findings.append(
                    dict(base, kind="velocity", candidate=target, peers=count)
                )
            if mode == "anomalies" and (i, nid) in flags:
                findings.append(dict(base, kind="artifact", flags=flags[i, nid]))
        if mode == "dynamics":
            continue
        by_rhythm = defaultdict(list)
        for b, items in bars.items():
            items.sort(key=lambda pair: (pair[0], pair[1].pitch))
            if len(items) >= 3:
                by_rhythm[tuple(round(t * 4) for t, _ in items)].append(b)
        for rhythm, group in by_rhythm.items():
            if len(group) < 2:
                continue
            patterns = {b: tuple(n.pitch for _, n in bars[b]) for b in group}
            for pos, b in enumerate(group):
                pitches = patterns[b]
                if not any(id(n) in visible for _, n in bars[b]):
                    continue
                matches = []
                for other in group[max(0, pos - 16) : pos + 17]:
                    seq = patterns[other]
                    if b == other:
                        continue
                    shift = (
                        Counter(p - q for p, q in zip(pitches, seq)).most_common(1)[0][
                            0
                        ]
                        if not tr.is_drum
                        else 0
                    )
                    errors = [
                        k
                        for k, (p, q) in enumerate(zip(pitches, seq))
                        if p - q != shift
                    ]
                    if len(errors) <= 1:
                        matches.append((other, shift, errors))
                if mode == "motifs" and matches:
                    findings.append(
                        dict(track=i, bar=b, kind="motif", matches=matches[:12])
                    )
                if mode != "anomalies" or tr.is_drum:
                    continue
                for k, (beat, n) in enumerate(bars[b]):
                    if id(n) not in visible:
                        continue
                    votes = Counter(patterns[o][k] + s for o, s, _ in matches)
                    if votes:
                        p, count = votes.most_common(1)[0]
                        if (
                            0 <= p <= 127
                            and p != n.pitch
                            and count >= 2
                            and count > len(matches) * 0.6
                        ):
                            findings.append(
                                dict(
                                    kind="octave"
                                    if abs(p - n.pitch) == 12
                                    else "pitch",
                                    track=i,
                                    bar=b,
                                    beat=beat,
                                    id=keys[id(n)],
                                    pitch=n.pitch,
                                    candidate=p,
                                    name=pitch_to_name(p),
                                    peers=count,
                                )
                            )
    # 先展示稀少的错音和八度，再按力度突变幅度排序。
    priority = {"pitch": 0, "octave": 0, "artifact": 1, "velocity": 2}
    findings.sort(
        key=lambda r: (
            priority.get(r["kind"], 0),
            -abs(r["candidate"] - r["velocity"]) if r["kind"] == "velocity" else 0,
        )
    )
    start = args.offset
    page = findings[start : start + args.limit]
    data = dict(
        view=view,
        total=len(findings),
        items=page,
        next_offset=start + len(page) if start + len(page) < len(findings) else None,
    )
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False, indent=2))


def handler(mode):
    return lambda ctx, args: analyze(load_score(ctx), args, mode)


for name, summary in (
    ("motifs", "按节奏检索同轨重复、移调及单音变化"),
    ("dynamics", "查找同键同拍的异常力度"),
    ("anomalies", "按局部同类乐句定位错音、八度与力度候选"),
):
    register_command(
        name, summary=summary, category="02_analysis", configure_parser=configure
    )(handler(name))
