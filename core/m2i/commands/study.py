"""批量读取乐句、段落重复与接缝。"""

import json

from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.performance import performance
from core.m2i.registry import CommandResult, register_command
from core.m2i.study import study
from core.m2i.theory import time_to_bar_beat


def configure(parser):
    parser.epilog = "例：study --file input.mid --bars 1-32 --size 4 --track 0,2。repeat 为近似重复，carry 为跨界音。"
    parser.add_argument("--bars", help="如 9-32，省略读到最后一个起音小节，最多 512 小节")
    parser.add_argument("--track", help="轨号或名称，逗号分隔，默认所有非静音轨")
    parser.add_argument("--size", type=int, default=4, help="比较单位，1–32 小节，默认 4")
    parser.add_argument("--brief", action="store_true", help="省略逐段明细，保留重复摘要与所选分析")
    parser.add_argument("--techniques", action="store_true", help="查起音展开、连击、空档、键长、力度与控制器")
    parser.add_argument("--chord-ms", type=int, help="奏法起音组容差，默认 80 毫秒，允许 0–150")
    parser.add_argument("--intervals", help="按半音差模 12 查同时发声，如 1,11 查小二度、大七度及复音程")


@register_command("study", summary="批量看奏法线索、各段进退、音域、重复与移调、接缝延音",
                  category="02_analysis", configure_parser=configure)
def handle(ctx, args):
    score = load_score(ctx)
    tracks = {}
    if args.track is None:
        tracks = {i: t for i, t in enumerate(score.tracks) if not t.default_muted}
    else:
        for selector in args.track.split(","):
            indices = resolve_track_indices(score.tracks, selector)
            if not selector.strip() or not indices:
                raise ValueError(f"找不到指定的轨道：{selector}")
            tracks.update((i, score.tracks[i]) for i in indices)
    if not tracks:
        raise ValueError("没有匹配的轨道")
    first, last = parse_bar_range(args.bars)
    if last is None:
        end = max((n.start for tr in tracks.values() for n in tr.notes), default=0)
        last = time_to_bar_beat(end, score.tempo_grid)[0]
    intervals = None
    if args.intervals is not None:
        items = [v.strip() for v in args.intervals.split(",")]
        if any(v not in {str(i) for i in range(12)} for v in items):
            raise ValueError("--intervals 需要逗号分隔的 0–11 整数")
        intervals = set(map(int, items))
    if args.chord_ms is not None and not args.techniques:
        raise ValueError("--chord-ms 需搭配 --techniques")
    first = 1 if first is None else first
    data = study(tracks, score.tempo_grid, first, last, args.size, intervals=intervals)
    if args.techniques:
        chord_ms = 80 if args.chord_ms is None else args.chord_ms
        data["techniques"] = {i: performance(t, score.tempo_grid, first, last, chord_ms)
                              for i, t in tracks.items()}
        data["chord_ms"] = chord_ms
        data["guide"] += (" 奏法只列线索，每类前六例。velocity 为最小、中位和最大值，"
                          "median_gate 为相邻单音键长与起音间隔之比的中位数。key_gap 不计踏板，"
                          "不代表实际静音。弯音为原始值。")
    data["file_name"] = score.file_name
    data["size"] = args.size
    if args.brief:
        del data["blocks"]
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
