"""按段测量 MIDI 起音相对当前网格的偏差，不推定音乐学上的强拍。"""
import json
from collections import defaultdict
from math import floor
from statistics import median

from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.operations import DRUMS
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import bar_beat_to_time, beats_to_time, time_to_bar_beat, time_to_beats


def configure(parser):
    parser.add_argument("--bars", help="小节范围，默认全曲")
    parser.add_argument("--track", help="轨号、名称或逗号分隔的轨号，默认所有发声轨")
    parser.add_argument("--drum", choices=sorted(DRUMS), help="只查一种鼓件")
    parser.add_argument("--subdivision", type=int, default=4, help="每四分音符等分数，默认 4")
    parser.add_argument("--window", type=int, default=8, help="每组小节数，默认 8")


@register_command("grid", summary="分段检查网格偏移、漂移和候选强拍时间", category="02_analysis",
                  configure_parser=configure)
def handle(ctx, args):
    score = load_score(ctx)
    grid = score.tempo_grid
    a, b = parse_bar_range(args.bars)
    step = args.subdivision
    if not 1 <= step <= 32 or args.window < 1 or (args.bars and (not a or not b or a < 1)):
        raise ValueError("请检查小节范围、窗口长度和等分数（1–32）")
    first = a or 1
    groups = defaultdict(list)
    starts = {round(n.start, 5) for i in resolve_track_indices(score.tracks, args.track)
              for t in [score.tracks[i]] if args.track or not t.default_muted
              for n in t.notes if not args.drum or (t.is_drum and n.pitch in DRUMS[args.drum])}
    for t in sorted(starts):
        bar, _ = time_to_bar_beat(t, grid)
        if bar < first or (b and bar > b):
            continue
        q = floor(time_to_beats(t, grid) * step + .5) / step
        groups[first + (bar-first)//args.window * args.window].append(
            (bar, t, (t-beats_to_time(q, grid))*1000))
    if not groups:
        raise ValueError("范围内没有匹配的起音，请核对轨道、小节或鼓件")
    rows = []
    for start, group in groups.items():
        errors = [r[2] for r in group]
        offset = median(errors)
        line = bar_beat_to_time(start, 1, grid)
        rows.append(dict(bar=start, grid_sec=round(line, 4), first_onset_sec=group[0][1],
                         onsets=len(errors), median_ms=round(offset, 2),
                         mad_ms=round(median(abs(e-offset) for e in errors), 2)))
    data = dict(subdivision=step, window=args.window, rows=rows,
                note="正数为晚于最近网格。首个起音未必是强拍。偏移超过半格会折回，请对照原声。")
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
