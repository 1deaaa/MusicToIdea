"""向助手返回有界的跨轨调查清单。"""
import json

from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.registry import CommandResult, register_command
from core.m2i.relationships import scan
from core.m2i.theory import bar_beat_to_time


def configure(parser):
    parser.add_argument("--track", help="指定一轨与其余轨对照，或逗号分隔多轨互查")
    parser.add_argument("--bars", help="按起音限定小节范围，默认全曲")
    parser.add_argument("--include-muted", action="store_true", help="包括静音轨")
    parser.add_argument("--limit", type=int, default=12, help="最多返回多少对轨道，默认 12")


@register_command("relationships", summary="跨轨排查短暂换轨、同度加倍和重复乐句，定位至小节与秒数",
                  category="02_analysis", configure_parser=configure)
def handle(ctx, args):
    score = load_score(ctx)
    a, b = parse_bar_range(args.bars)
    if not 1 <= args.limit <= 500 or (args.bars and (not a or not b or a < 1)):
        raise ValueError("请指定正整数小节和 1–500 的 limit")
    grid = score.tempo_grid
    selected = resolve_track_indices(score.tracks, args.track)
    if args.track and not selected:
        raise ValueError("找不到指定轨道")
    focus = selected[0] if args.track and len(selected) == 1 else None
    ids = [i for i, t in enumerate(score.tracks) if not t.is_drum and (args.include_muted or not t.default_muted)
           and (focus is not None or i in selected)]
    if focus is not None and focus not in ids:
        raise ValueError("请选择有调声部，静音轨请加 --include-muted")
    rows = scan(score.tracks, grid, ids, bar_beat_to_time(a, 1, grid) if a else 0.,
                bar_beat_to_time(b+1, 1, grid) if b else float("inf"), focus=focus)
    data = dict(tracks={i: score.tracks[i].name for i in ids}, pairs=len(rows), rows=rows[:args.limit],
                note="returns 是短暂 A→B→A 候选。重叠率按较短轨计算。重复四音示例为两起点秒数与移调半音。请核实真实齐奏和音色。")
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
