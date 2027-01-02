"""生成可单独保存或整谱试听的钢琴缩编。"""

import json

from core.m2i.document import load_score, resolve_track_indices
from core.m2i.patcher import parse_bar_set
from core.m2i.phrases import deliver_arrangement
from core.m2i.piano import reduce_piano
from core.m2i.registry import CommandResult, register_command


def configure(parser):
    parser.epilog = ("例：piano --file input.mid --melody 0 --bass 1 --harmony 2,4 "
                     "--sparse 1-8,31-32 --full 17-24 --out piano.mid。仅含指定轨，不移植控制器。")
    parser.add_argument("--melody", required=True, help="保留全部音符的旋律轨编号或唯一名称")
    parser.add_argument("--bass", help="保留全部音符的低音轨")
    parser.add_argument("--harmony", help="提供内声的轨号，逗号分隔；省略只保留指定外声")
    parser.add_argument("--sparse", help="仅保留外声起音的小节，如 1-8,31-32")
    parser.add_argument("--full", help="允许最多三个同时发声内音的小节，默认最多一个")
    parser.add_argument("--reach", type=int, choices=range(7, 17), default=12, help="单手跨度上限，半音数")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", help="导出到不存在的 MIDI 文件")
    target.add_argument("--preview", action="store_true", help="在钢琴窗比较整谱，采纳会替换整谱")


def _source(tracks, selector, used):
    found = resolve_track_indices(tracks, selector)
    if not selector.strip() or "," in selector or len(found) != 1:
        raise ValueError(f"请用唯一轨号指定声部：{selector}")
    i = found[0]
    if i in used or tracks[i].is_drum or tracks[i].default_muted:
        raise ValueError(f"轨道 {i} 重复、默认静音或属于鼓组，请重新指定")
    used.add(i)
    return tracks[i]


@register_command("piano", summary="将旋律、低音、和声缩编成钢琴稿，默认仅查看取舍和跨度风险",
                  category="03_live_ui", configure_parser=configure)
def handle(ctx, args):
    score = load_score(ctx)
    used = set()
    melody = _source(score.tracks, args.melody, used)
    bass = _source(score.tracks, args.bass, used) if args.bass is not None else None
    harmony = ([_source(score.tracks, s, used) for s in args.harmony.split(",")]
               if args.harmony is not None else [])
    sparse, full = (parse_bar_set(spec) or set() for spec in (args.sparse, args.full))
    if any(b < 1 for b in sparse | full):
        raise ValueError("小节从 1 开始")
    parts, data = reduce_piano(melody, bass, harmony, score.tempo_grid,
                               sparse=sparse, full=full, reach=args.reach)
    data.update(source_tracks=sorted(used), omitted_tracks=sorted(set(range(len(score.tracks)))-used),
                parts=[p.name for p in parts], reach=args.reach,
                notice="仅保留指定声部的音符，不移植原控制器、弯音或混音。跨度是静态估计，需试听复核。")
    data.update(deliver_arrangement(score, parts, "钢琴缩编", args.out, args.preview))
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
