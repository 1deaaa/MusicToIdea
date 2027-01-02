"""原创多轨草稿的离线组装、检查和导出。"""

import json

from core.m2i.composition import assemble
from core.m2i.document import load_score, save_new_midi
from core.m2i.json_input import read_json_input
from core.m2i.metrics import lint_midi_project
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import time_to_bar_beat
from core.midi.schema import MasterTempoGrid


def configure(parser):
    parser.epilog = ('示例：compose --bpm 92 --part a.json --part b.json --out idea.mid。'
                     '每份 {"tracks":[{"name":"钢琴","program":0,"notes":[[1,1,60,0.5,76]]}]}。'
                     '行是 [全局小节,拍位,音高,四分音符时值,可选力度]，小节与拍位从 1 起。'
                     '同名轨合并，可附顶层 plan 文本。--file 仅借用节拍图。')
    parser.add_argument("--part", action="append", required=True, help="乐句 JSON 文件，可重复指定，标准输入 - 仅一次")
    parser.add_argument("--bpm", type=float, help="新谱 4/4 速度；也可以用 --file 仅借用节拍图")
    parser.add_argument("--out", help="另存独立 MIDI，省略仅检查")


@register_command("compose", summary="按全局小节合并多份多轨原创乐句，默认仅校验，不碰主谱",
                  category="04_project", configure_parser=configure)
def handle(ctx, args):
    if args.part.count("-") > 1:
        raise ValueError("标准输入只能读取一次")
    if ctx.file_override:
        if args.bpm is not None:
            raise ValueError("借用节拍图时不能另设 --bpm")
        grid = load_score(ctx).tempo_grid
    elif args.bpm is not None and 20 <= args.bpm <= 300:
        grid = MasterTempoGrid(bpm=args.bpm, source="compose")
    else:
        raise ValueError("请用 --bpm 指定 20–300 的速度，或用 --file 仅借用原谱节拍图")
    tracks, plans = assemble((read_json_input(p, "--part") for p in args.part), grid)
    data = dict(plans=plans, tracks=[dict(name=t.name, count=len(t.notes),
                onset_bars=[time_to_bar_beat(n.start, grid)[0] for n in (t.notes[0], t.notes[-1])])
                for t in tracks], lint=lint_midi_project(tracks, grid),
                scope="仅包含输入乐句，不含参考谱音符")
    if args.out:
        data["saved_path"] = str(save_new_midi(tracks, args.out, grid))
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
