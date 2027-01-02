"""将原谱声部分配到用户选择的编制。"""

import json

from core.m2i.document import load_score
from core.m2i.json_input import read_json_input
from core.m2i.phrases import deliver_arrangement
from core.m2i.registry import CommandResult, register_command
from core.m2i.voicing import revoice


def configure(parser):
    parser.epilog = ('示例：[{"source":0,"program":40},{"source":2,"program":71,"part":"inner",'
                     '"mode":"line","range":[55,76],"bars":[5,8]}]。默认 keep 保留音符，line 选单线并允许八度位移。'
                     'step 也选单线，把同音重复按移动两个半音计费，便于比较。'
                     'part 可用 all、top、bottom、inner、outer 或从高到低的整数序号（从 1 起）。'
                     '只保留指定声部，不复制通道曲线。')
    parser.add_argument("--parts", required=True, help="按输出轨顺序的 JSON 数组、文件或标准输入 -")
    parser.add_argument("--chord-ms", type=int, default=35, help="起音分组容差 0–150 毫秒")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", help="另存新 MIDI")
    target.add_argument("--preview", action="store_true", help="整谱试听，采纳将替换整谱")


@register_command("revoice", summary="按编制重配声部，保留指定音或在实音范围内选平稳单线，默认预演",
                  category="03_live_ui", configure_parser=configure)
def handle(ctx, args):
    score = load_score(ctx)
    specs = read_json_input(args.parts, "--parts")
    parts, reports = revoice(score.tracks, score.tempo_grid, specs, args.chord_ms)
    sources = {r["source"] for r in reports}
    data = dict(parts=reports, omitted_tracks=sorted(set(range(len(score.tracks)))-sources),
                notice="按起音小节筛选，保留跨界音尾。原控制器、弯音与混音不移植。请复核乐器奏法。")
    data.update(deliver_arrangement(score, parts, "声部重配", args.out, args.preview))
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
