"""编曲结构与织体观察。"""

import json

from core.m2i.document import load_score, parse_bar_range
from core.m2i.registry import CommandResult, register_command
from core.m2i.texture import texture


def configure(parser):
    parser.add_argument("--bars", required=True, help="要观察的小节，如 9-24，最多 512 小节")
    parser.add_argument("--include-muted", action="store_true", help="包括默认静音的轨道")


@register_command("texture", summary="逐小节查看声部进退、长音厚度、鼓点、音域及同音和八度加倍线索",
                  category="02_analysis", configure_parser=configure)
def handle(ctx,args):
    score = load_score(ctx)
    data = texture(score.tracks,score.tempo_grid,*parse_bar_range(args.bars),
                   include_muted=args.include_muted)
    return CommandResult(data=data,text=json.dumps(data,ensure_ascii=False))
