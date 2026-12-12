"""向外部智能体提供当前运行时的命令索引与补丁示例。"""

import json

from core.m2i.operations import DRUMS, FIELDS
from core.m2i.registry import REGISTRY, CommandResult, register_command

EXAMPLES = [
    dict(op="scale_velocity", track=0, drum="closed_hat", bars="1-4", factor=0.85),
    dict(op="velocity_ramp", track=1, bars="1-2", first=48, last=93),
    dict(op="repair_velocity", track=0, pitches=[42], strength=0.8),
    dict(op="match_velocity", track=1, bars="5-8", reference_bar=1),
    dict(
        op="edit_notes",
        view="从紧凑视图复制",
        edits=[dict(key="n1", set=dict(pitch="E5"))],
    ),
    dict(op="move_notes", from_track=1, to_track=2, view="从紧凑视图复制", keys=["n7", "n9"]),
    dict(op="copy_phrase", track=1, to_track=2, bars="1-2", destination=5, semitones=7),
    dict(op="glide", track=1, start=0.25, end=0.5, semitones=2, curve="smooth"),
    dict(op="cc_curve", track=1, number=11, start=0, end=2, first=80, last=110),
]


def configure(parser):
    parser.add_argument("topic", nargs="?", default="patch")


@register_command(
    "schema",
    aliases=("examples", "capabilities"),
    summary="列出可用命令、补丁字段和独立示例",
    configure_parser=configure,
)
def handle(ctx, args):
    data = dict(
        commands={s.name: s.summary for s in REGISTRY.all_specs()},
        operations={k: v.split() for k, v in FIELDS.items()},
        drums=DRUMS,
        examples=EXAMPLES,
        usage="示例分别使用，轨道从 0 开始，起止用秒。先 patch --dry-run --json。PowerShell 中优先使用管道传递 JSON 数组，如 '[...]' | .\\m2i.bat patch --patch - --dry-run --json。",
    )
    if args.topic in FIELDS:
        data["operations"] = {args.topic: FIELDS[args.topic].split()}
        data["examples"] = [e for e in EXAMPLES if e["op"] == args.topic]
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False, indent=2))
