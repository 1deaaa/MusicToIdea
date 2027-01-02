"""向外部智能体提供当前运行时的命令索引与补丁示例。"""

import argparse
import json

from core.m2i.operations import DRUMS, FIELDS
from core.m2i.registry import REGISTRY, CommandResult, register_command

EXAMPLES = [
    dict(op="shift_score", milliseconds=80),
    dict(op="shift_notes", track=1, bars="5-8", beats_delta=-0.25),
    dict(op="quantize_notes", track=1, bars="9-12", subdivision=4, strength=0.5),
    dict(op="split_track", track=2, max_pitch=48, name="低声部"),
    dict(op="align_grid", anchors=[[2, 2.1], [6, 10.2]], tail_bpm=120),
    {"op": "mute_track", "track": 1, "reason": "暂时单听其他声部"},
    {"op": "unmute_track", "track": 1},
    {"op": "set_program", "track": 1, "program": 73},
    {
        "op": "prune_notes",
        "track": 1,
        "bars": "1-2",
        "max_duration_sec": 0.04,
        "only_artifacts": True,
    },
    {"op": "delete_bars", "track": 1, "bars": "5-6"},
    {"op": "keep_bars", "track": 1, "bars": "1-4"},
    {"op": "transpose_notes", "track": 1, "selection": True, "semitones": 2},
    {"op": "merge_tracks", "from_track": 2, "to_track": 1, "remove_source": False},
    {"op": "legato_stitch", "track": 1, "bars": "1-2", "max_gap_sec": 0.06},
    {
        "op": "add_notes",
        "track": 1,
        "notes": [{"pitch": "A4", "start": 0.5, "end": 1.0}],
    },
    {
        "op": "dedup_against_tracks",
        "track": 1,
        "bars": "1-2",
        "reference_tracks": [2],
        "onset_tol_sec": 0.04,
    },
    {"op": "adjust_durations", "track": 1, "selection": True, "scale": 0.9},
    dict(op="scale_velocity", track=0, drum="closed_hat", bars="1-4", factor=0.85),
    dict(op="velocity_ramp", track=1, bars="1-2", first=48, last=93),
    dict(op="repair_velocity", track=0, pitches=[42], strength=0.8),
    dict(op="strum", track=1, selection=True, spread_ms=32, strength=0.8),
    dict(op="scale_velocity", track=1, selection=True, chord_part="inner", factor=0.85),
    dict(op="match_groove", track=1, reference_track=2, reference_drum="kick",
         selection=True, strength=0.6, velocity_strength=0, window_ms=65),
    dict(op="match_velocity", track=1, bars="5-8", reference_bar=1),
    dict(
        op="edit_notes",
        view="从紧凑视图复制",
        edits=[dict(key="n1", set=dict(pitch="E5"))],
    ),
    dict(
        op="move_notes",
        from_track=1,
        to_track=2,
        view="从紧凑视图复制",
        keys=["n7", "n9"],
    ),
    dict(op="copy_phrase", track=1, to_track=2, bars="1-2", destination=5, semitones=7),
    dict(op="glide", track=1, start=0.25, end=0.5, semitones=2, curve="smooth"),
    dict(op="cc_curve", track=1, number=11, start=0, end=2, first=80, last=110),
]


def configure(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("topic", nargs="?", default="patch")
    mode.add_argument("--brief", action="store_true", help="只列命令和补丁名称，再按名称查字段与示例")


@register_command(
    "schema",
    aliases=("examples", "capabilities"),
    summary="列出可用命令、补丁字段和独立示例",
    configure_parser=configure,
)
def handle(ctx, args):
    if args.brief:
        data = dict(commands=[s.name for s in REGISTRY.all_specs()], operations=list(FIELDS),
                    usage="schema 名称 查具体语法。operations 是 patch --patch 的 JSON 操作，不是命令行开关。")
        return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
    if args.topic != "patch" and args.topic not in FIELDS:
        spec = next(
            (
                s
                for s in REGISTRY.all_specs()
                if args.topic == s.name or args.topic in s.aliases
            ),
            None,
        )
        if spec is None:
            raise ValueError("未知命令或补丁操作，请先运行 m2i schema")
        parser = argparse.ArgumentParser(
            prog=f"m2i {spec.name}", description=spec.summary
        )
        if spec.configure_parser:
            spec.configure_parser(parser)
        info = {
            "command": spec.name,
            "aliases": list(spec.aliases),
            "help": parser.format_help(),
        }
        if spec.name == "arrange":
            info["examples"] = ["arrange --selection --style ideas --preview",
                                "arrange --selection --pattern low,rest,upper,high --preview",
                                "arrange --selection --style up,wave,pulse --step 0.5 --gate 0.85 --preview",
                                "arrange --track 0 --bars 1-8 --style smooth --keep-top --out 连接.mid"]
            info["usage"] = ("默认只分析。分解沿用原音高，step 为四分音符倍数，短和弦会缩小步长。"
                             "open、smooth 保留低音，允许上声部八度移位。选区预览支持替换，小节模式仅加轨。")
        if spec.name == "texture":
            info["usage"] = ("mean_voices 按非鼓音符实际键长加权，不展开踏板。entered/exited 相对前一小节。"
                             "doubling_candidates 是近同时同音或八度起音线索。对照两段用 diff --texture。")
        if spec.name == "layers":
            info["examples"] = ["layers --selection --part inner --json",
                                "layers --track 0 --bars 1-8 --part bottom --program 33 --semitones -12 --preview"]
            info["usage"] = "按整轨起音分组后与选区相交。跳过单音。顶音不必然是旋律，底音不必然是根音。"
        if spec.name == "draft":
            info["usage"] = (
                "draft --json 读取当前候选。按返回的 id 和 view 执行 "
                "draft 编号 --view 版本 --patch - --name 新方案。使用轨 0，支持 glide 和 cc_curve，"
                "修改仅派生新候选。拼接用 draft 编号A --view 版本A --take 编号B --take-view 版本B --bars 3-4。"
                "用 draft 编号 --out 文件.mid 导出原时间轴草稿。"
            )
            info["examples"] = [
                dict(op="edit_notes", edits=[dict(key="n1", set=dict(velocity=75))]),
                dict(op="scale_velocity", track=0, factor=0.9),
            ]
        if spec.name == "propose-track":
            info["examples"] = [
                {
                    "pitch": "F#4",
                    "bar": 2,
                    "beat": 1,
                    "duration_beats": 0.5,
                    "velocity": 76,
                },
                {"pitch": 67, "start": 0.5, "end": 1.2},
            ]
            info["variants"] = [
                {
                    "name": "上行",
                    "program": 73,
                    "notes": [{"pitch": "D5", "start": 0, "end": 1}],
                    "automation": [dict(op="glide", start=0.15, end=0.45, semitones=1, curve="smooth"),
                                   dict(op="cc_curve", number=11, start=0, end=0.7, first=75, last=110)],
                },
                {
                    "name": "下行",
                    "program": 71,
                    "notes": [{"pitch": "B4", "start": 0, "end": 1}],
                },
            ]
            info["usage"] = (
                "单方案可直接传 variants 中的对象，多方案传含 variants 的对象，用 --preview --notes-json -。"
                "automation 复用 glide、cc_curve，秒数与音符同轴。也支持原始 pitch_bends=[[秒,有符号值]] "
                "和 control_changes=[{number,time,value}]。"
            )
        return CommandResult(
            data=info, text=json.dumps(info, ensure_ascii=False, indent=2)
        )
    data = dict(
        commands={s.name: s.summary for s in REGISTRY.all_specs()},
        operations={k: v.split() for k, v in FIELDS.items()},
        drums=DRUMS,
        examples=EXAMPLES,
        usage="用 schema 命令名查实时参数，如 schema propose-track。示例分别使用，轨道从 0 开始，起止用秒。先 patch --dry-run --json。PowerShell 中优先使用管道传递 JSON 数组，如 '[...]' | .\\m2i.bat patch --patch - --dry-run --json。",
    )
    if args.topic == "patch":
        spec = REGISTRY.get("patch")
        if spec and spec.configure_parser:
            parser = argparse.ArgumentParser(prog="m2i patch", description=spec.summary)
            spec.configure_parser(parser)
            data["help"] = parser.format_help()
    if args.topic in ("shift_notes", "shift_score"):
        data["usage"] = ("milliseconds 与 beats_delta 二选一。正值推迟，拍数以四分音符计，越过零秒则拒绝。"
                         "shift_score 包括静音轨、控制器、弯音和暂存音。shift_notes 仅移动筛选的音符。")
    if args.topic == "add_notes":
        data["usage"] = ("notes 支持音符对象或 [小节,拍位,音高,四分音符时值,可选力度]。"
                         "续写用 append_only:true，起音须在该轨末音结束后或同刻。"
                         "本批只能含这种操作，保留原音。检查轨尾控制器的延续效果。")
    if args.topic == "align_grid":
        data["usage"] = ("首小节在零秒。anchors 为递增的 [小节号, 原声秒数]，从第 2 小节起。"
                         "替换锚点区间内的速度变化，保留音符时刻。指定 tail_bpm 将后续改为恒速。")
    if args.topic == "quantize_notes":
        data["usage"] = "subdivision 为每四分音符等分数，4 即十六分音符。strength 从 0 到 1，保持音长。"
    if args.topic == "split_track":
        data["usage"] = "指定部分音符与新轨名称 name，新轨沿用原轨音色和控制器。"
    if args.topic in ("move_notes", "merge_tracks"):
        data["usage"] = ("按范围移动或归并时，默认只去掉与目标原有音同音高、同一时刻起音的音。"
                         "avoid_overlap:false 保留齐奏，独立声部宜分轨。转谱排重可显式给 dedup_tol_sec。"
                         "短编号换轨独立提交，同键重叠拒绝。")
    if args.topic == "strum":
        data["usage"] = ("spread_ms 为整组首尾起音差，正值低到高，负值高到低，0 收齐。"
                         "strength 为 0–1，默认 1。保留音尾，跳过不完整或有碰撞的组。")
    if args.topic == "match_groove":
        data["usage"] = (
            "同一时段按双向最近起音匹配。reference_track 为参考轨，reference_drum 可限定鼓件。"
            "strength 默认 0.6，velocity_strength 默认 0，均为 0–1。window_ms 默认 65，上限 120。"
            "仅调整选区或 bars 内音符。可用 patch --preview 先试听选区。"
        )
    if args.topic == "patch" or "chord_part" in FIELDS.get(args.topic, ""):
        data["chord_part"] = ("top 顶音、bottom 底音、inner 内声、outer 外声。默认 chord_ms=35。"
                              "按整轨分组后再与选区或小节相交，跳过单音。可先用 layers 核对。")
    if args.topic == "set_program":
        data["usage"] = ("整条非鼓轨换音色。track 与 GM program 都从 0 开始，program 为 0–127 整数。"
                         "省略 name 保留轨名。先 patch --dry-run，再单独 --apply-live 或 --out。"
                         "选乐器见 skills/m2i-instrument-choice/SKILL.md。")
    if args.topic in FIELDS:
        data["operations"] = {args.topic: FIELDS[args.topic].split()}
        data["examples"] = [e for e in EXAMPLES if e["op"] == args.topic]
        if args.topic == "add_notes":
            data["examples"].append(dict(op="add_notes", track=1, append_only=True, notes=[[13, 1, 67, .5, 78]]))
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False, indent=2))
