"""实时分轨混音。每批修改由钢琴窗再次校验，收到对应回执才报告成功。"""

import secrets
import time

from core.m2i.json_input import read_json_input
from core.m2i.registry import CommandResult, register_command
from core.m2i.session import discover_live_session


def configure(parser):
    parser.epilog = (
        "先 mix status --json，按 data.tracks 选择轨号，写入时带 --view 返回的版本。"
        "例：mix set --track 1 --volume 90 --pan -8 --dry-run。"
        "确认后去掉 --dry-run。每次修改自动记忆前一版，mix swap 可来回试听。"
        "批量键 track、volume、pan、muted、solo，后两项用布尔值。"
        "操作指南见 skills/m2i-mixer/SKILL.md。"
    )
    parser.add_argument("action", nargs="?", default="status",
                        choices=("status", "set", "apply", "store", "swap"),
                        help="读状态、单轨设置、批量设置、记住当前、交换试听")
    parser.add_argument("--track", type=int, help="从 0 起的轨号，见 mix status")
    parser.add_argument("--volume", type=int, help="音量百分比 0–150，100 保留原谱")
    parser.add_argument("--pan", type=int, help="声像偏移 -64 到 63，负左正右，0 保留原谱")
    parser.add_argument("--mute", choices=("on", "off"), help="静音")
    parser.add_argument("--solo", choices=("on", "off"), help="独奏")
    parser.add_argument("--plan", help='JSON 数组文件或 -，如 [{"track":0,"volume":90,"pan":-8}]')
    parser.add_argument("--view", help="仅在状态版本匹配时执行，来自 mix status 的 view")
    parser.add_argument("--dry-run", action="store_true", help="仅校验修改并列出预期值")


def validate_rows(rows, count):
    if not isinstance(rows, list) or not rows:
        raise ValueError("需要非空混音数组")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or len(row) < 2:
            raise ValueError("每项需包含 track 和至少一个参数")
        index = row.get("track")
        if type(index) is not int or not 0 <= index < count or index in seen:
            raise ValueError("轨号无效或重复，请重新读取 mix status")
        seen.add(index)
        for key, value in row.items():
            if key in ("volume", "pan"):
                lo, hi = (0, 150) if key == "volume" else (-64, 63)
                if type(value) is not int or not lo <= value <= hi:
                    raise ValueError(f"{key} 需要 {lo} 至 {hi} 的整数")
            elif key in ("solo", "muted"):
                if type(value) is not bool:
                    raise ValueError(f"{key} 需要 true 或 false")
            elif key != "track":
                raise ValueError(f"不支持 {key}，请查看 schema mix")
        if row.get("muted") and row.get("solo"):
            raise ValueError("同一轨不能同时静音和独奏")
        if row.get("muted"):
            row["solo"] = False
        if row.get("solo"):
            row["muted"] = False
    return rows


def read_mix(client):
    state = client.get_ui_context().get("mixer")
    if not state or not state.get("revision"):
        raise ValueError("混音台尚未就绪，请在新版钢琴窗中打开乐谱")
    return state


def summary(state):
    tracks = state["tracks"]
    monitor = state.get("monitor", {})
    warnings = []
    if monitor.get("mode") == "audio":
        warnings.append("当前仅听原声，请切换到仅听 MIDI 再对比")
    if monitor.get("volume") == 0:
        warnings.append("MIDI 总控为零")
    if any(t["solo"] for t in tracks):
        warnings.append("独奏已开启，未独奏的轨道不会发声")
    if tracks and all(t["muted"] or not t["volume"] for t in tracks):
        warnings.append("全部轨道静音或推子为零")
    lines = [*warnings, "轨号 · 乐器 · 音量 · 声像偏移 · 监听"]
    for t in tracks:
        flags = "静音" if t["muted"] else "独奏" if t["solo"] else ""
        lines.append(f'{t["track"]} · {t["name"]} · {t["volume"]}% · {t["pan"]:+d} · {flags}')
    view = state["revision"]
    lines.append(f"版本 {view} · 音量与声像需在混音台写入乐谱后保存")
    return CommandResult(data=dict(view=view, tracks=tracks, comparable=state["comparable"],
                                   monitor=monitor, warnings=warnings),
                         text="\n".join(lines))


@register_command("mix", summary="钢琴窗混音台，读回、分轨调整、整批试听与交换版本",
                  category="03_live_ui", configure_parser=configure)
def handle(ctx, args):
    if ctx.file_override:
        raise ValueError("mix 需要实时钢琴窗，不支持离线文件")
    client = discover_live_session(repo_root=ctx.repo_root, session_file=ctx.session_file)
    if not client:
        raise ValueError("请先打开钢琴窗")
    state = read_mix(client)
    if args.view is not None and args.view != state["revision"]:
        raise ValueError("混音版本已变化，请重新读取 mix status")
    single = dict(track=args.track, volume=args.volume, pan=args.pan)
    if args.mute:
        single["muted"] = args.mute == "on"
    if args.solo:
        single["solo"] = args.solo == "on"
    single = {k: v for k, v in single.items() if v is not None}
    op = args.action
    if (single and op != "set") or (args.plan is not None and op != "apply"):
        raise ValueError("单轨用 mix set，批量用 mix apply --plan")
    if op == "status":
        return summary(state)
    if not state["tracks"]:
        raise ValueError("请先添加乐器")
    rows = []
    if op in ("set", "apply"):
        if op == "apply" and not args.plan:
            raise ValueError("需要 --plan 文件或 -")
        rows = [single] if op == "set" else read_json_input(args.plan, "--plan")
        validate_rows(rows, len(state["tracks"]))
        op = "apply"
    if op == "swap" and not state["comparable"]:
        raise ValueError("没有可交换的版本，先用 mix store 记住当前设置")
    if args.dry_run:
        return CommandResult(data=dict(view=state["revision"], op=op, rows=rows, dry_run=True),
                             text=f"校验通过，未执行 {op}。{rows}")
    ticket = secrets.token_hex(12)
    guard = {key: state[key] for key in ("score", "revision", "version")}
    client.send_ui_command("mix", dict(**guard, op=op, rows=rows, ticket=ticket))
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        time.sleep(.1)
        after = read_mix(client)
        if after.get("ticket") == ticket:
            return summary(after)
        if after["revision"] != state["revision"]:
            break
    raise ValueError("未确认混音结果，请先用 mix status 核对当前版本，避免重复交换")
