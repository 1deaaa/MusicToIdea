"""在原和声内比较多种伴奏写法。"""

import json
from pathlib import Path

from core.m2i.arrange import STYLES, arrange
from core.m2i.document import load_score, resolve_track_indices
from core.m2i.patcher import parse_bar_set
from core.m2i.phrases import send_variants
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import time_to_bar_beat
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalTrack


def configure(parser):
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--selection", action="store_true", help="按当前选区生成，可在预览窗替换原选区")
    scope.add_argument("--bars", help="按小节生成独立声部，需指定 --track")
    parser.add_argument("--track", help="单条非鼓轨编号，选区默认当前轨")
    parser.add_argument("--style", default="ideas", help="逗号分隔，ideas 自动比较三种。"+str(STYLES))
    parser.add_argument("--pattern", help="自定义循环，如 low,rest,upper,high，省略 --style 即可")
    parser.add_argument("--chord-ms", type=int, default=35, help="和弦起音容差，默认 35 毫秒")
    parser.add_argument("--step", type=float, default=.5, help="分解步长，以四分音符计，默认八分音符")
    parser.add_argument("--gate", type=float, default=.9, help="分解音的时值占比，0.2–1")
    parser.add_argument("--keep-top", action="store_true", help="重新排列时固定顶音，低音始终固定")
    parser.add_argument("--preview", action="store_true", help="发送候选，不写主谱")
    parser.add_argument("--out", help="单一方案另存独立 MIDI")


@register_command("arrange", summary="保持原和弦音级，生成分解、低音保持、开放排列或平稳连接候选",
                  category="03_live_ui", configure_parser=configure)
def handle(ctx, args):
    score = load_score(ctx)
    ui = score.ui_context
    ti = ui.get("active_track_index") if args.selection else None
    if args.track is not None:
        hits = resolve_track_indices(score.tracks, args.track)
        if len(hits) != 1 or (args.selection and ti != hits[0]):
            raise ValueError("请指定唯一目标轨，选区模式需与激活轨一致")
        ti = hits[0]
    if ti is None or not 0 <= ti < len(score.tracks):
        raise ValueError("小节模式需要 --track，选区模式需要打开钢琴窗")
    if args.preview and not score.live_client:
        raise ValueError("预览需要打开钢琴窗")
    styles = ["wave","pedal","open"] if args.style == "ideas" else [s.strip() for s in args.style.split(",")]
    if args.pattern is not None and args.style == "ideas":
        styles = ["custom"]
    if ("custom" in styles) != bool(args.pattern):
        raise ValueError("自定音型请使用 --pattern low,rest,upper,high")
    if set(styles)-STYLES.keys() or len(styles)!=len(set(styles)):
        raise ValueError("请选择不同的方案 "+str(STYLES))
    if args.out and len(styles)!=1:
        raise ValueError("导出时请用 --style 指定一种方案")
    source = score.tracks[ti]
    selected = set(ui.get("selected_note_ids", []))
    bars = parse_bar_set(args.bars)
    if args.selection:
        included = {id(n) for i,n in enumerate(source.notes) if score.note_id_map.get((ti,i)) in selected}
        if len(included)!=len(selected):
            raise ValueError("选区已变化，请重新读取")
    else:
        if not bars or min(bars)<1:
            raise ValueError("请指定有效小节")
        included = {id(n) for n in source.notes if time_to_bar_beat(n.start,score.tempo_grid)[0] in bars}
    if not included:
        raise ValueError("没有可用音符，请核对选区和小节")
    drafts, rows, skipped = [], [], {}
    for style in styles:
        try:
            notes, stats = arrange(source,included,score.tempo_grid,style,chord_ms=args.chord_ms,
                                   step=args.step,gate=args.gate,keep_top=args.keep_top,pattern=args.pattern)
        except ValueError as exc:
            if len(styles)==1:
                raise
            skipped[style] = str(exc)
            continue
        if not stats["changed"] or any(t.notes==notes for t in drafts):
            skipped[style] = dict(reason="未改变或与已有方案相同", **stats)
            continue
        draft = CanonicalTrack(STYLES[style],source.program,notes=notes)
        drafts.append(draft)
        rows.append(dict(style=style, name=draft.name, count=len(notes), **stats,
                         sample=[[n.pitch,round(n.start,4),round(n.end,4),n.velocity] for n in notes[:8]]))
    if not drafts:
        raise ValueError("没有生成不同的伴奏，请检查完整和弦、时值和参数。"+str(skipped))
    data = dict(track=ti,source_notes=len(included),variants=rows,skipped=skipped)
    if source.pitch_bends or source.control_changes:
        data["notice"] = "候选仅生成音符。原轨曲线留在主谱，请复核踏板与弯音。"
    if args.out:
        path = Path(args.out).expanduser().resolve()
        if path.exists() or path.suffix.lower() not in {".mid",".midi"}:
            raise ValueError("请指定不存在的 MIDI 文件")
        path.parent.mkdir(parents=True,exist_ok=True)
        export_canonical_tracks_to_midi(drafts,path,tempo_grid=score.tempo_grid)
        data["saved_path"] = str(path)
    if args.preview:
        ids = send_variants(score,drafts,absolute=True,source_track=ti,
                            source_ids=sorted(selected) if args.selection else [])
        for row, pid in zip(rows,ids):
            row["preview_id"] = pid
    return CommandResult(data=data,text=json.dumps(data,ensure_ascii=False))
