"""读出和弦的不同音区，按需把指定层送去单听或另存分谱。"""

import json
from dataclasses import replace
from pathlib import Path

from core.m2i.chord_layers import POSITIONS, chord_groups, layer
from core.m2i.document import load_score, resolve_track_indices
from core.m2i.operations import pitch_number
from core.m2i.patcher import parse_bar_set
from core.m2i.phrases import send_phrase
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import pitch_to_name, time_to_bar_beat
from core.m2i.views import note_index
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalTrack


def configure(parser):
    parser.add_argument("--track", help="单条轨号，选区模式默认当前轨")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--bars", help="小节范围，例如 1-8")
    scope.add_argument("--selection", action="store_true", help="只取当前选中的音")
    parser.add_argument("--part", choices=POSITIONS, default="top", help="顶音、底音、内声、外声")
    parser.add_argument("--chord-ms", type=int, default=35, help="同时起音容差，默认 35 毫秒")
    parser.add_argument("--program", type=int, help="试听或导出的 GM 音色编号")
    parser.add_argument("--semitones", type=int, default=0, help="提取后移调半音数")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=48, help="每页返回音符数，输出文件与预览始终取完整范围")
    parser.add_argument("--preview", action="store_true", help="作为独立新声部预览，保留原和弦")
    parser.add_argument("--out", help="独立导出音符分谱，保留原工程时间位置")


@register_command("layers", summary="提取和弦顶音、底音或内外声部，可单听、换音色加倍、导出分谱",
                  category="02_analysis", configure_parser=configure)
def handle(ctx, args):
    score = load_score(ctx)
    ui = score.ui_context
    selector = args.track if args.track is not None else ui.get("active_track_index") if args.selection else None
    hits = resolve_track_indices(score.tracks, str(selector)) if selector is not None else []
    if len(hits) != 1 or score.tracks[hits[0]].is_drum:
        raise ValueError("请用 --track 指定唯一的非鼓轨")
    ti = hits[0]
    track = score.tracks[ti]
    program = track.program if args.program is None else args.program
    if not 0 <= program <= 127 or not 1 <= args.limit <= 512 or args.offset < 0:
        raise ValueError("program 范围 0–127，limit 范围 1–512，offset 从 0 起")
    if args.preview and not score.live_client:
        raise ValueError("试听需要打开钢琴窗，离线导出用 --out")
    selected = set(ui.get("selected_note_ids", []))
    if args.selection and (not selected or ti != ui.get("active_track_index")):
        raise ValueError("请在目标轨选择音符")
    bars = parse_bar_set(args.bars)
    if not args.selection and (not bars or min(bars) < 1):
        raise ValueError("请指定有效小节范围")
    view, _ = note_index(score)
    base = sum(len(t.notes) for t in score.tracks[:ti])
    indices = {id(n): i for i, n in enumerate(track.notes)}
    notes, rows = [], []
    skipped = partial = groups = 0
    for group in chord_groups(track.notes, args.chord_ms):
        visible = set()
        for n in group:
            if args.selection:
                if score.note_id_map.get((ti, indices[id(n)])) in selected:
                    visible.add(id(n))
            elif time_to_bar_beat(n.start, score.tempo_grid)[0] in bars:
                visible.add(id(n))
        if not visible:
            continue
        if len(group) < 2:
            skipped += 1
            continue
        groups += 1
        partial += int(len(visible) != len(group))
        for n in layer(group, args.part):
            if id(n) not in visible:
                continue
            note = replace(n, pitch=pitch_number(n.pitch + args.semitones))
            notes.append(note)
            bar, beat = time_to_bar_beat(n.start, score.tempo_grid)
            rows.append([f"n{base+indices[id(n)]+1}", bar, round(beat, 4), pitch_to_name(n.pitch),
                         pitch_to_name(note.pitch), n.velocity, len(group)])
    label = {"top":"顶音","bottom":"底音","inner":"内声","outer":"外声"}[args.part]
    draft = CanonicalTrack(track.name + " · " + label, program, notes=sorted(notes, key=lambda n:n.start))
    stop = args.offset + args.limit
    result = dict(track=ti, view=view, part=args.part, groups=groups, partial=partial,
                  skipped_single=skipped, count=len(notes), program=program,
                  columns=["key","bar","beat","source","output","velocity","chord_size"],
                  rows=rows[args.offset:stop], next_offset=stop if stop < len(rows) else None)
    if track.control_changes or track.pitch_bends:
        result["notice"] = "独立声部仅提取音符，原轨通道曲线不随单一声部复制"
    if not notes and (args.out or args.preview):
        raise ValueError("没有匹配的和弦声部，请检查范围、层次和起音容差")
    if args.out:
        path = Path(args.out).expanduser().resolve()
        if path.exists() or path.suffix.lower() not in {".mid", ".midi"}:
            raise ValueError("请指定尚不存在的 .mid 或 .midi 文件")
        path.parent.mkdir(parents=True, exist_ok=True)
        export_canonical_tracks_to_midi([draft], path, tempo_grid=score.tempo_grid)
        result["saved_path"] = str(path)
    if args.preview:
        result["preview_id"] = send_phrase(score, draft, absolute=True)
    return CommandResult(data=result, text=json.dumps(result, ensure_ascii=False))
