"""确定性乐谱外科精修引擎（Score Surgical Patcher）。

专为 AI 音乐精修技能（`m2i-score-restoration`）设计，将大模型基于乐理与声学证据作出的
结构化修谱决策（JSON Patch）确定性地执行到 `CanonicalTrack[]` 上：
- 严格保留未改动音符的微时间（Rubato / 摇摆）、CC64 延音踏板、原始节拍网与音轨元信息；
- 每条原子操作均有明确的小节/音高/力度作用域与日志统计，杜绝“大模型重写整份 MIDI 导致灾难性走形”；
- 纯函数无 UI/HTTP 依赖，100% 可单元测试与 `--dry-run` 预演。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.m2i.chord_layers import chord_groups, layer
from core.m2i.groove import match_groove
from core.m2i.timing import anchor_grid, retime_notes, shift_score
from core.m2i.operations import DRUMS, validate, reference_levels, curve, pitch_number, parse_note
from core.m2i.note_edits import edit_notes
from core.m2i.document import resolve_track_indices
from core.m2i.theory import (
    beats_to_time, time_to_beats,
    bar_beat_to_time,
    compile_semantic_notes,
    estimate_key,
    time_to_bar_beat,
)
from core.midi.postprocess import sanitize_track_notes
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid

DELTA_OPS = {"shift_notes", "quantize_notes", "strum", "match_groove", "scale_velocity", "velocity_ramp", "match_velocity", "repair_velocity",
             "transpose_notes", "prune_notes", "delete_bars", "keep_bars", "adjust_durations",
             "dedup_against_tracks"}

_PC_MAP: Dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}


@dataclass
class PatchOpResult:
    """单条修谱操作的执行日志。"""

    index: int
    op: str
    summary: str
    affected_notes: int = 0
    affected_tracks: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PatchApplyResult:
    """整套修谱补丁的执行结果。"""

    tracks: List[CanonicalTrack]
    op_results: List[PatchOpResult]
    notes_before: int
    notes_after: int
    active_tracks_before: int
    active_tracks_after: int
    grid: MasterTempoGrid = field(default_factory=MasterTempoGrid)
    review: Optional[dict] = None
    sources: List[Optional[int]] = field(default_factory=list)
    note_delta: List[Dict[str, Any]] = field(default_factory=list)
    moves: List[Dict[str, Any]] = field(default_factory=list)


def parse_bar_set(spec: Any) -> Optional[Set[int]]:
    """解析小节集合（支持 `'17-20'`、`'1-4,13-20'`、`[5, 6, 7]` 或 `None`）。"""
    if spec is None or spec == "":
        return None
    if isinstance(spec, (list, tuple, set)):
        out: Set[int] = set()
        for item in spec:
            if isinstance(item, int):
                out.add(item)
            else:
                sub = parse_bar_set(str(item))
                if sub:
                    out.update(sub)
        return out or None
    text = str(spec).strip().upper().replace("B", "").replace("～", "-").replace("~", "-")
    if not text:
        return None
    bars: Set[int] = set()
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a_s, b_s = p.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if b < a:
                a, b = b, a
            bars.update(range(a, b + 1))
        else:
            bars.add(int(p))
    return bars or None


def _parse_pc_set(pcs: Any) -> Optional[Set[int]]:
    if not pcs:
        return None
    out: Set[int] = set()
    for item in pcs:
        if isinstance(item, int):
            out.add(item % 12)
        else:
            key = str(item).strip().upper().replace("♯", "#").replace("♭", "B")
            if key in _PC_MAP:
                out.add(_PC_MAP[key])
            elif key.isdigit():
                out.add(int(key) % 12)
    return out or None


def _note_bar(note: CanonicalNote, grid: MasterTempoGrid) -> int:
    bar, _ = time_to_bar_beat(note.start, grid)
    return bar


def _resolve_single_track(tracks: Sequence[CanonicalTrack], selector: Any) -> int:
    if selector is None or str(selector).strip() == "":
        raise ValueError("缺少目标轨道参数 `track`。")
    hits = resolve_track_indices(tracks, str(selector))
    if not hits:
        names = [f"#{i}:{t.name}" for i, t in enumerate(tracks)]
        raise ValueError(f"找不到匹配轨道 `{selector}`，可用轨道：{', '.join(names[:12])}")
    if len(hits) != 1:
        raise ValueError(f"轨道 {selector} 匹配多轨，请使用索引 {hits}")
    return hits[0]


def _note_matches_filter(
    note: CanonicalNote,
    bar: int,
    *,
    bars: Optional[Set[int]] = None,
    pitches: Optional[Set[int]] = None,
    pitch_classes: Optional[Set[int]] = None,
    min_pitch: Optional[int] = None,
    max_pitch: Optional[int] = None,
    max_velocity: Optional[int] = None,
    min_velocity: Optional[int] = None,
    max_duration_sec: Optional[float] = None,
) -> bool:
    if bars is not None and bar not in bars:
        return False
    if pitches is not None and note.pitch not in pitches:
        return False
    if pitch_classes is not None and (note.pitch % 12) not in pitch_classes:
        return False
    if min_pitch is not None and note.pitch < min_pitch:
        return False
    if max_pitch is not None and note.pitch > max_pitch:
        return False
    if max_velocity is not None and note.velocity > max_velocity:
        return False
    if min_velocity is not None and note.velocity < min_velocity:
        return False
    if max_duration_sec is not None and (note.end - note.start) > max_duration_sec:
        return False
    return True


def _clone_tracks(tracks: Sequence[CanonicalTrack]) -> List[CanonicalTrack]:
    return [
        CanonicalTrack(
            name=tr.name,
            program=int(tr.program),
            is_drum=bool(tr.is_drum),
            notes=[CanonicalNote(n.pitch, float(n.start), float(n.end), int(n.velocity)) for n in tr.notes],
            pitch_bends=list(tr.pitch_bends),
            control_changes=copy.deepcopy(list(tr.control_changes)),
            has_native_velocity=bool(tr.has_native_velocity),
            source_engine=str(tr.source_engine),
            role=str(tr.role),
            default_muted=bool(tr.default_muted),
            aux_reason=str(tr.aux_reason),
        )
        for tr in tracks
    ]


def apply_score_patch(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    operations: Sequence[Dict[str, Any]],
    *, review=None, preserve_draft_notes=False, selection=None, note_id_map: Optional[Dict[Tuple[int, int], str]] = None,
) -> PatchApplyResult:
    """按顺序执行一组原子乐谱精修操作，返回新轨道列表与完整变更日志。"""
    working = _clone_tracks(tracks)
    review = copy.deepcopy(review)
    notes_before = sum(len(t.notes) for t in working)
    active_before = sum(1 for t in working if not t.default_muted)
    op_results: List[PatchOpResult] = []
    dirty_indices: Set[int] = set()
    delta = []
    moves = []
    lookup = {}
    if any(isinstance(o, dict) and str(o.get("op", "")).strip().lower() == "move_notes"
           and ("keys" in o or "view" in o) for o in operations):
        from core.m2i.views import track_index
        version, mapping = track_index(tracks, note_id_map or {})
        if not all(isinstance(o, dict) and o.get("op") == "move_notes" and o.get("view") == version
                   and set(o) == {"op", "from_track", "to_track", "keys", "view"} for o in operations):
            raise ValueError("编号换轨请使用同一最新 view、keys 与源轨和目标轨，单独提交。")
        rows = ((i, j, n) for i, tr in enumerate(working) for j, n in enumerate(tr.notes))
        lookup = dict(zip(mapping, rows))

    originals = [list(tr.notes) for tr in working]
    ids = note_id_map or {}
    if any(isinstance(o, dict) and o.get("append_only") for o in operations):
        if not all(isinstance(o, dict) and o.get("op") == "add_notes"
                   and o.get("append_only") is True for o in operations):
            raise ValueError("保护原谱的续写请单独提交，只能包含 append_only 的 add_notes")
    targets = {id(n) for i, tr in enumerate(working) for j, n in enumerate(tr.notes)
               if ids.get((i, j), f"t{i}_n{j}") in (selection or ())}
    for idx, raw_op in enumerate(operations):
        if not isinstance(raw_op, dict) or "op" not in raw_op:
            raise ValueError(f"第 {idx + 1} 条操作缺少 `op` 字段。")
        op = str(raw_op["op"]).strip().lower()

        raw_op = validate(dict(raw_op, op=op))
        if op in ("move_notes", "merge_tracks"):
            src_i = _resolve_single_track(working, raw_op["from_track"])
            dst_i = _resolve_single_track(working, raw_op["to_track"])
            if working[src_i].is_drum != working[dst_i].is_drum:
                raise ValueError("鼓组和旋律轨不能互相移动或合并")
        if "track" in raw_op:
            ti = _resolve_single_track(working, raw_op["track"])
            raw_op["track"] = str(ti)
            if "drum" in raw_op and not working[ti].is_drum:
                raise ValueError("drum 只能筛选鼓轨")
        if raw_op.get("selection") and not targets:
            raise ValueError("没有选中的音符")
        if "bars" in raw_op and not parse_bar_set(raw_op["bars"]):
            raise ValueError("小节范围为空")
        if "pitch_classes" in raw_op and any(not _parse_pc_set([pc]) for pc in raw_op["pitch_classes"]):
            raise ValueError("无法识别音级")

        layer_ids = None
        if "chord_part" in raw_op or op == "strum":
            if working[ti].is_drum:
                raise ValueError("和弦分层和扫弦不适用于鼓组")
            groups = list(chord_groups(working[ti].notes, raw_op.get("chord_ms", 35)))
            if "chord_part" in raw_op:
                layer_ids = {id(n) for group in groups for n in layer(group, raw_op["chord_part"])}

        def eligible(n):
            if layer_ids is not None and id(n) not in layer_ids:
                return False
            if raw_op.get("selection") and id(n) not in targets:
                return False
            if "beats" in raw_op and not any(abs(time_to_bar_beat(n.start,grid)[1]-b)<0.035 for b in raw_op["beats"]):
                return False
            return (raw_op.get("min_pitch",0) <= n.pitch <= raw_op.get("max_pitch",127)
                    and raw_op.get("min_velocity",1) <= n.velocity <= raw_op.get("max_velocity",127)
                    and ("pitches" not in raw_op or n.pitch in raw_op["pitches"]))

        if op == "align_grid":
            grid = anchor_grid(grid, raw_op.get("anchors"), raw_op.get("tail_bpm"))
            op_results.append(PatchOpResult(idx, op, "按小节锚点重建速度图，保留音符秒数",
                                            metrics={"tempo_changes": grid.tempo_changes}))

        elif op == "shift_score":
            count = shift_score(working, grid, raw_op)
            if review:
                from core.m2i.timing import make_shift
                shift = make_shift(grid, raw_op)
                for key in ("held", "changes", "notes"):
                    for row in review.get(key, []):
                        row["start"], row["end"] = shift(row["start"]), shift(row["end"])
            op_results.append(PatchOpResult(idx, op, "全谱音符、控制器和弯音同步平移", count,
                                            [tr.name for tr in working]))

        elif op in ("shift_notes", "quantize_notes", "split_track"):
            track = working[ti]
            bars = parse_bar_set(raw_op.get("bars"))
            notes = [n for n in track.notes if eligible(n) and (not bars or _note_bar(n, grid) in bars)]
            if not notes:
                raise ValueError("筛选范围内没有音符")
            if op == "split_track":
                name = raw_op.get("name")
                if not isinstance(name, str) or not name.strip() or len(notes) == len(track.notes):
                    raise ValueError("拆轨需要新轨名和部分音符，请限定音区、小节或选区")
                ids_to_move = {id(n) for n in notes}
                track.notes = [n for n in track.notes if id(n) not in ids_to_move]
                new_track = copy.copy(track)
                new_track.name, new_track.notes = name.strip(), notes
                new_track.control_changes = copy.deepcopy(track.control_changes)
                new_track.pitch_bends = list(track.pitch_bends)
                working.append(new_track)
                op_results.append(PatchOpResult(idx, op, f"拆出 {len(notes)} 音到轨 {len(working)-1}，复制控制曲线",
                                                len(notes), [track.name, new_track.name]))
            else:
                count = retime_notes(track, notes, raw_op, grid)
                op_results.append(PatchOpResult(idx, op, f"调整 {track.name} 的 {count} 个音符，控制曲线不动",
                                                count, [track.name]))

        elif op == "edit_notes":
            if len(operations) != 1:
                raise ValueError("逐音修改须独立预演和执行，请将多处修改合并进 edits。")
            delta = edit_notes(working, raw_op.get("edits"), note_id_map or {})
            names = sorted({d["name"] for d in delta})
            op_results.append(PatchOpResult(idx, op, f"逐音修改 {len(delta)} 处", len(delta), names))

        elif op == "mute_track":
            t_idxs = resolve_track_indices(working, str(raw_op.get("track", "")))
            if not t_idxs:
                raise ValueError(f"第 {idx + 1} 条 `mute_track` 未匹配到轨道：{raw_op.get('track')}")
            reason = str(raw_op.get("reason") or "AI 乐理精修判定为串音/冗余轨（默认静音，点 M 可开启）")
            names = []
            for ti in t_idxs:
                working[ti].default_muted = True
                working[ti].aux_reason = reason
                names.append(working[ti].name)
            op_results.append(PatchOpResult(idx, op, f"静音轨道 {', '.join(names)}（{reason}）", 0, names))

        elif op == "unmute_track":
            t_idxs = resolve_track_indices(working, str(raw_op.get("track", "")))
            if not t_idxs:
                raise ValueError(f"第 {idx + 1} 条 `unmute_track` 未匹配到轨道：{raw_op.get('track')}")
            names = []
            for ti in t_idxs:
                working[ti].default_muted = False
                working[ti].aux_reason = ""
                names.append(working[ti].name)
            op_results.append(PatchOpResult(idx, op, f"取消静音轨道 {', '.join(names)}", 0, names))

        elif op == "set_program":
            ti = _resolve_single_track(working, raw_op.get("track"))
            old_p = working[ti].program
            new_p = raw_op.get("program")
            if working[ti].is_drum:
                raise ValueError("鼓轨使用打击乐映射，不能用 set_program 切换旋律乐器")
            if type(new_p) is not int or not 0 <= new_p <= 127:
                raise ValueError("set_program 的 program 必须为 0–127 的整数")
            working[ti].program = new_p
            if raw_op.get("name"):
                working[ti].name = str(raw_op["name"]).strip()
            op_results.append(
                PatchOpResult(idx, op, f"切换 {working[ti].name} GM 音色 {old_p} -> {new_p}", 0, [working[ti].name])
            )

        elif op in ("glide", "cc_curve"):
            curve(working[ti], raw_op)
            op_results.append(PatchOpResult(idx, op, "写入局部演奏曲线", 0, [working[ti].name]))

        elif op == "strum":
            from .chord_layers import spread_chords
            tr = working[ti]
            bars = parse_bar_set(raw_op.get("bars"))
            allowed = {id(n) for n in tr.notes if eligible(n) and (not bars or _note_bar(n, grid) in bars)}
            count, stats = spread_chords(tr, groups, allowed, raw_op["spread_ms"], raw_op.get("strength", 1))
            summary = (f"{tr.name} 调整 {stats['changed_groups']}/{stats['groups']} 组和弦，"
                       f"跳过局部选中 {stats['partial']} 组、时值或间距冲突 {stats['unsafe']} 组")
            op_results.append(PatchOpResult(idx, op, summary, count, [tr.name], stats))

        elif op == "match_groove":
            ri = _resolve_single_track(working, raw_op["reference_track"])
            target, guide = working[ti], working[ri]
            drum = raw_op.get("reference_drum")
            if drum and not guide.is_drum:
                raise ValueError("reference_drum 只能用于鼓组参考轨")
            if ti == ri and not drum:
                raise ValueError("同轨跟随请指定不同的目标和参考鼓件")
            ref = [n for n in guide.notes if not drum or n.pitch in DRUMS[drum]]
            bars = parse_bar_set(raw_op.get("bars"))
            chosen = [n for n in target.notes if eligible(n) and
                      (not bars or _note_bar(n, grid) in bars)]
            if ti == ri and any(n.pitch in DRUMS[drum] for n in chosen):
                raise ValueError("目标包含参考鼓件，请缩小目标范围")
            if not ref or not chosen:
                raise ValueError("找不到参考或目标音符，请核对轨号、鼓件与选区")
            count, report = match_groove(
                target, chosen, ref, strength=raw_op.get("strength", 0.6),
                velocity_strength=raw_op.get("velocity_strength", 0),
                window_ms=raw_op.get("window_ms", 65),
            )
            summary = (f"{target.name} 跟随 {guide.name}，匹配 {report['matched']}/{report['groups']} 组起音，"
                       f"调整 {count} 音，保护间距 {report['limited']} 组")
            if report["matched"]:
                summary += (f"，起音偏差绝对值中位数 {report['median_abs_before_ms']} → "
                            f"{report['median_abs_after_ms']} 毫秒")
            op_results.append(PatchOpResult(idx, op, summary, count, [target.name], report))

        elif op in ("scale_velocity", "repair_velocity", "velocity_ramp", "match_velocity", "copy_phrase"):
            bars = parse_bar_set(raw_op.get("bars"))
            tr = working[ti]
            rows = [(n, *time_to_bar_beat(n.start, grid)) for n in tr.notes]
            chosen = [(n,b,t) for n,b,t in rows if (bars is None or b in bars) and eligible(n)]
            fixes = reference_levels(rows, drums=tr.is_drum) if op == "repair_velocity" else {}
            levels = {(b, t, n.pitch): n.velocity for n, b, t in rows}
            start = min((n.start for n,_,_ in chosen), default=0)
            stop = max((n.start for n,_,_ in chosen), default=0)
            base = min(bars) if bars else min((b for _,b,_ in chosen), default=1)
            if op == "copy_phrase":
                dst = _resolve_single_track(working, raw_op["to_track"])
                if working[dst].is_drum != tr.is_drum or int(raw_op["destination"]) < 1:
                    raise ValueError("目标轨类型或目标小节不匹配")
            count = 0
            for n, bar, beat in chosen:
                if op == "copy_phrase":
                    shift = time_to_beats(bar_beat_to_time(raw_op["destination"],1,grid),grid) - time_to_beats(bar_beat_to_time(base,1,grid),grid)
                    times = [beats_to_time(time_to_beats(x,grid)+shift,grid) for x in (n.start,n.end)]
                    working[dst].notes.append(CanonicalNote(pitch_number(n.pitch + raw_op.get("semitones",0)), *times, n.velocity))
                    dirty_indices.add(dst)
                    count += 1
                    continue
                if op == "velocity_ramp":
                    x = (n.start-start)/max(1e-9,stop-start)
                    value = raw_op["first"]*(1-x)+raw_op["last"]*x
                elif op == "scale_velocity":
                    value = round(n.velocity*raw_op.get("factor",1))+raw_op.get("offset",0)
                else:
                    target = (fixes.get(id(n), (None,))[0] if op == "repair_velocity" else
                              levels.get((raw_op["reference_bar"]+bar-base, beat, n.pitch)))
                    if target is None:
                        continue
                    value = n.velocity + (target-n.velocity)*raw_op.get("strength",1)
                new = max(raw_op.get("min_vel",1),min(raw_op.get("max_vel",127),round(value)))
                count += int(n.velocity != new)
                n.velocity = new
            op_results.append(PatchOpResult(idx, op, f"{tr.name} 匹配 {len(chosen)} 音，修改 {count} 音", count, [tr.name]))

        elif op == "prune_notes":
            t_idxs = resolve_track_indices(working, str(raw_op.get("track", "")))
            if not t_idxs:
                raise ValueError(f"第 {idx + 1} 条 `prune_notes` 未匹配到轨道：{raw_op.get('track')}")
            bars = parse_bar_set(raw_op.get("bars"))
            pitches = {int(p) for p in raw_op["pitches"]} if raw_op.get("pitches") else None
            pcs = _parse_pc_set(raw_op.get("pitch_classes"))
            min_p = int(raw_op["min_pitch"]) if raw_op.get("min_pitch") is not None else None
            max_p = int(raw_op["max_pitch"]) if raw_op.get("max_pitch") is not None else None
            max_v = int(raw_op["max_velocity"]) if raw_op.get("max_velocity") is not None else None
            min_v = int(raw_op["min_velocity"]) if raw_op.get("min_velocity") is not None else None
            max_dur = float(raw_op["max_duration_sec"]) if raw_op.get("max_duration_sec") is not None else None
            only_artifacts = bool(raw_op.get("only_artifacts", False))

            artifact_keys: Optional[Set[Tuple[int, int, int]]] = None
            if only_artifacts:
                key = estimate_key(working)
                sem = compile_semantic_notes(working, grid, key)
                artifact_keys = {
                    (sn.track_index, sn.pitch, int(round(sn.start_sec * 1000)))
                    for sn in sem
                    if sn.artifact_flags
                }

            removed = 0
            names = []
            for ti in t_idxs:
                tr = working[ti]
                kept: List[CanonicalNote] = []
                for n in tr.notes:
                    b = _note_bar(n, grid)
                    hit = _note_matches_filter(
                        n,
                        b,
                        bars=bars,
                        pitches=pitches,
                        pitch_classes=pcs,
                        min_pitch=min_p,
                        max_pitch=max_p,
                        max_velocity=max_v,
                        min_velocity=min_v,
                        max_duration_sec=max_dur,
                    )
                    hit = hit and eligible(n)
                    if hit and artifact_keys is not None:
                        hit = (ti, n.pitch, int(round(n.start * 1000))) in artifact_keys
                    if hit:
                        removed += 1
                    else:
                        kept.append(n)
                tr.notes = kept
                dirty_indices.add(ti)
                names.append(tr.name)
            op_results.append(
                PatchOpResult(idx, op, f"精准剔除 {', '.join(names)} 中 {removed} 个匹配音符", removed, names)
            )

        elif op in ("delete_bars", "keep_bars"):
            t_idxs = resolve_track_indices(working, str(raw_op.get("track", "")))
            if not t_idxs:
                raise ValueError(f"第 {idx + 1} 条 `{op}` 未匹配到轨道：{raw_op.get('track')}")
            bars = parse_bar_set(raw_op.get("bars"))
            if not bars:
                raise ValueError(f"第 {idx + 1} 条 `{op}` 必须指定非空 `bars`。")
            removed = 0
            names = []
            for ti in t_idxs:
                tr = working[ti]
                kept = []
                for n in tr.notes:
                    in_set = _note_bar(n, grid) in bars
                    drop = in_set if op == "delete_bars" else (not in_set)
                    if drop:
                        removed += 1
                    else:
                        kept.append(n)
                tr.notes = kept
                dirty_indices.add(ti)
                names.append(tr.name)
            verb = "清空指定小节" if op == "delete_bars" else "仅保留指定小节并清除其余串音"
            op_results.append(
                PatchOpResult(idx, op, f"{verb}（{raw_op.get('bars')}）：{', '.join(names)} 共移除 {removed} 音", removed, names)
            )

        elif op == "transpose_notes":
            ti = _resolve_single_track(working, raw_op.get("track"))
            semitones = int(raw_op["semitones"])
            bars = parse_bar_set(raw_op.get("bars"))
            pitches = {int(p) for p in raw_op["pitches"]} if raw_op.get("pitches") else None
            pcs = _parse_pc_set(raw_op.get("pitch_classes"))
            min_p = int(raw_op["min_pitch"]) if raw_op.get("min_pitch") is not None else None
            max_p = int(raw_op["max_pitch"]) if raw_op.get("max_pitch") is not None else None
            moved = 0
            for n in working[ti].notes:
                if eligible(n) and _note_matches_filter(
                    n,
                    _note_bar(n, grid),
                    bars=bars,
                    pitches=pitches,
                    pitch_classes=pcs,
                    min_pitch=min_p,
                    max_pitch=max_p,
                ):
                    n.pitch = pitch_number(n.pitch + semitones)
                    moved += 1
            dirty_indices.add(ti)
            op_results.append(
                PatchOpResult(
                    idx,
                    op,
                    f"修正 {working[ti].name} 中 {moved} 个音符移调 {semitones:+d} 半音（范围 {raw_op.get('bars') or '全曲'}）",
                    moved,
                    [working[ti].name],
                )
            )

        elif op == "move_notes":
            if "keys" in raw_op:
                keys = raw_op["keys"]
                if not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys):
                    raise ValueError("keys 须为非空短编号数组")
                src, dst = working[src_i], working[dst_i]
                if src_i == dst_i or src.is_drum != dst.is_drum:
                    raise ValueError("换轨需要两个不同的同类音轨，不能跨鼓组与旋律轨")
                moved = set()
                for key in keys:
                    if key not in lookup or lookup[key][0] != src_i:
                        raise ValueError(f"{key} 无效、重复或不在指定源轨")
                    _, j, n = lookup.pop(key)
                    if any(m.pitch == n.pitch and m.start < n.end and m.end > n.start for m in dst.notes):
                        raise ValueError(f"{key} 与目标轨同音重叠，请先核对齐奏")
                    dst.notes.append(n)
                    moved.add(id(n))
                    moves.append(dict(source=src_i, target=dst_i, id=str(ids.get((src_i,j), f"t{src_i}_n{j}"))))
                src.notes = [n for n in src.notes if id(n) not in moved]
                dst.notes.sort(key=lambda n: (n.start, n.pitch))
                op_results.append(PatchOpResult(idx, op, f"从 {src.name} 移至 {dst.name} 共 {len(keys)} 音",
                                                len(keys), [src.name, dst.name]))
                continue
            if src_i == dst_i:
                op_results.append(PatchOpResult(idx, op, "源轨与目标轨相同，跳过", 0, [working[src_i].name]))
                continue
            bars = parse_bar_set(raw_op.get("bars"))
            pitches = {int(p) for p in raw_op["pitches"]} if raw_op.get("pitches") else None
            min_p = int(raw_op["min_pitch"]) if raw_op.get("min_pitch") is not None else None
            max_p = int(raw_op["max_pitch"]) if raw_op.get("max_pitch") is not None else None
            avoid_overlap = bool(raw_op.get("avoid_overlap", True))
            dedup_tol = float(raw_op.get("dedup_tol_sec", 0.06))

            src_tr, dst_tr = working[src_i], working[dst_i]
            remain: List[CanonicalNote] = []
            transferred = 0
            for n in src_tr.notes:
                if _note_matches_filter(n, _note_bar(n, grid), bars=bars, pitches=pitches, min_pitch=min_p, max_pitch=max_p):
                    if avoid_overlap and any(
                        dn.pitch == n.pitch and abs(dn.start - n.start) <= dedup_tol
                        for dn in dst_tr.notes
                    ):
                        # 目标轨已有同音符，直接去重不再叠影
                        transferred += 1
                    else:
                        dst_tr.notes.append(n)
                        transferred += 1
                else:
                    remain.append(n)
            src_tr.notes = remain
            dst_tr.notes.sort(key=lambda x: (x.start, x.pitch))
            dirty_indices.update({src_i, dst_i})
            op_results.append(
                PatchOpResult(
                    idx,
                    op,
                    f"将 {transferred} 个音符从 {src_tr.name} 归并至 {dst_tr.name}（范围 {raw_op.get('bars') or '全曲'}）",
                    transferred,
                    [src_tr.name, dst_tr.name],
                )
            )

        elif op == "merge_tracks":
            if src_i == dst_i:
                op_results.append(PatchOpResult(idx, op, "源轨与目标轨相同，跳过", 0, [working[src_i].name]))
                continue
            dedup_tol = float(raw_op.get("dedup_tol_sec", 0.06))
            remove_src = bool(raw_op.get("remove_source", True))
            src_tr, dst_tr = working[src_i], working[dst_i]
            added = 0
            deduped = 0
            for n in src_tr.notes:
                if any(dn.pitch == n.pitch and abs(dn.start - n.start) <= dedup_tol for dn in dst_tr.notes):
                    deduped += 1
                else:
                    dst_tr.notes.append(n if remove_src else copy.copy(n))
                    added += 1
            dst_tr.notes.sort(key=lambda x: (x.start, x.pitch))
            src_name = src_tr.name
            if remove_src:
                src_tr.notes = []
                src_tr.default_muted = True
                src_tr.aux_reason = f"已归并至 {dst_tr.name}"
            dirty_indices.add(dst_i)
            op_results.append(
                PatchOpResult(
                    idx,
                    op,
                    f"合并轨道 {src_name} -> {dst_tr.name}（迁入 {added} 音，去重 {deduped} 叠影）",
                    added + deduped,
                    [src_name, dst_tr.name],
                )
            )

        elif op == "legato_stitch":
            ti = _resolve_single_track(working, raw_op.get("track"))
            bars = parse_bar_set(raw_op.get("bars"))
            max_gap = float(raw_op.get("max_gap_sec", 0.14))
            tr = working[ti]
            tr.notes.sort(key=lambda x: (x.pitch, x.start))
            stitched = 0
            merged_notes: List[CanonicalNote] = []
            for n in tr.notes:
                if (
                    merged_notes
                    and merged_notes[-1].pitch == n.pitch
                    and (bars is None or _note_bar(n, grid) in bars)
                    and -0.04 <= (n.start - merged_notes[-1].end) <= max_gap
                ):
                    merged_notes[-1].end = max(merged_notes[-1].end, n.end)
                    merged_notes[-1].velocity = max(merged_notes[-1].velocity, n.velocity)
                    stitched += 1
                else:
                    merged_notes.append(n)
            merged_notes.sort(key=lambda x: (x.start, x.pitch))
            tr.notes = merged_notes
            dirty_indices.add(ti)
            op_results.append(
                PatchOpResult(idx, op, f"缝合 {tr.name} 中 {stitched} 处断裂长音（容差 {int(max_gap*1000)}ms）", stitched, [tr.name])
            )

        elif op == "add_notes":
            ti = _resolve_single_track(working, raw_op.get("track"))
            raw_notes = raw_op.get("notes") or []
            if not isinstance(raw_notes, list) or not raw_notes:
                raise ValueError(f"第 {idx + 1} 条 `add_notes` 缺少非空 `notes` 数组。")
            tr = working[ti]
            additions = sorted((parse_note(item, grid) for item in raw_notes), key=lambda n: n.start)
            append = raw_op.get("append_only", False)
            if append:
                last = max((n.end for n in tr.notes), default=0)
                if additions[0].start < last-1e-7:
                    raise ValueError(f"{tr.name} 的续写起点早于原轨末音结束 {last:.4f} 秒")
                ends = {}
                for note in additions:
                    if note.start < ends.get(note.pitch, 0)-1e-7:
                        raise ValueError(f"{tr.name} 续写同键重叠：{note.pitch}")
                    ends[note.pitch] = note.end
            tr.notes.extend(additions)
            added = len(raw_notes)
            tr.notes.sort(key=lambda x: (x.start, x.pitch))
            # 已经手工编辑的预览乐句必须保留原有碎音与重叠，只增加明确请求的音。
            if not append and not preserve_draft_notes:
                dirty_indices.add(ti)
            label = "续写" if append else "加入"
            op_results.append(PatchOpResult(idx, op, f"向 {tr.name} {label} {added} 个音符", added, [tr.name]))

        elif op == "dedup_against_tracks":
            ti = _resolve_single_track(working, raw_op.get("track"))
            ref_selectors = raw_op.get("reference_tracks") or []
            if isinstance(ref_selectors, str):
                ref_selectors = [ref_selectors]
            ref_indices: Set[int] = set()
            if ref_selectors:
                for sel in ref_selectors:
                    ref_indices.update(resolve_track_indices(working, str(sel)))
            else:
                # 缺省对照所有其他开启发声的非鼓轨
                ref_indices = {
                    ri for ri, rtr in enumerate(working)
                    if ri != ti and not rtr.is_drum and not rtr.default_muted
                }
            ref_indices.discard(ti)
            bars = parse_bar_set(raw_op.get("bars"))
            tol = float(raw_op.get("onset_tol_sec", 0.12))
            inside_sustain = bool(raw_op.get("inside_sustain", False))
            max_vel = int(raw_op["max_velocity"]) if raw_op.get("max_velocity") is not None else None

            ref_by_pitch: Dict[int, List[Tuple[float, float]]] = {}
            for ri in ref_indices:
                for rn in working[ri].notes:
                    ref_by_pitch.setdefault(rn.pitch, []).append((rn.start, rn.end))
            for ivs in ref_by_pitch.values():
                ivs.sort()

            tr = working[ti]
            kept: List[CanonicalNote] = []
            removed = 0
            for n in tr.notes:
                in_scope = (bars is None or _note_bar(n, grid) in bars) and (max_vel is None or n.velocity <= max_vel)
                is_dup = False
                if in_scope:
                    for cs, ce in ref_by_pitch.get(n.pitch, ()):
                        if cs > n.start + tol:
                            break
                        if abs(cs - n.start) <= tol or (inside_sustain and cs - 0.06 <= n.start <= ce + 0.06):
                            is_dup = True
                            break
                if is_dup:
                    removed += 1
                else:
                    kept.append(n)
            tr.notes = kept
            dirty_indices.add(ti)
            op_results.append(
                PatchOpResult(
                    idx,
                    op,
                    f"对照参考轨清除 {tr.name} 中 {removed} 个跨轨残余重复音（范围 {raw_op.get('bars') or '全曲'}）",
                    removed,
                    [tr.name],
                )
            )

        elif op == "adjust_durations":
            ti = _resolve_single_track(working, raw_op.get("track"))
            bars = parse_bar_set(raw_op.get("bars"))
            scale = float(raw_op.get("scale", 1.0))
            min_dur = float(raw_op["min_duration_sec"]) if raw_op.get("min_duration_sec") is not None else None
            max_dur = float(raw_op["max_duration_sec"]) if raw_op.get("max_duration_sec") is not None else None
            fill_gap = float(raw_op["legato_fill_gap_sec"]) if raw_op.get("legato_fill_gap_sec") is not None else None
            min_p = int(raw_op["min_pitch"]) if raw_op.get("min_pitch") is not None else None
            max_p = int(raw_op["max_pitch"]) if raw_op.get("max_pitch") is not None else None

            tr = working[ti]
            tr.notes.sort(key=lambda x: (x.start, x.pitch))
            adjusted = 0
            # 为每个音高预计算下一个同音起始时刻，防止延长时值导致重叠碰撞
            next_same_start: Dict[int, float] = {}
            by_p_idx: Dict[int, List[int]] = {}
            for ni, n in enumerate(tr.notes):
                by_p_idx.setdefault(n.pitch, []).append(ni)
            for idxs in by_p_idx.values():
                for k in range(len(idxs) - 1):
                    next_same_start[idxs[k]] = tr.notes[idxs[k + 1]].start

            for ni, n in enumerate(tr.notes):
                if bars is not None and _note_bar(n, grid) not in bars:
                    continue
                if min_p is not None and n.pitch < min_p:
                    continue
                if max_p is not None and n.pitch > max_p:
                    continue
                if not eligible(n):
                    continue
                old_end = n.end
                dur = max(0.025, (n.end - n.start) * scale)
                if min_dur is not None:
                    dur = max(dur, min_dur)
                if max_dur is not None:
                    dur = min(dur, max_dur)
                new_end = n.start + dur
                if fill_gap is not None and ni + 1 < len(tr.notes):
                    nxt_any = tr.notes[ni + 1].start
                    if 0.0 < (nxt_any - new_end) <= fill_gap:
                        new_end = max(new_end, nxt_any - 0.01)
                if ni in next_same_start:
                    new_end = min(new_end, max(n.start + 0.025, next_same_start[ni] - 0.008))
                if abs(new_end - old_end) >= 0.005:
                    n.end = new_end
                    adjusted += 1
            dirty_indices.add(ti)
            op_results.append(
                PatchOpResult(
                    idx,
                    op,
                    f"精修 {tr.name} 中 {adjusted} 个音符时值（范围 {raw_op.get('bars') or '全曲'}）",
                    adjusted,
                    [tr.name],
                )
            )

        else:
            raise ValueError(f"未知的精修操作类型 `{op}`。")

    # 原位编辑按原始编号生成差量，保留未涉及的音符及其他 MIDI 事件。
    if all(item.op in DELTA_OPS or item.op in ("glide", "cc_curve") for item in op_results):
        dirty_indices.clear()
        from dataclasses import asdict
        for i, tr in enumerate(working):
            remaining = {id(n) for n in tr.notes}
            for j, n in enumerate(originals[i]):
                before = tracks[i].notes[j]
                deleted = id(n) not in remaining
                if deleted or n != before:
                    delta.append(dict(track=i, name=tr.name, id=str(ids.get((i,j),f"t{i}_n{j}")),
                                      before=asdict(before), after=None if deleted else asdict(n)))

    # 对改动过的轨道执行音符卫生清洗（保留 default_muted / aux_reason 元信息），移除已完全清空的合并源轨
    final_tracks: List[CanonicalTrack] = []
    sources = []
    for ti, tr in enumerate(working):
        if not tr.notes and tr.aux_reason.startswith("已归并至 "):
            continue
        sources.append(ti if ti < len(tracks) else None)
        if ti in dirty_indices:
            clean = sanitize_track_notes(tr)
            clean.pitch_bends = list(tr.pitch_bends)
            clean.default_muted = tr.default_muted
            clean.aux_reason = tr.aux_reason
            final_tracks.append(clean)
        else:
            final_tracks.append(tr)

    return PatchApplyResult(
        tracks=final_tracks,
        grid=grid,
        review=review,
        sources=sources,
        note_delta=delta,
        moves=moves,
        op_results=op_results,
        notes_before=notes_before,
        notes_after=sum(len(t.notes) for t in final_tracks),
        active_tracks_before=active_before,
        active_tracks_after=sum(1 for t in final_tracks if not t.default_muted),
    )
