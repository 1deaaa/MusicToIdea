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

from core.m2i.note_edits import edit_notes
from core.m2i.document import resolve_track_indices
from core.m2i.theory import (
    bar_beat_to_time,
    compile_semantic_notes,
    estimate_key,
    time_to_bar_beat,
)
from core.midi.postprocess import sanitize_track_notes
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid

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


@dataclass
class PatchApplyResult:
    """整套修谱补丁的执行结果。"""

    tracks: List[CanonicalTrack]
    op_results: List[PatchOpResult]
    notes_before: int
    notes_after: int
    active_tracks_before: int
    active_tracks_after: int
    note_delta: List[Dict[str, Any]] = field(default_factory=list)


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
    *, note_id_map: Optional[Dict[Tuple[int, int], str]] = None,
) -> PatchApplyResult:
    """按顺序执行一组原子乐谱精修操作，返回新轨道列表与完整变更日志。"""
    working = _clone_tracks(tracks)
    notes_before = sum(len(t.notes) for t in working)
    active_before = sum(1 for t in working if not t.default_muted)
    op_results: List[PatchOpResult] = []
    dirty_indices: Set[int] = set()
    delta = []

    for idx, raw_op in enumerate(operations):
        if not isinstance(raw_op, dict) or "op" not in raw_op:
            raise ValueError(f"第 {idx + 1} 条操作缺少 `op` 字段。")
        op = str(raw_op["op"]).strip().lower()

        if op == "edit_notes":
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
            new_p = max(0, min(127, int(raw_op["program"])))
            working[ti].program = new_p
            if raw_op.get("name"):
                working[ti].name = str(raw_op["name"]).strip()
            op_results.append(
                PatchOpResult(idx, op, f"切换 {working[ti].name} GM 音色 {old_p} -> {new_p}", 0, [working[ti].name])
            )

        elif op == "scale_velocity":
            t_idxs = resolve_track_indices(working, str(raw_op.get("track", "")))
            if not t_idxs:
                raise ValueError(f"第 {idx + 1} 条 `scale_velocity` 未匹配到轨道：{raw_op.get('track')}")
            bars = parse_bar_set(raw_op.get("bars"))
            factor = float(raw_op.get("factor", 1.0))
            offset = int(raw_op.get("offset", 0))
            min_v = max(1, int(raw_op.get("min_vel", 26)))
            max_v = min(127, int(raw_op.get("max_vel", 122)))
            cnt = 0
            names = []
            for ti in t_idxs:
                names.append(working[ti].name)
                for n in working[ti].notes:
                    if bars is not None and _note_bar(n, grid) not in bars:
                        continue
                    n.velocity = max(min_v, min(max_v, int(round(n.velocity * factor)) + offset))
                    cnt += 1
            op_results.append(
                PatchOpResult(
                    idx,
                    op,
                    f"调整 {', '.join(names)} 力度（×{factor:.2f}{offset:+d}，范围 {raw_op.get('bars') or '全曲'}），共 {cnt} 音",
                    cnt,
                    names,
                )
            )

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
                if _note_matches_filter(
                    n,
                    _note_bar(n, grid),
                    bars=bars,
                    pitches=pitches,
                    pitch_classes=pcs,
                    min_pitch=min_p,
                    max_pitch=max_p,
                ):
                    n.pitch = max(0, min(127, n.pitch + semitones))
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
            src_i = _resolve_single_track(working, raw_op.get("from_track"))
            dst_i = _resolve_single_track(working, raw_op.get("to_track"))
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
            src_i = _resolve_single_track(working, raw_op.get("from_track"))
            dst_i = _resolve_single_track(working, raw_op.get("to_track"))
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
                    dst_tr.notes.append(n)
                    added += 1
            dst_tr.notes.sort(key=lambda x: (x.start, x.pitch))
            src_name = src_tr.name
            if remove_src:
                src_tr.notes = []
                src_tr.default_muted = True
                src_tr.aux_reason = f"已归并至 {dst_tr.name}"
            dirty_indices.update({src_i, dst_i})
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
            added = 0
            for item in raw_notes:
                pitch = max(0, min(127, int(item["pitch"])))
                vel = max(1, min(127, int(item.get("velocity", 80))))
                if "start" in item and "end" in item:
                    s_sec = max(0.0, float(item["start"]))
                    e_sec = max(s_sec + 0.03, float(item["end"]))
                else:
                    bar = max(1, int(item.get("bar", 1)))
                    beat = max(1.0, float(item.get("beat", 1.0)))
                    dur_b = max(0.0625, float(item.get("duration_beats", 1.0)))
                    s_sec = bar_beat_to_time(bar, beat, grid)
                    e_sec = bar_beat_to_time(bar, beat + dur_b, grid)
                tr.notes.append(CanonicalNote(pitch=pitch, start=s_sec, end=e_sec, velocity=vel))
                added += 1
            tr.notes.sort(key=lambda x: (x.start, x.pitch))
            dirty_indices.add(ti)
            op_results.append(PatchOpResult(idx, op, f"向 {tr.name} 补全 {added} 个漏检音符", added, [tr.name]))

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

    # 对改动过的轨道执行音符卫生清洗（保留 default_muted / aux_reason 元信息），移除已完全清空的合并源轨
    final_tracks: List[CanonicalTrack] = []
    for ti, tr in enumerate(working):
        if not tr.notes and tr.aux_reason.startswith("已归并至 "):
            continue
        if ti in dirty_indices:
            clean = sanitize_track_notes(tr)
            clean.default_muted = tr.default_muted
            clean.aux_reason = tr.aux_reason
            final_tracks.append(clean)
        else:
            final_tracks.append(tr)

    return PatchApplyResult(
        tracks=final_tracks,
        note_delta=delta,
        op_results=op_results,
        notes_before=notes_before,
        notes_after=sum(len(t.notes) for t in final_tracks),
        active_tracks_before=active_before,
        active_tracks_after=sum(1 for t in final_tracks if not t.default_muted),
    )
