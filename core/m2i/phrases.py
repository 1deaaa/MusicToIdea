"""乐句预览与主谱差量之间的转换，仅在主动采纳时修改主谱。"""

import secrets
from dataclasses import asdict, replace

from core.midi.automation import wire_automation
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


def wire_phrase(draft):
    return {
        **wire_automation(draft),
        "name": draft.name,
        "program": draft.program,
        "is_drum": draft.is_drum,
        "notes": [
            {
                "pitch": n.pitch,
                "start": n.start,
                "end": n.end,
                "velocity": n.velocity,
            }
            for n in draft.notes
        ],
    }


def deliver_arrangement(score, parts, name, out, preview):
    """改编拥有独立声部，不继承原轨的混音、独奏和复核标记。"""
    from .document import save_new_midi

    if preview:
        if not score.live_client or out:
            raise ValueError("整谱试听需要钢琴窗。离线请单独使用 --out")
        preview_id = secrets.token_hex(6)
        score.live_client.send_ui_command("preview_score", dict(
            preview_id=preview_id, document_version=score.document_version,
            score_id=score.score_id, name=f"{name} · 采纳将替换整谱", review={},
            tracks=[dict(wire_phrase(p), source_index=None) for p in parts],
            summary=f"已采纳{name}，可用 Ctrl+Z 撤销"))
        return dict(preview_id=preview_id)
    if out:
        return dict(saved_path=str(save_new_midi(parts, out, score.tempo_grid)))
    return {}


def validate_preview_selection(score):
    """独立于可选的音乐分析，确保预览绑定的选区仍属于当前轨。"""
    ui = score.ui_context
    selected = set(map(str, ui.get("selected_note_ids", [])))
    if not selected:
        return
    ti = ui.get("active_track_index")
    if type(ti) is not int or not 0 <= ti < len(score.tracks):
        raise ValueError("选区轨道已变化，请重新读取 context")
    if not selected.issubset(score.note_id_map.get((ti, j)) for j in range(len(score.tracks[ti].notes))):
        raise ValueError("选区已变化，请重新读取 context")


def proposal_lint_target(score, draft, preview):
    """普通选区按 phrase_state.js 的首音锚点模拟替换。未能模拟时明确限定为单轨。"""
    if not score.live_client:
        return "standalone", [draft]
    base = [t for t in score.tracks if not t.default_muted]
    ui = score.ui_context
    selected = set(map(str, ui.get("selected_note_ids", [])))
    if not preview or not selected:
        return "overlay", [*base, draft]
    ti = ui["active_track_index"]
    source = score.tracks[ti]
    if source.is_drum != draft.is_drum:
        return "overlay", [*base, draft]
    if source.default_muted or draft.control_changes or draft.pitch_bends:
        return "standalone", [draft]
    kept, picked = [], []
    for j, n in enumerate(source.notes):
        (picked if score.note_id_map.get((ti, j)) in selected else kept).append(n)
    shift = min(n.start for n in picked) - min(n.start for n in draft.notes)
    kept.extend(replace(n, start=n.start+shift, end=n.end+shift) for n in draft.notes)
    updated = replace(source, notes=sorted(kept, key=lambda n: (n.start, n.pitch)))
    return "replace_selection", [updated if t is source else t for t in base]


def send_variants(score, tracks, **options):
    """多份候选共用一次预览事件与工程版本。"""
    variants = [dict(wire_phrase(t), preview_id=secrets.token_hex(6)) for t in tracks]
    score.live_client.send_ui_command(
        "add_draft_track",
        dict(document_version=score.document_version, preview=True, variants=variants, **options),
    )
    return [v["preview_id"] for v in variants]


def send_phrase(score, track, **options):
    preview_id = secrets.token_hex(6)
    score.live_client.send_ui_command(
        "add_draft_track",
        dict(wire_phrase(track), document_version=score.document_version,
             preview=True, preview_id=preview_id, **options),
    )
    return preview_id


def _window(points, start, end):
    """截取一个控制器，带上左边界最近的状态，不让跳播丢掉持续的弯音。"""
    previous = [v for t, v in points if t < start]
    rows = [(t, v) for t, v in points if start <= t <= end]
    if previous and (not rows or rows[0][0] != start):
        rows.insert(0, (start, previous[-1]))
    return rows


def _controls(track, number):
    return [(c.time, c.value) for c in track.control_changes if c.number == number]


def preview_selection(score, result, name, operations):
    """只允许完整落在选区内的逐音变化，保留没有改动的和弦声部和绝对拍位。"""
    ui = score.ui_context
    ti = ui.get("active_track_index")
    selected = set(map(str, ui.get("selected_note_ids", [])))
    if not selected or type(ti) is not int or not 0 <= ti < len(score.tracks):
        raise ValueError("先在钢琴窗圈选一个声部，再试听补丁")
    from .document import resolve_track_indices

    from .patcher import DELTA_OPS
    if any(r.op not in DELTA_OPS | {"edit_notes", "glide", "cc_curve"} for r in result.op_results):
        raise ValueError("选区试听支持逐音、力度、时值和表情，新增乐句用 propose-track --preview")
    curves = [op for op in operations if op["op"].strip().lower() in ("glide", "cc_curve")]
    if not result.note_delta and not curves:
        raise ValueError("没有可预览的音符或曲线变化")
    if any(resolve_track_indices(score.tracks, str(op["track"])) != [ti] for op in curves):
        raise ValueError("表情曲线必须位于当前选区所在轨道")
    changes = {}
    for d in result.note_delta:
        if d["track"] != ti or d["id"] not in selected:
            raise ValueError("补丁超出当前选区，请限定轨号和 selection")
        changes[d["id"]] = d["after"]
    source = score.tracks[ti]
    notes = []
    seen = set()
    first, last = float("inf"), 0
    for j, n in enumerate(source.notes):
        nid = str(score.note_id_map.get((ti, j)))
        if nid not in selected:
            continue
        seen.add(nid)
        first, last = min(first, n.start), max(last, n.end)
        row = changes.get(nid, asdict(n))
        if row:
            notes.append(CanonicalNote(**row))
    if seen != selected or not notes:
        raise ValueError("选区已过期或补丁将删除整个选区")
    draft = CanonicalTrack(name or source.name + " · 修订", source.program,
                           is_drum=source.is_drum, notes=notes)
    if any(op["start"] < first or op["end"] > last for op in curves):
        raise ValueError("请圈选覆盖完整表情曲线的音符")
    if curves and any(str(score.note_id_map.get((ti, j))) not in selected and n.start < last and n.end > first
                      for j, n in enumerate(source.notes)):
        raise ValueError("同通道还有未选音符会受曲线影响，请单独预览独奏声部")
    tr = result.tracks[ti]
    draft.pitch_bends = _window(tr.pitch_bends, first, last)
    for number in sorted({c.number for c in tr.control_changes}):
        draft.control_changes.extend(CanonicalCC(number, value, t)
                                     for t, value in _window(_controls(tr, number), first, last))
    draft.control_changes.sort(key=lambda c: c.time)
    return send_phrase(score, draft, absolute=True, origin=max(0, first - 0.25), source_track=ti, source_ids=sorted(selected))


def take_bars(track, donor, spec, grid):
    """按实际拍号与速度图拼接同时间轴候选，跨接缝长音交给编曲者决定。"""
    from dataclasses import replace
    from .document import parse_bar_range
    from .theory import bar_beat_to_time

    first, last = parse_bar_range(spec)
    if not first or not last or first < 1:
        raise ValueError("请指定连续小节，如 --bars 3-4")
    if track.is_drum != donor.is_drum or track.program != donor.program:
        raise ValueError("拼接需使用相同乐器的候选")
    start = bar_beat_to_time(first, 1, grid)
    end = bar_beat_to_time(last + 1, 1, grid)

    def inside(n):
        return start <= n.start < end

    for t in (track, donor):
        for bar, boundary in [(first, start), (last + 1, end)]:
            for n in t.notes:
                if n.start < boundary < n.end:
                    raise ValueError(f"{t.name} 音高 {n.pitch} 跨过第 {bar} 小节起点，请先处理长音或调整范围")
    copied = [n for n in donor.notes if inside(n)]
    if not copied:
        raise ValueError("参考候选在指定小节内没有音符，请按 draft 的实际小节号拼接")
    notes = [n for n in track.notes if not inside(n)] + copied
    notes.sort(key=lambda n: (n.start, n.pitch))
    def splice(a, b, default):
        left = [(t, v) for t, v in a if t < start]
        mid = _window(b, start, end)
        if left and (not mid or mid[0][0] > start):
            mid.insert(0, (start, default))
        prior = [v for t, v in a if t < end]
        right = [(t, v) for t, v in a if t >= end]
        if mid and (not right or right[0][0] > end):
            mid.append((end, prior[-1] if prior else default))
        return left + mid + right

    bends = splice(track.pitch_bends, donor.pitch_bends, 0)
    controls = []
    for number in sorted({c.number for c in track.control_changes + donor.control_changes}):
        if number not in (1, 7, 11, 64):
            raise ValueError("含自定义控制器的候选请先单独编辑，避免拼接时破坏通道状态")
        events = splice(_controls(track, number), _controls(donor, number),
                        {7: 100, 11: 127}.get(number, 0))
        controls.extend(CanonicalCC(number, v, t) for t, v in events)
    return replace(track, notes=notes, pitch_bends=bends,
                   control_changes=sorted(controls, key=lambda c: c.time))
