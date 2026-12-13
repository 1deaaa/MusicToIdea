"""乐句预览与主谱差量之间的转换，仅在主动采纳时修改主谱。"""

import secrets
from dataclasses import asdict

from core.midi.schema import CanonicalNote, CanonicalTrack


def wire_phrase(draft):
    return {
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


def send_phrase(score, track, **options):
    preview_id = secrets.token_hex(6)
    score.live_client.send_ui_command(
        "add_draft_track",
        dict(wire_phrase(track), document_version=score.document_version,
             preview=True, preview_id=preview_id, **options),
    )
    return preview_id


def preview_selection(score, result, name):
    """只允许完整落在选区内的逐音变化，保留没有改动的和弦声部和绝对拍位。"""
    ui = score.ui_context
    ti = ui.get("active_track_index")
    selected = set(map(str, ui.get("selected_note_ids", [])))
    if not selected or type(ti) is not int or not 0 <= ti < len(score.tracks):
        raise ValueError("先在钢琴窗圈选一个声部，再试听补丁")
    if not result.note_delta:
        raise ValueError("没有可预览的音符变化")
    changes = {}
    for d in result.note_delta:
        if d["track"] != ti or d["id"] not in selected:
            raise ValueError("补丁超出当前选区，请限定轨号和 selection")
        changes[d["id"]] = d["after"]
    source = score.tracks[ti]
    notes = []
    seen = set()
    first = float("inf")
    for j, n in enumerate(source.notes):
        nid = str(score.note_id_map.get((ti, j)))
        if nid not in selected:
            continue
        seen.add(nid)
        first = min(first, n.start)
        row = changes.get(nid, asdict(n))
        if row:
            notes.append(CanonicalNote(**row))
    if seen != selected or not notes:
        raise ValueError("选区已过期或补丁将删除整个选区")
    draft = CanonicalTrack(name or source.name + " · 修订", source.program,
                           is_drum=source.is_drum, notes=notes)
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
    return replace(track, notes=notes)
