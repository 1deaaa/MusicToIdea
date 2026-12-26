"""复核其他伴奏中的第二条钢琴和缺乏原声依据的密集和弦，保留可恢复记录。"""

from bisect import bisect_left, bisect_right
from dataclasses import replace

from .postprocess import separate_phrases
from .recovery import PitchTimeline, has_onset, index_onsets
from .review import RESIDUAL_PROGRAMS


def park_residual(tracks, extra, candidates, reason):
    """原轨必须能唯一定位且保留发声音，保证暂存后仍可原样恢复。"""
    if not candidates or not extra.name or extra.control_changes or extra.pitch_bends:
        return tracks, []
    source = extra.name
    peers = [t for t in tracks if t is not extra and t.program == extra.program and not t.is_drum]
    conflicts = [t for t in peers if t.name == source]
    if conflicts:
        # 自动合谱中两条模型输出都可能叫 clean electric guitar。仅区分明确的专轨，
        # 多条同名伴奏或标记后仍重名时保留原谱，避免恢复到错误的轨道。
        if reason != "other_chord" or any(t.role not in ("guitar", "piano") for t in conflicts):
            return tracks, []
        source = f"其他伴奏 · {source}"
    if len(source) > 256 or any(t.name == source for t in peers):
        return tracks, []
    # 原谱同键交叠时无法保证可恢复，保留整轨。
    ends = {}
    for n in sorted(extra.notes, key=lambda n: n.start):
        if n.start < ends.get(n.pitch, 0) - 0.001:
            return tracks, []
        ends[n.pitch] = n.end
    keep = []
    held = []
    for n in extra.notes:
        if id(n) not in candidates or not 0 <= n.start < n.end <= 86400 or not 1 <= n.velocity <= 127:
            keep.append(n)
        else:
            held.append(
                {
                    "source": source,
                    "program": extra.program,
                    "pitch": n.pitch,
                    "start": n.start,
                    "end": n.end,
                    "velocity": n.velocity,
                    "mix": None,
                    "stem": None,
                    "reason": reason,
                }
            )
    if not keep or not held:
        return tracks, []
    return [replace(t, name=source, notes=keep) if t is extra else t for t in tracks], held


def _other_attacks(tracks, extra):
    return index_onsets((n.pitch, n.start) for t in tracks
                        if t is not extra and not t.is_drum and not t.default_muted for n in t.notes)


def review_piano(tracks, mix, side, *, before_fusion=None):
    """复用已有的中置、侧声道起音，仅在有独立钢琴专轨时生成可恢复的暂存记录。"""
    # 专轨起音是否可靠按拆分前的识别结果判断，齐奏保护仍看最终发声轨。
    sources = tracks if before_fusion is None else before_fusion
    primary = [
        t for t in sources if t.role == "piano" and t.program == 0 and not t.default_muted and not t.is_drum
    ]
    residual = [
        t for t in tracks if t.role == "other" and t.program == 0 and not t.default_muted and not t.is_drum
    ]
    if len(primary) != 1 or len(residual) != 1 or not mix:
        return tracks, []
    main, extra = primary[0], residual[0]
    if len(main.notes) < 24 or len(extra.notes) < 24:
        return tracks, []
    onsets = index_onsets((n.pitch, n.start) for events in (mix, side) for n in events)
    if sum(has_onset(onsets, n, .1) for n in main.notes) * 2 < len(main.notes):
        return tracks, []
    # 独立声部仅用于保护同度，不能用来证明钢琴专轨可靠。
    others = _other_attacks(tracks, extra)
    missing = {id(n) for n in extra.notes if not has_onset(onsets, n, .1) and not has_onset(others, n, .1)}
    return park_residual(tracks, extra, missing, "other_piano")


def _weak_chords(notes, onsets, times):
    """只检查反复出现的整齐和弦。零散琶音和独奏不参与。"""
    for phrase in separate_phrases(notes, gap=.45):
        if len(phrase) < 12 or sum(has_onset(onsets, n, .1) for n in phrase) > .2 * len(phrase):
            continue
        # 原声检测器在这一段整体漏检时，没有足够依据判定伴奏出错。
        if bisect_right(times, phrase[-1].start + .12) - bisect_left(times, phrase[0].start - .12) < 3:
            continue
        groups = []
        for n in phrase:
            if not groups or n.start - groups[-1][0].start > .035:
                groups.append([])
            groups[-1].append(n)
        chords = [group for group in groups if len({n.pitch for n in group}) >= 3]
        if len(chords) < 3 or sum(map(len, chords)) * 2 < len(phrase):
            continue
        for chord in chords:
            yield from chord


def review_chords(tracks, mix, side):
    """起音稀少的密集伴奏中，保护原声延续音、侧声道和其他声部的同度齐奏。"""
    if not mix:
        return tracks, []
    onsets = index_onsets((n.pitch, n.start) for events in (mix, side) for n in events)
    sounding = PitchTimeline([*mix, *side])
    times = sorted(n.start for events in (mix, side) for n in events)
    result = tracks
    held = []
    for t in tracks:
        if (t.role != "other" or t.is_drum or t.default_muted or t.control_changes or t.pitch_bends
                or t.program not in RESIDUAL_PROGRAMS["other_chord"]):
            continue
        weak = [n for n in _weak_chords(t.notes, onsets, times)
                if not sounding.overlaps(n.pitch, n.start - .12, max(n.end, n.start + .12))]
        if not weak:
            continue
        others = _other_attacks(tracks, t)
        missing = {id(n) for n in weak if not has_onset(others, n, .1)}
        result, rows = park_residual(result, t, missing, "other_chord")
        held.extend(rows)
    return result, held
