"""联合转谱中互证键盘与吉他专轨，保护原有齐奏及演奏控制。"""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from statistics import median

from .postprocess import separate_phrases
from .recovery import PitchTimeline, has_onset, index_onsets
from .schema import CanonicalTrack


def _active(tracks):
    return [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]


def _keyboard_hits(notes, evidence, raw):
    return [n for n in notes if has_onset(evidence, n, .08) and has_onset(raw, n, .08)]


def _keyboard_support(notes, evidence, raw):
    """速写和原声均需独立支持多个起音，避免一个大和弦决定整句归属。"""
    hits = _keyboard_hits(notes, evidence, raw)
    return len(hits) >= .8 * len(notes) and len({int(n.start) for n in hits}) >= 4


def _keyboard_continuation(source, lead, keyboard, guitar, evidence, raw):
    """分轨在休止后换了吉他音色，仅接回紧邻已确认键盘的下一整句。"""
    if lead.program not in (26, 27) or lead.control_changes or lead.pitch_bends:
        return None
    # 真正持续演奏的吉他，即便局部与键盘节奏一致也保留。
    supported = sum(has_onset(guitar, n, .08) for n in lead.notes)
    if supported > .1 * len(lead.notes):
        return None
    boundary = max(n.end for n in source.notes)
    for phrase in separate_phrases(lead.notes):
        start = phrase[0].start
        if not 0 <= start - boundary <= .5 or len(phrase) < 16:
            continue
        stop = max(n.end for n in phrase)
        # 只有键盘完全缺席的空档才接续，保护同度和不同音高的真实齐奏。
        if any(n.start < stop and n.end > start for t in keyboard for n in t.notes):
            return None
        # 独立吉他证据须来自留下的乐句，候选句中成组的吉他起音也必须保护。
        shared = sum(has_onset(guitar, n, .08) for n in phrase)
        if supported - shared < 6 or shared > 1 or shared > .03 * len(phrase):
            return None
        if _keyboard_support(phrase, evidence, raw):
            return phrase
    return None


def restore_keyboard_track(tracks, mix, load_guide, palette):
    """两种吉他并存时，检查整条原声吉他是否其实是未覆盖的键盘声部。"""
    if not mix or palette.mode == "exact":
        return tracks
    active = _active(tracks)
    guitars = [t for t in active if t.role == "guitar" and 24 <= t.program <= 31]
    keyboard = [t for t in active if t.program < 8]
    acoustic = [t for t in guitars if t.program in (24, 25)]
    if len(acoustic) != 1 or len(guitars) < 2 or not any(
        t.role == "piano" and len(t.notes) >= 16 for t in keyboard
    ):
        return tracks
    source = acoustic[0]
    if source.control_changes or source.pitch_bends or len(source.notes) < 16:
        return tracks
    occupied = PitchTimeline(n for t in keyboard for n in t.notes)
    if any(occupied.overlaps(n.pitch, n.start - .05, n.end + .05) for n in source.notes):
        return tracks
    guide = _active(load_guide())
    keys = [t for t in guide if t.program < 8]
    strings = [t for t in guide if 24 <= t.program <= 31]
    if len(keys) != 1 or keys[0].program not in (0, 4) or not strings:
        return tracks
    # 速写必须确实听到另一条吉他。任何同音吉他证据都保留整轨，避免拆散齐奏。
    guitar = index_onsets((n.pitch, n.start) for t in strings for n in t.notes)
    if any(has_onset(guitar, n, .08) for n in source.notes):
        return tracks
    if sum(has_onset(guitar, n, .08) for t in guitars if t is not source for n in t.notes) < 6:
        return tracks
    evidence = index_onsets((n.pitch, n.start) for n in keys[0].notes)
    raw = index_onsets((n.pitch, n.start) for n in mix)
    if not _keyboard_support(source.notes, evidence, raw):
        return tracks
    revised = replace(source, program=0, name=f"钢琴副声部 · {source.name}", role="recovered")
    if len(guitars) == 2:
        lead = next(t for t in guitars if t is not source)
        phrase = _keyboard_continuation(source, lead, keyboard, guitar, evidence, raw)
        if phrase:
            moved = {id(n) for n in phrase}
            remaining = replace(lead, notes=[n for n in lead.notes if id(n) not in moved])
            revised = replace(revised, notes=[*source.notes, *phrase])
            return [revised if t is source else remaining if t is lead else t for t in tracks]
    return [revised if t is source else t for t in tracks]


def _exposed_phrases(voices, competing):
    """只取速写吉他和钢琴专轨都休止的完整乐句，不从和弦或长音中间切开。"""
    sections = list(separate_phrases(competing))
    blocks = list(separate_phrases(voices, gap=.04))
    cursor = 0
    start = 0
    previous = 0
    for section in [*sections, []]:
        stop = section[0].start - .08 if section else float("inf")
        free = []
        while cursor < len(blocks) and blocks[cursor][0].start < stop:
            block = blocks[cursor]
            cursor += 1
            if block[0].start >= start and max(n.end for n in block) <= stop:
                free.extend(block)
        # 零星起音之间的空隙不足以判断换奏，至少一侧应为成段的独立声部。
        if not sections or max(previous, len(section)) >= 16:
            yield from separate_phrases(free)
        if section:
            start = max(n.end for n in section) + .08
            previous = len(section)


def _independent_attacks(voices, piano, strings, keys, mix):
    """找出不应由相邻电钢琴乐句跨过的独立起音。"""
    sounding = PitchTimeline(keys)
    attacks = index_onsets((n.pitch, n.start) for n in voices)
    strong = index_onsets((n.pitch, n.start) for n in mix if getattr(n, "confidence", 1.) >= .5)
    # 专轨钢琴起音永远保留。只有键盘正在延续同音且两路都不支持重拨，
    # 才允许跨过速写中孤立的弱吉他音。
    guards = [n.start for n in piano]
    times = sorted(n.start for n in strings)
    for n in strings:
        isolated = bisect_right(times, n.start + .5) - bisect_left(times, n.start - .5) == 1
        if (isolated and sounding.crosses(n.pitch, n.start)
                and not has_onset(strong, n, .08) and not has_onset(attacks, n, .08)):
            continue
        guards.append(n.start)
    return sorted(guards)


def _keyboard_edges(voices, moved, guards, evidence, raw):
    """已确认的电钢琴乐句，按相邻独立起音接回被延音挡住的和弦。"""
    anchors = {id(n) for n in moved}
    regions = {}
    for n in voices:
        k = bisect_left(guards, n.start - .08)
        if k == len(guards) or guards[k] > n.start + .08:
            regions.setdefault(k, []).append(n)
    for region in regions.values():
        for phrase in separate_phrases(region):
            confirmed = [i for i, n in enumerate(phrase) if id(n) in anchors]
            if not confirmed:
                continue
            # 两端独立计票，避免一侧的密集和弦给另一侧的换奏提供依据。
            for edge in (phrase[:confirmed[0]], phrase[confirmed[-1] + 1:]):
                if edge and len(_keyboard_hits(edge, evidence, raw)) * 3 >= 2 * len(edge):
                    yield from edge


def restore_exposed_keyboard(tracks, mix, load_guide, palette):
    """电钢琴被拆成木吉他和净音吉他时，只在两种音色都有充分证据时接回。"""
    if not mix or palette.mode != "auto":
        return tracks
    active = _active(tracks)
    guitars = [t for t in active if t.role == "guitar" and 24 <= t.program <= 31]
    if (len(guitars) != 2 or not any(t.program in (24, 25) for t in guitars)
            or not any(t.program in (26, 27) for t in guitars)
            or any(t.control_changes or t.pitch_bends for t in guitars)):
        return tracks
    guide = _active(load_guide())
    keys = [t for t in guide if t.program < 8]
    if len(keys) != 1 or keys[0].program != 4:
        return tracks
    strings = [n for t in guide if 24 <= t.program <= 31 for n in t.notes]
    piano = [n for t in active if t.role == "piano" for n in t.notes]
    evidence = index_onsets((n.pitch, n.start) for n in keys[0].notes)
    raw = index_onsets((n.pitch, n.start) for n in mix)
    voices = [n for t in guitars for n in t.notes]
    first = {id(n) for n in guitars[0].notes}
    moved = []
    switched = False
    for phrase in _exposed_phrases(voices, [*strings, *piano]):
        if len(phrase) < 24 or not _keyboard_support(phrase, evidence, raw):
            continue
        moved.extend(phrase)
        # 必须有同一句跨越两种音色，避免把互不相干的两段独奏合在一起。
        count = sum(id(n) in first for n in phrase)
        if 0 < count < len(phrase):
            switched = True
    if not switched:
        return tracks
    guards = _independent_attacks(voices, piano, strings, keys[0].notes, mix)
    extra = _keyboard_edges(voices, moved, guards, evidence, raw)
    moved.extend(extra)
    moved.sort(key=lambda n: n.start)
    ids = {id(n) for n in moved}
    groups = [[n for n in t.notes if id(n) in ids] for t in guitars]
    for group in groups:
        hits = _keyboard_hits(group, evidence, raw)
        if len(hits) < max(8, .75 * len(group)) or len({int(n.start) for n in hits}) < 2:
            return tracks
    # 两把吉他同时拨弦或同音延续时保留原来的分轨。
    sounding = PitchTimeline(groups[0])
    attacks = sorted(n.start for n in groups[0])
    for n in groups[1]:
        if (bisect_left(attacks, n.start - .08) != bisect_right(attacks, n.start + .08)
                or sounding.overlaps(n.pitch, n.start, n.end)):
            return tracks
    result = []
    for t in tracks:
        if t is not guitars[0] and t is not guitars[1]:
            result.append(t)
        elif kept := [n for n in t.notes if id(n) not in ids]:
            result.append(replace(t, notes=kept))
    result.append(CanonicalTrack("电钢琴副声部", 4, notes=moved, role="recovered",
                                 source_engine="consensus"))
    return result


def split_missing_guitar(tracks, load_guide, palette):
    """吉他全轨缺失时，检查钢琴专轨是否同时收进两条可独立验证的声部。"""
    active = _active(tracks)
    piano = [t for t in active if t.role == "piano" and t.program == 0]
    if len(piano) != 1 or any(24 <= t.program <= 31 for t in active):
        return tracks
    source = piano[0]
    if len(source.notes) < 48 or source.pitch_bends or any(
        cc.number not in (64, 66, 67) for cc in source.control_changes
    ):
        return tracks
    guide = _active(load_guide())
    guitars = [t for t in guide if 24 <= t.program <= 31]
    if len(guitars) != 1 or palette.target(guitars[0].program) != guitars[0].program:
        return tracks
    guitar = guitars[0]
    keys = [n for t in guide if 0 <= t.program <= 7 for n in t.notes]
    if len(keys) < 16 or len(guitar.notes) < 32:
        return tracks
    keyboard = index_onsets((n.pitch, n.start) for n in keys)
    strings = index_onsets((n.pitch, n.start) for n in guitar.notes)
    original = index_onsets((n.pitch, n.start) for n in source.notes)
    # 速写中的键盘也必须独立命中原轨，防止把钢琴独奏整体换成吉他。
    supported = sum(has_onset(original, n, .05) and not has_onset(strings, n, .08) for n in keys)
    if supported < .6 * len(keys):
        return tracks
    kept, moved = [], []
    for n in source.notes:
        # 同度齐奏和密集同键重拨保留在原轨，只接受双向唯一的匹配。
        times = strings.get(n.pitch, ())
        i = bisect_left(times, n.start - .05)
        if bisect_right(times, n.start + .05) != i + 1 or has_onset(keyboard, n, .08):
            kept.append(n)
            continue
        onsets = original[n.pitch]
        if bisect_right(onsets, times[i] + .05) - bisect_left(onsets, times[i] - .05) == 1:
            moved.append(n)
        else:
            kept.append(n)
    if len(moved) < .8 * len(guitar.notes) or len({int(n.start // 5) for n in moved}) < 3:
        return tracks
    result = [replace(t, notes=kept) if t is source else t for t in tracks]
    result.append(CanonicalTrack("吉他副声部", guitar.program, notes=moved, role="guitar",
                                 source_engine="consensus", has_native_velocity=source.has_native_velocity))
    return result


def recover_keyboard(tracks, mix, load_guide, palette):
    """专轨能确认键盘但覆盖不足时，只补全谱无人演奏的同键空缺。"""
    active = _active(tracks)
    piano = [t for t in active if t.role == "piano" and t.program == 0]
    if not mix or len(piano) != 1:
        return tracks
    source = piano[0]
    if len(source.notes) < 16 or source.pitch_bends or source.control_changes:
        return tracks
    keys = [t for t in _active(load_guide()) if t.program < 8]
    if len(keys) != 1 or keys[0].program not in (0, 4) or palette.target(keys[0].program) != keys[0].program:
        return tracks
    guide = keys[0]
    if len(guide.notes) < 1.5 * len(source.notes) or guide.pitch_bends or guide.control_changes:
        return tracks
    # 仅用两版都弹到的音估计力度比例，避免把速写的整体响度带入分轨。
    evidence = index_onsets((n.pitch, n.start) for n in guide.notes)
    confirmed = [n for n in source.notes if has_onset(evidence, n, .05)]
    if len(confirmed) < .8 * len(source.notes):
        return tracks
    original = index_onsets((n.pitch, n.start) for n in confirmed)
    velocities = [n.velocity for n in guide.notes if has_onset(original, n, .05)]
    if not velocities:
        return tracks
    scale = median(n.velocity for n in confirmed) / max(1, median(velocities))
    onsets = index_onsets((n.pitch, n.start) for n in mix)
    occupied = PitchTimeline(n for t in active for n in t.notes)
    added = []
    ends = {}
    for n in sorted(guide.notes, key=lambda note: note.start):
        if (not has_onset(onsets, n, .05) or n.start < ends.get(n.pitch, 0)
                or occupied.overlaps(n.pitch, n.start - .05, n.end + .05)):
            continue
        added.append(replace(n, velocity=max(1, min(127, round(n.velocity * scale)))))
        ends[n.pitch] = n.end + .05
    if len(added) < 4 or len({int(n.start) for n in added}) < 3:
        return tracks
    notes = sorted([*source.notes, *added], key=lambda n: (n.start, n.pitch))
    return [replace(t, notes=notes) if t is source else t for t in tracks]
