"""复核被分到合成器铺底音色的补音乐句，保留独立合成器及齐奏。"""

from dataclasses import replace

from .postprocess import separate_phrases
from .recovery import PitchTimeline, has_onset, index_onsets


def _bowed_phrase(phrase, bowed, competing):
    """要求多次独立起奏均指向弓弦乐，避免仅凭一个厚和弦改色。"""
    attacks = 0
    last = float("-inf")
    hits = 0
    for n in phrase:
        if n.start - last > .06:
            last = n.start
            attacks += 1
        if has_onset(bowed, n, .08) and not has_onset(competing, n, .08):
            hits += 1
    return attacks >= 8 and len({n.pitch for n in phrase}) >= 3 and hits >= .8 * len(phrase)


def _accordion_lead_in(phrase, following, evidence, occupied):
    """手风琴八度旋律紧接单线补音时，允许交接处漏掉最后一个速写音。"""
    if len(phrase) < 4 or any(a.end > b.start for a, b in zip(phrase, phrase[1:])):
        return False
    last = phrase[-1]
    if not any(abs(n.start - last.end) < .1 and 0 < abs(n.pitch - last.pitch) <= 5
               and has_onset(evidence, n, .08) for n in following):
        return False
    doubled = 0
    for n in phrase:
        if occupied.overlaps(n.pitch, n.start, n.end):
            return False
        direct = has_onset(evidence, n, .08)
        upper = has_onset(evidence, replace(n, pitch=n.pitch + 12), .08)
        if n is not last and not (direct or upper):
            return False
        doubled += direct and upper
    return doubled >= 2


def restore_pad_phrases(tracks, load_guide, palette):
    """只拆分单一补音来源，手风琴接回已确认的声部，弦乐另保留独立通道。"""
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    pads = [t for t in active if 88 <= t.program <= 95]
    if len(pads) != 1 or pads[0].role != "recovered" or len(pads[0].notes) < 4:
        return tracks
    pad = pads[0]
    if pad.control_changes or pad.pitch_bends:
        return tracks
    accordions = [t for t in active if t.program == 21]
    target = accordions[0] if len(accordions) == 1 else None
    if target and (target.role != "recovered" or target.pitch_bends or target.control_changes
                   or palette.target(21) != 21):
        target = None
    strings = palette.target(48) == 48 and any(t.role == "strings" and t.program == 48 for t in active)
    if not target and not strings:
        return tracks
    guide = [t for t in load_guide() if t.notes and not t.is_drum and not t.default_muted]
    if any(88 <= t.program <= 95 for t in guide):
        return tracks

    def evidence(accept):
        return index_onsets((n.pitch, n.start) for t in guide if accept(t.program) for n in t.notes)

    family = {40, 41, 42, 43, 48, 49}
    bowed = evidence(lambda p: p in family)
    competing = evidence(lambda p: p not in family and p != 44)
    accordion = evidence(lambda p: p == 21)
    occupied = PitchTimeline(target.notes) if target else None
    kept, section, pickups = [], [], []
    for phrase in separate_phrases(pad.notes, gap=.5):
        if strings and _bowed_phrase(phrase, bowed, competing):
            section.extend(phrase)
        elif target and _accordion_lead_in(phrase, target.notes, accordion, occupied):
            pickups.extend(phrase)
        else:
            kept.extend(phrase)
    if not section and not pickups:
        return tracks
    result = []
    for track in tracks:
        if track is pad:
            if kept:
                result.append(replace(pad, notes=kept))
        elif track is target and pickups:
            result.append(replace(target, notes=sorted(target.notes + pickups, key=lambda n: (n.start, n.pitch))))
        else:
            result.append(track)
    if section:
        result.append(replace(pad, name="补音 · 弦乐副声部", program=48, notes=section))
    return result
