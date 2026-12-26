"""从伴奏的合唱音色里分出反复出现的合成器主奏与铺底。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace

from .accompaniment import pair_onsets
from .instrumentation import GM_NAMES
from .recovery import has_onset, index_onsets
from .schema import CanonicalCC


def _fill_repetitions(notes, anchors):
    """只在前后同键都已确认、附近没有另一种音色时接上中间的重奏。"""
    by_key = defaultdict(list)
    for i in sorted(anchors):
        by_key[notes[i].pitch].append(i)
    times = {p: [notes[i].start for i in seq] for p, seq in by_key.items()}
    labels = anchors.copy()
    for i, n in enumerate(notes):
        if i in anchors or n.pitch not in times:
            continue
        starts = times[n.pitch]
        lo = bisect_left(starts, n.start - 4)
        hi = bisect_right(starts, n.start + 4)
        if hi - lo < 2 or not starts[lo] < n.start < starts[hi - 1]:
            continue
        programs = {anchors[j] for j in by_key[n.pitch][lo:hi]}
        if len(programs) == 1:
            labels[i] = programs.pop()
    return labels


def restore_synth_parts(tracks, mix, sketch, palette):
    """两条独立的合成器声部都能解释同一合唱轨时才拆分，保留原音符。"""
    if palette.mode != "auto" or not mix:
        return tracks
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    choir = [t for t in active if t.program == 52 and t.role in ("other", "recovered")]
    sources = [t for t in choir if t.role == "other"]
    if len(sources) != 1 or any(t.control_changes or t.pitch_bends for t in choir):
        return tracks
    guide = [t for t in sketch if t.notes and not t.is_drum and not t.default_muted]
    if any(52 <= t.program <= 54 for t in guide) or any(80 <= t.program < 88 for t in active):
        return tracks
    leads = [t for t in guide if 80 <= t.program < 88]
    pads = [t for t in guide if 88 <= t.program < 96]
    # 单独的主奏预测可能来自低八度弦乐或音色叠层，不能据此替换合唱。
    if len(leads) != 1 or len(pads) != 1:
        return tracks
    notes = sorted((n for t in choir for n in t.notes), key=lambda n: n.start)
    raw = index_onsets((n.pitch, n.start) for n in mix)
    # 速写的族首编号不区分具体波形。主奏用锯齿波，铺底沿用分轨的暖音色。
    parts = {81: leads[0], 89: pads[0]}
    support = {p: set(pair_onsets(notes, t.notes, .08)) for p, t in parts.items()}
    ambiguous = set.intersection(*support.values())
    anchors = {}
    for program, part in parts.items():
        confirmed = [i for i in support[program] - ambiguous if has_onset(raw, notes[i], .08)]
        if (len(confirmed) < max(16, .35 * len(part.notes))
                or len({int(notes[i].start // 5) for i in confirmed}) < 3
                or len({notes[i].pitch for i in confirmed}) < 3):
            return tracks
        anchors.update(dict.fromkeys(confirmed, program))
    if len(anchors) < .6 * len(notes):
        return tracks
    labels = _fill_repetitions(notes, anchors)
    for i in ambiguous:
        labels.pop(i, None)
    moved = {id(notes[i]) for i in labels}
    donors = set(map(id, choir))
    result = []
    for t in tracks:
        if id(t) not in donors:
            result.append(t)
            continue
        keep = [n for n in t.notes if id(n) not in moved]
        if keep:
            result.append(t if len(keep) == len(t.notes) else replace(t, notes=keep))
    for program in parts:
        selected = [n for i, n in enumerate(notes) if labels.get(i) == program]
        ends = {}
        for n in selected:
            if ends.get(n.pitch, 0.) > n.start:
                return tracks
            ends[n.pitch] = n.end
        # 合唱的原力度直接交给锯齿波会盖过伴奏。仅调新通道音量，保留逐音力度。
        controls = [CanonicalCC(7, 75, 0.)] if program == 81 else []
        result.append(replace(sources[0], name=GM_NAMES[program], program=program,
                              notes=selected, control_changes=controls))
    return result
