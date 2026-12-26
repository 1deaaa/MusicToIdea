"""联合转谱中复核误归其他乐器的吉他声部。"""

from dataclasses import replace
from statistics import median

from .accompaniment import pair_onsets
from .instrumentation import GM_NAMES
from .recovery import index_onsets, has_onset
from .residual_piano import park_residual
from .review import RESIDUAL_PROGRAMS
from .schema import CanonicalTrack


def _active(tracks):
    return [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]


def _index(notes):
    return index_onsets((n.pitch, n.start) for n in notes)


def reconnect_guitar(tracks, mix, sketch, palette):
    """其他伴奏在分窗交界从电吉他换到键盘时，检查前后是否仍是同一声部。"""
    if palette.mode != "auto" or not mix:
        return tracks
    parts = [t for t in _active(tracks) if t.role == "other" and len(t.notes) >= 24]
    guitars = [t for t in parts if 26 <= t.program <= 31]
    keys = [t for t in parts if t.program < 8]
    if len(guitars) != 1 or len(keys) != 1:
        return tracks
    guitar, keyboard = guitars[0], keys[0]
    if any(t.control_changes or t.pitch_bends for t in (guitar, keyboard)):
        return tracks
    first, second = sorted((guitar, keyboard), key=lambda t: min(n.start for n in t.notes))
    gap = min(n.start for n in second.notes) - max(n.end for n in first.notes)
    if not 0 <= gap <= .5:
        return tracks
    guide = _active(sketch)
    leads = [t for t in guide if t.program == guitar.program]
    if len(leads) != 1:
        return tracks
    lead = leads[0]
    backing = _index(n for t in guide if t is not lead for n in t.notes)
    raw = _index(mix)
    # 多个窗口可能同时有另一把吉他或键盘。要求两侧各自有足够独立的起音，
    # 按起音密度比较两侧节奏。键盘与吉他的音尾校准不同，直接比较音长会有偏差。
    pitches, densities, spans = [], [], []
    for t in (first, second):
        pairs = pair_onsets(t.notes, lead.notes, .08)
        hits = [t.notes[i] for i, n in pairs.items() if not has_onset(backing, n, .08)
                and has_onset(raw, n, .05)]
        if (len(hits) < .5 * len(t.notes) or len({int(n.start) for n in hits}) < 4
                or sum(has_onset(backing, n, .08) for n in t.notes) > .25 * len(t.notes)):
            return tracks
        spans.append((min(n.start for n in hits), max(n.end for n in hits)))
        pitches.append(median(n.pitch for n in t.notes))
        densities.append(len(t.notes) / (max(n.end for n in t.notes) - min(n.start for n in t.notes)))
    if (spans[1][0] - spans[0][1] > .75 or abs(pitches[0] - pitches[1]) > 5
            or max(densities) > 1.5 * min(densities)):
        return tracks
    merged = replace(guitar, notes=sorted(first.notes + second.notes, key=lambda n: n.start))
    return [merged if t is guitar else t for t in tracks if t is not keyboard]


def restore_high_guitar(tracks, mix, sketch, palette):
    """贝斯整轨都在高音区且重复另一条伴奏时，复核是否为电吉他串入。"""
    if palette.mode != "auto" or not mix:
        return tracks, []
    bass = [t for t in _active(tracks) if t.role == "bass"]
    if len(bass) != 1:
        return tracks, []
    source = bass[0]
    notes = source.notes
    # 有真正低音时，不能凭局部高音和吉他同度就改动贝斯。
    if (source.control_changes or source.pitch_bends or not 32 <= source.program < 40
            or len(notes) < 32 or min(n.pitch for n in notes) < 45
            or len({n.pitch for n in notes}) < 4 or len({int(n.start) for n in notes}) < 8):
        return tracks, []
    guide = _active(sketch)
    guitars = [t for t in guide if 26 <= t.program <= 31]
    if len(guitars) != 1 or any(32 <= t.program < 40 for t in guide):
        return tracks, []
    guitar = guitars[0]
    if any(t.program == guitar.program and not t.is_drum for t in tracks):
        return tracks, []
    backing = _index(n for t in guide if t is not guitar for n in t.notes)
    raw = _index(mix)
    pairs = pair_onsets(notes, guitar.notes, .06)
    confirmed = [notes[i] for i, n in pairs.items()
                 if has_onset(raw, n, .05) and not has_onset(backing, n, .08)]
    if len(confirmed) < .8 * len(notes):
        return tracks, []

    # 两个分离输出中反复出现相同的旋律。保留速写另有声部支持的齐奏和较长的铺底。
    result = tracks
    held = []
    for t in _active(tracks):
        if t.role != "other" or t.program not in RESIDUAL_PROGRAMS["guitar_double"]:
            continue
        doubles = {id(t.notes[i]) for i, n in pair_onsets(t.notes, confirmed, .035).items()
                   if t.notes[i].end <= n.end + .08 and not has_onset(backing, t.notes[i], .08)}
        result, rows = park_residual(result, t, doubles, "guitar_double")
        held.extend(rows)
    if len(held) < .25 * len(notes):
        return tracks, []
    restored = CanonicalTrack(GM_NAMES[guitar.program], program=guitar.program, role="guitar",
                              notes=notes, source_engine="consensus", has_native_velocity=True)
    return [restored if t is source else t for t in result], held
