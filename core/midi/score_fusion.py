"""用整曲速写复核交响合谱的持续弦乐与键盘乐句。"""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace
from functools import cache

from .postprocess import separate_phrases
from .recovery import PitchTimeline, has_onset, index_onsets
from .schema import CanonicalTrack


def _chords(notes):
    """两个以上不同音高同时起落，且相邻乐句再次出现。"""
    ordered = sorted(notes, key=lambda n: n.start)
    groups = []
    for n in ordered:
        if not groups or n.start - groups[-1][0].start > .12:
            groups.append([])
        groups[-1].append(n)
    chords = []
    for group in groups:
        chord = [n for n in group if any(
            n.pitch != m.pitch and abs(n.end - m.end) <= .3 for m in group
        )]
        if chord:
            chords.append(chord)
    return [n for i, chord in enumerate(chords)
            if any(1 <= abs(chord[0].start - other[0].start) <= 8
                   for other in chords[max(0, i-1):i+2])
            for n in chord]


def _recover_strings(tracks, mix, load_guide):
    """先用现有原声候选检查空缺，仅在成组缺失时调用速写。"""
    active = PitchTimeline(n for t in tracks if not t.is_drum and not t.default_muted for n in t.notes)

    def missing(n):
        return (24 <= n.pitch <= 94 and n.end - n.start >= 1
                and not active.overlaps(n.pitch, n.start - .05, n.end + .05))

    gaps = defaultdict(list)
    for n in _chords(n for n in mix if missing(n)):
        gaps[n.pitch].append(n)
    if not gaps:
        return tracks

    candidates = []
    sustained = defaultdict(list)
    for track in load_guide():
        if track.is_drum or track.default_muted or track.program not in (40, 41, 42, 43, 44, 48, 49, 50, 51):
            continue
        for n in track.notes:
            if n.end - n.start >= 1:
                sustained[n.pitch].append(n)
            if missing(n) and any(
                min(n.end, m.end) - max(n.start, m.start) > .5 * (n.end - n.start)
                for m in gaps.get(n.pitch, ())
            ):
                candidates.append(n)
    # 速写可能在多轨给出同音齐奏。每个音高仅保留一次，避免新轨自身叠击。
    ends = {}
    unique = []
    for n in sorted(candidates, key=lambda k: (k.start, -k.end)):
        if n.start >= ends.get(n.pitch, 0):
            ends[n.pitch] = n.end
            unique.append(n)
    notes = [replace(n, velocity=max(1, min(80, round(.75 * n.velocity)))) for n in _chords(unique)]
    if not notes:
        return tracks
    # 同一和弦已由铺底音色演奏的长音只换轨，避免弦乐句中间跳回合成器。
    # 带有演奏曲线的原轨不拆分，保留原有表情。
    result = []
    layer = list(notes)
    for track in tracks:
        if (track.program not in range(88, 96) or track.default_muted or track.is_drum
                or track.control_changes or track.pitch_bends):
            result.append(track)
            continue
        kept = []
        for n in track.notes:
            supported = (n.end - n.start >= 1
                         and any(abs(n.start - m.start) <= .12 and n.pitch != m.pitch for m in notes)
                         and any(abs(n.start - m.start) <= .12 and
                                 min(n.end, m.end) - max(n.start, m.start) >= .7 * (n.end - n.start)
                                 for m in sustained[n.pitch]))
            if supported and not any(m.pitch == n.pitch and m.start < n.end and n.start < m.end for m in layer):
                layer.append(n)
            else:
                kept.append(n)
        if kept:
            result.append(replace(track, notes=kept))
    layer.sort(key=lambda n: (n.start, n.pitch))
    return [*result, CanonicalTrack("补音 · 弦乐长音", 48, notes=layer,
                                   role="recovered", source_engine="consensus")]


def _keyboard_phrases(tracks, load_guide):
    piano = [t for t in tracks if t.program == 0 and not t.is_drum and not t.default_muted and t.notes]
    if len(piano) != 1:
        return tracks
    keys = PitchTimeline(piano[0].notes)
    attacks = sorted(n.start for n in piano[0].notes)

    def on_beat(note):
        i = bisect_left(attacks, note.start - .08)
        return i < len(attacks) and attacks[i] <= note.start + .08

    evidence = None
    result = []
    for track in tracks:
        if (track.program not in (80, 89) or track.is_drum or track.default_muted
                or track.control_changes or track.pitch_bends):
            result.append(track)
            continue
        kept, moved = [], []
        for phrase in separate_phrases(track.notes, gap=.5):
            # 节奏对齐只决定是否值得复核，整句换轨还须速写键盘声部提供同音起奏。
            if len(phrase) < 8 or sum(map(on_beat, phrase)) < .9 * len(phrase):
                kept.extend(phrase)
                continue
            if evidence is None:
                evidence = index_onsets((n.pitch, n.start) for t in load_guide()
                                        if t.program in (0, 4) and not t.is_drum and not t.default_muted
                                        for n in t.notes)
            if sum(has_onset(evidence, n, .08) for n in phrase) < .2 * len(phrase):
                kept.extend(phrase)
                continue
            for n in phrase:
                if keys.overlaps(n.pitch, n.start, n.end):
                    n = replace(n, velocity=max(1, round(.6 * n.velocity)))
                moved.append(n)
        if not moved:
            result.append(track)
            continue
        if kept:
            result.append(replace(track, notes=kept))
        result.append(replace(track, name=f"钢琴副声部 · {track.name}", program=0, notes=moved))
    return result


def fuse_score(tracks, mix, load_guide, palette, log=None):
    """共用一次延迟加载的速写结果，不读取参考谱。"""
    guide = cache(load_guide)
    if palette.target(48) == 48:
        extended = _recover_strings(tracks, mix, guide)
        if log and extended is not tracks:
            log(f"    [弦乐] 原声与速写共同确认，整理 {len(extended[-1].notes)} 个持续音")
        tracks = extended
    if palette.target(0) == 0:
        result = _keyboard_phrases(tracks, guide)
        if log:
            count = sum(len(t.notes) for t in result if t.name.startswith("钢琴副声部 · "))
            if count:
                log(f"    [钢琴] 速写与分轨节奏互证，副声部归入 {count} 音")
        tracks = result
    return tracks
