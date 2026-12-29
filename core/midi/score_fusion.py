"""用整曲速写复核合谱的独奏、持续弦乐、键盘与手风琴乐句。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from functools import cache

from .accompaniment import pair_onsets
from .instrumentation import GM_NAMES
from .keyboard_fusion import (
    recover_keyboard, restore_exposed_keyboard, restore_keyboard_track, split_missing_guitar,
)
from .pad_fusion import restore_pad_phrases
from .postprocess import separate_phrases
from .recovery import PitchTimeline, has_onset, index_onsets, recovered_velocity
from .schema import CanonicalTrack
from .wind_fusion import restore_ensemble_sax, restore_wind_solo

_SUSTAINED_STRINGS = (40, 41, 42, 43, 44, 48, 49, 50, 51)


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
        if track.is_drum or track.default_muted or track.program not in _SUSTAINED_STRINGS:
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


def _string_section(t):
    return (t.role == "other" and t.program in (48, 49) and t.notes
            and not t.is_drum and not t.default_muted and not t.pitch_bends and not t.control_changes)


def restore_string_unisons(tracks, original, merged, sketch):
    """分轨和速写都听到了弦乐时，找回与钢琴或吉他同音、合谱时丢掉的弦乐。"""
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    unisons = index_onsets(
        (n.pitch, n.start) for t in active
        if (t.role == "piano" and t.program < 8) or (t.role == "guitar" and 24 <= t.program < 32)
        for n in t.notes
    )
    if not unisons or not any(_string_section(t) for t in active):
        return tracks
    guide = [n for t in sketch if not t.is_drum and not t.default_muted
             and t.program in _SUSTAINED_STRINGS for n in t.notes]
    if not guide:
        return tracks

    # 合谱时还在、后续才换轨或暂存的音，不能在这里再次加回。
    sounding = PitchTimeline(n for t in (*merged, *active) if not t.is_drum and not t.default_muted
                             and 40 <= t.program < 56 for n in t.notes)
    added = []
    for i, t in enumerate(tracks):
        if not _string_section(t):
            continue
        # 只接回原来就有的音，不能靠速写单独加一层弦乐。
        source = [n for s in original if _string_section(s) and (s.program, s.name) == (t.program, t.name)
                  for n in s.notes]
        pairs = pair_onsets(source, guide, .08)
        notes = sorted(t.notes, key=lambda n: n.start)
        starts = [n.start for n in notes]

        for j, m in pairs.items():
            n = source[j]
            if (min(n.end - n.start, m.end - m.start) < .2 or not has_onset(unisons, n, .08)
                    or sounding.overlaps(n.pitch, n.start - .08, n.end + .025)):
                continue
            # 两路音尾分歧大时，还要有原轨其他弦乐同起同收。
            left = bisect_left(starts, n.start - .1)
            right = bisect_right(starts, n.start + .1)
            if abs(n.end - m.end) > .2 and not any(abs(q.end - n.end) <= .2 for q in notes[left:right]):
                continue
            added.append((i, n))

    if not added:
        return tracks
    by_track = defaultdict(list)
    last_end = {}
    for i, n in sorted(added, key=lambda item: item[1].start):
        if n.start < last_end.get(n.pitch, 0):
            continue
        velocity = recovered_velocity(n, tracks[i].program, True, crossing=True)
        by_track[i].append(replace(n, velocity=velocity))
        last_end[n.pitch] = n.end
    result = list(tracks)
    for i, notes in by_track.items():
        combined = sorted([*tracks[i].notes, *notes], key=lambda n: (n.start, n.pitch))
        result[i] = replace(tracks[i], notes=combined)
    return result


def _audible_string_gap(wave, note, sounding):
    """在 16 kHz 伴奏里检查空缺帧。基音与两条泛音必须同时突出且靠近目标音高。"""
    import numpy as np

    times = np.arange(note.start + .04, note.end - .04, .025)
    required = max(5, .12 * len(times))
    free = [t for t in times if not sounding.overlaps(note.pitch, t - .02, t + .02)]
    if len(free) < required:
        return False
    centers = np.rint(np.asarray(free) * 16000).astype(int)
    if centers[0] < 640 or centers[-1] + 640 > len(wave):
        return False
    f0 = 440 * 2 ** ((note.pitch - 69) / 12)
    partials = np.arange(1, 4)
    bins = np.rint(f0 * partials * 2048 / 16000).astype(int)
    if bins[-1] + 4 > 1024:
        return False
    frames = wave[centers[:, None] + np.arange(-640, 640)]
    spectrum = abs(np.fft.rfft(frames * np.hanning(1280), 2048))
    bands = spectrum[:, bins[:, None] + np.arange(-4, 5)]
    peaks = bands.max(axis=2)
    tuned = (abs(bands.argmax(axis=2) - 4) <= 2 * partials).all(axis=1)
    power = (bands ** 2).sum(axis=(1, 2))
    clear = (power > 5) & (power >= .35 * (spectrum ** 2).sum(axis=1))
    return np.count_nonzero(tuned & clear & (peaks.min(axis=1) > .1 * peaks.max(axis=1))) >= required


def restore_string_line(tracks, mix, sketch, load_other):
    """只接回反复漏掉的弦乐组长音，避开速写里另有独奏弦乐的编制。"""
    guides = [t for t in sketch if t.notes and not t.is_drum and not t.default_muted
              and t.program in _SUSTAINED_STRINGS]
    if len(guides) != 1 or guides[0].program < 44:
        return tracks
    guide = guides[0].notes
    targets = [i for i, t in enumerate(tracks) if _string_section(t)]
    if not targets:
        return tracks
    index = max(targets, key=lambda i: len(tracks[i].notes))
    target = tracks[index]
    if len(pair_onsets(target.notes, guide, .08)) < 12:
        return tracks
    # 已暂存的弦乐也占位。钢琴或吉他可以同起，须有一段总谱未覆盖的持续音。
    strings = PitchTimeline(n for t in tracks if not t.is_drum and 40 <= t.program < 56 for n in t.notes)
    matched = (guide[i] for i in pair_onsets(guide, mix, .08))
    candidates = [n for n in matched if 48 <= n.pitch <= 94 and n.end - n.start >= .30
                  and not strings.overlaps(n.pitch, n.start - .03, n.end + .03)]
    if len(candidates) < 6:
        return tracks
    sounding = PitchTimeline(n for t in tracks if not t.is_drum and not t.default_muted for n in t.notes)
    wave = load_other()
    ends = {}
    added = []
    for n in sorted(candidates, key=lambda n: (n.start, -n.end)):
        if n.start < ends.get(n.pitch, 0.) or not _audible_string_gap(wave, n, sounding):
            continue
        added.append(replace(n, velocity=recovered_velocity(n, target.program, True, crossing=True)))
        ends[n.pitch] = n.end + .025
    if len(added) < 6 or len({n.pitch for n in added}) < 3:
        return tracks
    result = list(tracks)
    result[index] = replace(target, notes=sorted(target.notes + added, key=lambda n: (n.start, n.pitch)))
    return result


def _keyboard_support(phrase, evidence, acoustic):
    """同时统计命中音符和独立起奏，避免长跑句中的和弦重复稀释证据。"""
    matched = [has_onset(evidence, n, .08) for n in phrase]
    hits = sum(matched)
    if hits < .2 * len(phrase):
        return 0
    if not acoustic or hits >= .25 * len(phrase):
        return hits
    # 仅对长句增加第二种判据，同一和弦不论命中几个音都只算一次。
    attacks = []
    start = float("-inf")
    for note, supported in zip(phrase, matched):
        if note.start - start > .05:
            start = note.start
            attacks.append(supported)
        elif supported:
            attacks[-1] = True
    return hits if len(attacks) >= 32 and sum(attacks) >= .25 * len(attacks) else 0


def _octave_run(phrase, keys, own):
    """高声部跑句可能与钢琴伴奏错拍。速写须反复给出八度加倍，且不支持原音色。"""
    if any(has_onset(own, n, .08) or n.end - n.start > .25 for n in phrase):
        return False
    direct = {i for i, n in enumerate(phrase) if has_onset(keys, n, .08)}
    upper = {i for i, n in enumerate(phrase) if has_onset(keys, replace(n, pitch=n.pitch + 12), .08)}
    return (len(direct) >= .4 * len(phrase) and len(direct | upper) >= .8 * len(phrase)
            and len(direct & upper) >= max(2, .2 * len(phrase)))


def _keyboard_phrases(tracks, load_guide):
    piano = [t for t in tracks if t.program == 0 and not t.is_drum and not t.default_muted and t.notes]
    if len(piano) != 1:
        return tracks
    keys = PitchTimeline(piano[0].notes)
    attacks = sorted(n.start for n in piano[0].notes)

    def matches_attack(note):
        i = bisect_left(attacks, note.start - .08)
        return i < len(attacks) and attacks[i] <= note.start + .08

    evidence = None
    source_onsets = {}
    result = []
    runs = []
    for track in tracks:
        # 吉他专轨的扫弦常和钢琴合拍，只复核从其他分轨恢复的吉他补音。
        octave = track.role == "recovered" and track.program in (52, 73)
        acoustic = octave or track.program in (46, 60) or (track.program == 24 and track.role == "recovered")
        if ((not acoustic and track.program not in (80, 89)) or track.is_drum or track.default_muted
                or track.role in ("vocals", "lead_vocals", "backing_vocals")
                or track.control_changes or track.pitch_bends):
            result.append(track)
            continue
        kept, moved = [], []
        for phrase in separate_phrases(track.notes, gap=.5):
            # 节奏对齐只决定是否值得复核，整句换轨还须速写键盘声部提供同音起奏。
            if len(phrase) < 8 or (not octave and sum(map(matches_attack, phrase)) < .9 * len(phrase)):
                kept.extend(phrase)
                continue
            if acoustic:
                # 避免把同一拍上的密集齐奏、缓慢长音当成键盘跑句。
                duration = max(n.end for n in phrase) - phrase[0].start
                attacks_apart = sum(b.start - a.start > .05 for a, b in zip(phrase, phrase[1:]))
                if attacks_apart < 5 or len(phrase) < 4 * duration:
                    kept.extend(phrase)
                    continue
            if evidence is None:
                evidence = index_onsets((n.pitch, n.start) for t in load_guide()
                                        if t.program in (0, 4) and not t.is_drum and not t.default_muted
                                        for n in t.notes)
            own = {}
            if acoustic:
                if track.program not in source_onsets:
                    source_onsets[track.program] = index_onsets(
                        (n.pitch, n.start) for t in load_guide()
                        if t.program == track.program and not t.is_drum and not t.default_muted
                        for n in t.notes
                    )
                own = source_onsets[track.program]
            if octave:
                supported = _octave_run(phrase, evidence, own)
            else:
                hits = _keyboard_support(phrase, evidence, acoustic)
                supported = hits > 0 and hits >= 3 * sum(has_onset(own, n, .08) for n in phrase)
            if not supported:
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
        if octave:
            runs.append(replace(track, name="钢琴副声部 · 八度跑句", program=0, notes=moved))
        else:
            result.append(replace(track, name=f"钢琴副声部 · {track.name}", program=0, notes=moved))
    if runs:
        # 换窗切开的补音接到同一轨，存在并行演奏时保留独立通道。
        runs.sort(key=lambda t: t.notes[0].start)
        if all(max(n.end for n in a.notes) <= b.notes[0].start for a, b in zip(runs, runs[1:])):
            result.append(replace(runs[0], notes=[n for t in runs for n in t.notes]))
        else:
            result.extend(runs)
    return result


def _octave_pickup(phrase, evidence, winds):
    """速写持续给出八度加倍时，检查手风琴乐句首音是否落入管乐轨。"""
    def doubled(n):
        return has_onset(evidence, n, .08) and has_onset(evidence, replace(n, pitch=n.pitch + 12), .08)

    def connected(a, b):
        return abs(a.end - b.start) < .12 and 0 < abs(a.pitch - b.pitch) <= 5

    if not all(doubled(n) for n in phrase) or not all(connected(a, b) for a, b in zip(phrase, phrase[1:])):
        return None
    first = phrase[0]
    candidates = [n for n in winds if .12 <= n.end - n.start < .65 and connected(n, first) and doubled(n)]
    return candidates[0] if len(candidates) == 1 else None


def _accordion_phrases(tracks, load_guide):
    """仅复核从伴奏找回的风琴补音，不动独立风琴轨或已存在的手风琴。"""
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    sources = [t for t in active if t.program == 16]
    if len(sources) != 1 or any(t.program == 21 for t in active):
        return tracks
    source = sources[0]
    if source.role != "recovered" or source.control_changes or source.pitch_bends:
        return tracks
    guide = [t for t in load_guide() if not t.is_drum and not t.default_muted and t.notes]
    if any(16 <= t.program <= 20 for t in guide):
        return tracks
    events = [n for t in guide if t.program == 21 for n in t.notes]
    if not events:
        return tracks
    evidence = index_onsets((n.pitch, n.start) for n in events)
    times = sorted(n.start for n in events)
    winds = [n for t in active if t.program == 60 and t.role == "wind"
             and not t.control_changes and not t.pitch_bends for n in t.notes]
    brass = index_onsets((n.pitch, n.start) for t in guide if 56 <= t.program <= 63 for n in t.notes)
    occupied = PitchTimeline(source.notes)
    anchors = []
    for phrase in separate_phrases(source.notes, gap=.5):
        if len(phrase) == 3 and winds:
            pickup = _octave_pickup(phrase, evidence, winds)
            if (pickup and not has_onset(brass, pickup, .08)
                    and not occupied.overlaps(pickup.pitch, pickup.start, pickup.end)):
                phrase = [pickup, *phrase]
        if len(phrase) < 4:
            continue
        # 速写声部过密时，零散补音也容易碰巧命中。
        end = max(n.end for n in phrase)
        count = bisect_left(times, end - .08) - bisect_left(times, phrase[0].start - .08)
        if count <= 3 * len(phrase) and sum(has_onset(evidence, n, .08) for n in phrase) >= .8 * len(phrase):
            anchors.extend(phrase)
    if not anchors:
        return tracks

    # 仅找回同一和弦被分到弦乐的短音，要求同起同落且速写确认该音高。
    anchors.sort(key=lambda n: n.start)
    starts = [n.start for n in anchors]
    moved = list(anchors)
    occupied = PitchTimeline(anchors)
    ends = {}
    strings = (n for t in active if t.program == 48 and t.role == "strings"
               and not t.control_changes and not t.pitch_bends for n in t.notes)
    for n in sorted(strings, key=lambda k: k.start):
        if n.end - n.start >= .5 or not has_onset(evidence, n, .08):
            continue
        i = bisect_left(starts, n.start - .05)
        if bisect_right(starts, n.start + .05) != i + 1:
            continue
        anchor = anchors[i]
        if (0 < abs(n.pitch - anchor.pitch) <= 7 and abs(n.end - anchor.end) < .08
                and not occupied.overlaps(n.pitch, n.start, n.end) and ends.get(n.pitch, 0) <= n.start):
            moved.append(n)
            ends[n.pitch] = n.end
    ids = set(map(id, moved))
    result = []
    for t in tracks:
        left = [n for n in t.notes if id(n) not in ids]
        if len(left) == len(t.notes):
            result.append(t)
        elif left:
            result.append(replace(t, notes=left))
    result.append(replace(source, name="补音 · 手风琴", program=21,
                          notes=sorted(moved, key=lambda n: (n.start, n.pitch))))
    return result


def _acoustic_bass(tracks, mix, load_guide, palette):
    """整条低音线得到速写和原声互证时选回低音提琴，保留分轨演奏。"""
    if palette.mode != "auto" or not mix:
        return tracks
    parts = [t for t in tracks if t.role == "bass" and t.notes and not t.is_drum]
    if len(parts) != 1:
        return tracks
    bass = parts[0]
    if (bass.program != 33 or bass.default_muted or bass.pitch_bends or bass.control_changes
            or len(bass.notes) < 32 or min(n.pitch for n in bass.notes) < 28):
        return tracks
    guide = [t for t in load_guide() if t.notes and not t.is_drum and not t.default_muted]
    lines = [t for t in guide if 32 <= t.program < 40]
    if len(lines) != 1 or lines[0].program != 32:
        return tracks
    line = lines[0]
    backing = index_onsets((n.pitch, n.start) for t in guide if t is not line for n in t.notes)
    raw = pair_onsets(bass.notes, mix, .08)
    pairs = pair_onsets(bass.notes, line.notes, .08)
    confirmed = [n for i, n in pairs.items() if i in raw and not has_onset(backing, n, .08)]
    # 双向覆盖，防止分离只留下长乐段中的几音，或只在一段间奏换了乐器。
    if (len(confirmed) * 3 < 2 * max(len(bass.notes), len(line.notes))
            or len({int(n.start // 5) for n in confirmed}) < 4):
        return tracks
    return [replace(t, program=32, name=GM_NAMES[32]) if t is bass else t for t in tracks]


def fuse_score(tracks, mix, load_guide, palette, log=None):
    """共用一次延迟加载的速写结果，不读取参考谱。"""
    guide = cache(load_guide)
    revised = _acoustic_bass(tracks, mix, guide, palette)
    if log and revised is not tracks:
        log("    [贝斯] 整曲速写与低音分轨一致，使用原声低音提琴音色")
    tracks = revised
    revised = restore_wind_solo(tracks, mix, guide, palette)
    if log and revised is not tracks:
        added = sum(len(t.notes) for t in revised) - sum(len(t.notes) for t in tracks)
        log(f"    [管乐] 将分窗拆开的独奏归回{revised[-1].name}，共 {len(revised[-1].notes)} 个音，补回 {added} 个")
    tracks = revised
    revised = restore_ensemble_sax(tracks, mix, guide, palette)
    if log and revised is not tracks:
        log(f"    [管乐] 从合奏中接回中音萨克斯独奏，共 {len(revised[-1].notes)} 个音")
    tracks = revised
    revised = split_missing_guitar(tracks, guide, palette)
    if log and revised is not tracks:
        log(f"    [吉他] 从钢琴专轨分回 {len(revised[-1].notes)} 个吉他音")
    tracks = revised
    if palette.target(21) == 21:
        revised = _accordion_phrases(tracks, guide)
        if log and revised is not tracks:
            log(f"    [手风琴] 按整句归回 {len(revised[-1].notes)} 个音")
        tracks = revised
    revised = restore_pad_phrases(tracks, guide, palette)
    if log and revised is not tracks:
        log("    [联合转谱] 按整句将铺底补音归回对应声部")
    tracks = revised
    if palette.target(48) == 48:
        extended = _recover_strings(tracks, mix, guide)
        if log and extended is not tracks:
            log(f"    [弦乐] 原声与速写共同确认，整理 {len(extended[-1].notes)} 个持续音")
        tracks = extended
    if palette.target(0) == 0:
        result = _keyboard_phrases(tracks, guide)
        result = restore_keyboard_track(result, mix, guide, palette)
        if log:
            count = sum(len(t.notes) for t in result if t.name.startswith("钢琴副声部 · "))
            if count:
                log(f"    [钢琴] 速写与分轨节奏互证，副声部归入 {count} 音")
        revised = restore_exposed_keyboard(result, mix, guide, palette)
        if log and revised is not result:
            log(f"    [电钢琴] 接回分到不同吉他音色的乐句，共 {len(revised[-1].notes)} 个音")
        result = revised
        tracks = recover_keyboard(result, mix, guide, palette)
        if log and tracks is not result:
            count = sum(len(t.notes) for t in tracks) - sum(len(t.notes) for t in result)
            log(f"    [钢琴] 按原声与速写补回 {count} 个缺失的键盘音")
    return tracks
