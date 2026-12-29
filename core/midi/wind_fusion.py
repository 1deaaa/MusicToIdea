"""联合转谱中复核被分窗拆成多种音色的管乐独奏与铜管伴奏。"""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import accumulate, groupby
from statistics import median

from .accompaniment import pair_onsets, protect_spacing
from .instrumentation import GM_NAMES
from .postprocess import separate_phrases
from .recovery import PitchTimeline, has_onset, index_onsets, recovered_velocity
from .schema import CanonicalTrack


def _single_line(notes):
    """允许连奏的轻微交叠，排除和弦与独立声部。"""
    end = 0.
    overlaps = 0
    for n in notes:
        overlaps += n.start < end - .08
        end = max(end, n.end)
    return overlaps <= .03 * len(notes)


def _woodwind_phrase(phrase, matches, raw):
    """保留旋律中的漏检音，但不把同时发声、缺少速写支持的和弦声部带走。"""
    hits = [n for n in phrase if id(n) in matches]
    if len(hits) < max(3, .65 * len(phrase)) or len({n.pitch for n in hits}) < 3:
        return []
    if sum(has_onset(raw, matches[id(n)], .08) for n in hits) < .6 * len(hits):
        return []
    return _line_with_gaps(phrase, matches, hits)


def _line_with_gaps(phrase, matches, hits):
    """已确认的单线占用发声区间，空隙中的短音保留原有衔接。"""
    starts = [n.start for n in hits]
    ends = list(accumulate((n.end for n in hits), max))
    selected = []
    for note in phrase:
        i = bisect_left(starts, note.end - .08)
        if id(note) in matches or not i or ends[i - 1] <= note.start + .08:
            selected.append(note)
    return selected


def _merge_woodwind(tracks, moved, program, additions=(), *, target=None):
    """只在同键重奏的起止仍可完整导出时换轨。"""
    line = sorted([*moved, *additions], key=lambda n: n.start)
    ends = {}
    for n in line:
        if ends.get(n.pitch, 0.) > n.start:
            return tracks
        ends[n.pitch] = n.end

    ids = set(map(id, moved))
    result = []
    source = None
    for track in tracks:
        kept = [n for n in track.notes if id(n) not in ids]
        if len(kept) == len(track.notes):
            result.append(track)
        else:
            if source is None or track.program == program:
                source = track
            if kept:
                result.append(replace(track, notes=kept))
    if target is None:
        target = replace(source, name=GM_NAMES[program], program=program, role="other")
    result.append(replace(target, notes=line))
    return result


def _fragmented_solo(tracks, original, parts, wind, matches, raw):
    """专轨同度齐奏可能掩盖独奏的中间几音，只从合谱前的同一条单线中找回。"""
    if not original:
        return tracks
    groups = defaultdict(list)
    for track in parts:
        groups[track.program].extend(track.notes)
    supported = {p for p, notes in groups.items()
                 if sum(id(n) in matches for n in notes) >= .65 * len(notes)}
    if len(supported) < 3 or len(matches) < .7 * sum(map(len, groups.values())):
        return tracks
    # 原有的同族木管可能只剩少量补音。沿用这个音色，不为零散补音另开独奏。
    program = wind.program
    if sum(64 <= p < 80 for p in groups) > 1:
        return tracks
    for p in groups:
        if 64 <= p < 80:
            if p // 8 != wind.program // 8:
                return tracks
            program = p
            supported.add(p)
    sources = [t for t in original if t.role == "other" and t.program in supported
               and not t.is_drum and not t.default_muted]
    if len({t.program for t in sources}) < 3 or any(t.control_changes or t.pitch_bends for t in sources):
        return tracks
    before = sorted((n for t in sources for n in t.notes), key=lambda n: n.start)
    moved = [n for p, group in groups.items() if p in supported for n in group]
    if not _single_line(before) or sum(id(n) in matches for n in moved) < .5 * len(before):
        return tracks
    known = index_onsets((n.pitch, n.start) for n in moved)
    backing = index_onsets((n.pitch, n.start) for t in tracks
                           if t.role in ("guitar", "bass", "piano") and not t.default_muted
                           and not t.is_drum for n in t.notes)
    pitches = [n.pitch for n in moved if id(n) in matches]
    low, high = min(pitches), max(pitches)
    additions = [replace(n, velocity=recovered_velocity(n, program, True)) for n in before
                 if low <= n.pitch <= high and not has_onset(known, n, .12) and has_onset(raw, n, .08)
                 and has_onset(backing, n, .08)]
    if not _single_line(sorted(moved + additions, key=lambda n: n.start)):
        return tracks
    return _merge_woodwind(tracks, moved, program, additions)


def _choir_line(tracks, parts, wind, matches, backing):
    """合唱轨内有一条独立木管时，仅在局部音域内连接短暂漏检，保留速写支持的伴奏。"""
    choir = [n for t in parts if t.program == 52 and t.role == "other" for n in t.notes]
    if sum(id(n) in matches for n in choir) < max(12, .25 * len(choir)):
        return tracks
    moved = []
    for t in parts:
        if t.role != "other":
            continue
        if t.program == wind.program:
            moved.extend(t.notes)
            continue
        hits = sorted((n for n in t.notes if id(n) in matches), key=lambda n: n.start)
        if t.program != 52 and len(hits) < max(4, .75 * len(t.notes)):
            continue
        times = [n.start for n in hits]
        for n in t.notes:
            if id(n) in matches:
                moved.append(n)
            elif not has_onset(backing, n, .12):
                lo = bisect_left(times, n.start - .8)
                hi = bisect_right(times, n.start + .8)
                if any(abs(n.pitch - m.pitch) <= 5 for m in hits[lo:hi]):
                    moved.append(n)
    return _merge_woodwind(tracks, moved, wind.program)


def _whole_phrases(tracks, active, wind, matches, raw, palette, choir):
    targets = [t for t in active if 64 <= t.program < 80]
    if len(targets) > 1:
        return tracks
    target = targets[0] if targets else None
    program = wind.program
    if target:
        if (target.role != "other" or target.control_changes or target.pitch_bends
                or target.program // 8 != wind.program // 8):
            return tracks
        # MuScriptor 的高音和中音萨克斯共用一个组，只有该组允许按速写细分。
        if not (target.program == 64 and target.name == "soprano and alto sax" and program == 65):
            program = target.program
    if palette.target(program) != program or len(matches) < max(20, .4 * len(wind.notes)):
        return tracks
    if target and sum(id(n) in matches for n in target.notes) < max(3, .4 * len(target.notes)):
        return tracks
    moved = []
    sources = set()
    for track in active:
        if track is target or track.role != "other" or track.pitch_bends or track.control_changes:
            continue
        for phrase in separate_phrases(track.notes, gap=.75):
            selected = _woodwind_phrase(phrase, matches, raw)
            if track.program == 52 and choir:
                selected = [n for n in selected if not has_onset(choir, n, .12)]
            if selected:
                sources.add(track.program)
                moved.extend(selected)
    if len(sources) + len(targets) < 2 or sum(id(n) in matches for n in moved) < 12:
        return tracks

    if target:
        moved.extend(target.notes)
    return _merge_woodwind(tracks, moved, program)


def _woodwind_guide(sketch):
    guide = [t for t in sketch if t.notes and not t.is_drum and not t.default_muted]
    winds = [t for t in guide if 56 <= t.program < 80]
    if len(winds) != 1 or winds[0].program < 64:
        return None, {}
    wind = winds[0]
    backing = index_onsets((n.pitch, n.start) for t in guide if t is not wind for n in t.notes)
    return wind, backing


def _fragmented_sax(tracks, active, wind, backing, raw):
    """吉他等伴奏仍在演奏时，单独核对反复在分窗边界换色的萨克斯独奏。"""
    if not 64 <= wind.program <= 67 or not _single_line(sorted(wind.notes, key=lambda n: n.start)):
        return tracks
    parts = [t for t in active if 56 <= t.program < 80 and t.role in ("other", "recovered")]
    if len({t.program for t in parts}) < 2 or any(t.control_changes or t.pitch_bends for t in parts):
        return tracks
    notes = [n for t in parts for n in t.notes]
    pairs = pair_onsets(notes, wind.notes, .1)
    # 原声只确认音高与起音。排除速写中也由伴奏演奏的音和越过独奏的长音。
    confirmed = {id(notes[i]) for i, guide in pairs.items()
                 if not has_onset(backing, guide, .08) and has_onset(raw, guide, .08)
                 and notes[i].end <= guide.end + .2}
    if len(confirmed) < max(24, .7 * len(wind.notes)):
        return tracks
    by_program = defaultdict(list)
    for t in parts:
        by_program[t.program].extend(t.notes)
    # 同一音色的补音和原轨一起看，避免短暂漏检时又跳回原来的音色。
    moved = []
    for program, group in by_program.items():
        for phrase in separate_phrases(group, gap=1.):
            hits = [n for n in phrase if id(n) in confirmed]
            if len(hits) >= max(3, .6 * len(phrase)):
                hits = _line_with_gaps(phrase, confirmed, hits)
            moved.extend((n, program) for n in hits)
    moved.sort(key=lambda item: item[0].start)
    line = [n for n, _ in moved]
    if not _single_line(line):
        return tracks
    seams = set()
    for (a, p), (b, q) in zip(moved, moved[1:]):
        boundary = 5 * round(b.start / 5)
        if p != q and boundary > 0 and b.start - a.end < 1.4 and abs(b.start - boundary) <= .35:
            seams.add(boundary)
    if len(seams) < 2:
        return tracks
    return _merge_woodwind(tracks, line, wind.program)


def _wind_neighbors(tracks, wind, backing, mix, additions, occupied):
    """新补乐句与已有伴奏交接时，带回附近有独立起音的同一声部。"""
    # 合唱和其他管乐的归并留给独立的乐句复核，不能凭相邻的补音夺走人声。
    donors = [n for t in tracks if t.role == "other" and not t.default_muted and not t.is_drum
              and not t.control_changes and not t.pitch_bends and not 52 <= t.program < 80
              for n in t.notes]
    starts = [n.start for n in additions]
    raw = index_onsets((n.pitch, n.start) for n in mix)
    moved = []
    for i in pair_onsets(donors, wind.notes, .08):
        n = donors[i]
        if (has_onset(backing, n, .1) or not has_onset(raw, n, .06)
                or occupied.overlaps(n.pitch, n.start, n.end)):
            continue
        lo = bisect_left(starts, n.start - 1.)
        hi = bisect_right(starts, n.start + 1.)
        if any(abs(a.start - n.start) > .07 and abs(a.pitch - n.pitch) <= 5 for a in additions[lo:hi]):
            moved.append(n)
    timeline = PitchTimeline(moved)
    return [n for n in moved if timeline.single_voice(n.pitch, n.start)]


def restore_brass_chords(tracks, original, sketch, held):
    """仅当孤立的键盘短句逐音对应速写铜管时，归回原有分轨。"""
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    keys = [t for t in active if t.program < 8]
    if len(keys) != 1 or any(t.role == "piano" for t in active):
        return tracks
    source = keys[0]
    notes = source.notes
    if (source.role != "other" or source.pitch_bends or source.control_changes
            or len(notes) < 8 or max(n.end for n in notes) - min(n.start for n in notes) > 10
            or any(h["source"] == source.name and h["program"] == source.program for h in held)):
        return tracks

    brass = defaultdict(list)
    for t in sketch:
        if t.is_drum or t.default_muted or not t.notes:
            continue
        if t.program < 8:
            return tracks
        if 56 <= t.program <= 63:
            brass[t.program].extend(t.notes)

    # 同一个音被两种铜管同时认领时，无法区分齐奏与误判，整句保持原样。
    assigned = {}
    releases = 0
    for program, guide in brass.items():
        for i, match in pair_onsets(notes, guide, .08).items():
            if i in assigned:
                return tracks
            assigned[i] = program
            releases += abs(notes[i].end - match.end) <= .12
    if len(assigned) != len(notes) or releases < .7 * len(notes):
        return tracks

    existing = PitchTimeline(n for t in active if 56 <= t.program <= 63 for n in t.notes)
    if any(existing.overlaps(n.pitch, n.start, n.end) for n in notes):
        return tracks

    # 只并入分轨原有的主轨，避免补音轨和待复核轨改变归属或力度。
    originals = {(t.name, t.program) for t in original if t.role == "other" and not t.is_drum}
    updated = {}
    for program in set(assigned.values()):
        targets = [t for t in active if t.program == program and t.role == "other"
                   and (t.name, program) in originals]
        if len(targets) != 1 or targets[0].control_changes or targets[0].pitch_bends:
            return tracks
        target = targets[0]
        anchors = pair_onsets(target.notes, brass[program], .08)
        if len(anchors) < 8:
            return tracks
        group = [n for i, n in enumerate(notes) if assigned[i] == program]
        scale = median(target.notes[i].velocity for i in anchors) / max(1, median(n.velocity for n in group))
        moved = [replace(n, velocity=max(1, min(127, round(n.velocity * scale)))) for n in group]
        updated[id(target)] = replace(target, notes=sorted(target.notes + moved, key=lambda n: n.start))
    return [updated.get(id(t), t) for t in tracks if t is not source]


def complete_brass(tracks, mix, sketch, palette):
    """在单一铜管声部已确认的乐句内接回短奏，允许和其他乐器同度齐奏。"""
    if not mix or palette.mode != "auto":
        return tracks

    def parts(rows):
        return [t for t in rows if not t.is_drum and 56 <= t.program <= 63 and t.notes]

    voices, guides = parts(tracks), parts(sketch)
    targets = [v for v in voices if v.role == "other"]
    if len(targets) != 1 or len(guides) != 1:
        return tracks
    target, guide = targets[0], guides[0]
    if any(t.program != target.program or t.role not in ("other", "recovered") for t in voices):
        return tracks
    if any(t.default_muted or t.control_changes or t.pitch_bends for t in [*voices, guide]):
        return tracks

    existing = [n for t in voices for n in t.notes]
    # 锚点只取原有铜管。混音检测能确认起音，不能单独证明配器。
    anchors = pair_onsets(guide.notes, existing, .06)
    if len(anchors) < max(8, .5 * min(len(existing), len(guide.notes))):
        return tracks
    matched = list(anchors.values())
    if len({n.pitch for n in matched}) < 3:
        return tracks
    times = sorted(n.start for n in matched)
    active = PitchTimeline(existing)
    raw = index_onsets((n.pitch, n.start) for n in mix)
    # 速写往往比合谱更响。用两版共有音的力度对齐，补入声部略退后。
    gain = median(n.velocity for n in matched) / max(1, median(guide.notes[i].velocity for i in anchors))
    additions = []
    ends = {}
    for i, n in sorted(enumerate(guide.notes), key=lambda item: item[1].start):
        # 持续音可能来自同时进入的铺底声部，仅凭起音无法确认整段归属。
        if i in anchors or not .06 <= n.end - n.start <= .5 or not has_onset(raw, n, .06):
            continue
        if active.overlaps(n.pitch, n.start - .04, n.end + .04) or n.start < ends.get(n.pitch, -1):
            continue
        # 限于有多次印证的局部乐句，补入音不参与下一次投票。
        left = bisect_left(times, n.start - 4)
        right = bisect_right(times, n.start + 4)
        if right - left < 3:
            continue
        additions.append(replace(n, velocity=max(1, min(85, round(n.velocity * gain * .85)))))
        ends[n.pitch] = n.end
    if not additions:
        return tracks
    updated = replace(target, notes=sorted(target.notes + additions, key=lambda n: (n.start, n.pitch)))
    return [updated if t is target else t for t in tracks]


def recover_missing_woodwinds(tracks, mix, sketch, palette):
    """只补整部缺失或仅余零星音符的木管。在暂存前查重，避免恢复已有音。"""
    if not mix or palette.mode != "auto":
        return tracks
    wind, backing = _woodwind_guide(sketch)
    if wind is None:
        return tracks
    parts = [t for t in tracks if not t.is_drum and 64 <= t.program < 80]
    if len(parts) > 1:
        return tracks
    target = parts[0] if parts else None
    if target and (target.program != wind.program or target.default_muted or target.role != "other"
                   or target.control_changes or target.pitch_bends or len(target.notes) > .2 * len(wind.notes)):
        return tracks

    existing = [n for t in tracks if not t.is_drum for n in t.notes]
    known = index_onsets((n.pitch, n.start) for n in existing)
    sounding = PitchTimeline(existing)
    occupied = PitchTimeline(target.notes if target else ())
    matches = pair_onsets(wind.notes, mix, .05)
    evidence = {id(wind.notes[i]): m for i, m in matches.items()}
    additions = []
    for phrase in separate_phrases(wind.notes):
        # 原声只确认音高与起点，归属依赖速写。排除伴奏齐奏及已有声部的同度起音。
        supported = [n for n in phrase if id(n) in evidence and not has_onset(backing, n, .08)]
        if len(supported) < .75 * len(phrase):
            continue
        line = [n for n in supported if n.end - n.start >= .06 and not has_onset(known, n, .1)
                and not occupied.overlaps(n.pitch, n.start, n.end)]
        if (len(line) < 16 or line[-1].start - line[0].start < 4
                or len({n.pitch for n in line}) < 3):
            continue
        strong = {id(n) for n in line if evidence[id(n)].confidence >= .5}
        if len(strong) < .4 * len(line):
            continue
        previous = {}
        for n in line:
            last = previous.get(n.pitch)
            if last:
                if n.start - last.start < .08:
                    continue
                last.end = min(last.end, n.start - .005)
            velocity = recovered_velocity(n, wind.program, id(n) in strong, sounding.crosses(n.pitch, n.start))
            note = replace(n, velocity=velocity)
            additions.append(note)
            previous[n.pitch] = note

    if not additions:
        return tracks
    if target is None:
        target = CanonicalTrack(f"补音 · {GM_NAMES[wind.program]}", program=wind.program,
                                role="recovered", source_engine="consensus")
    occupied = PitchTimeline(target.notes + additions)
    moved = _wind_neighbors(tracks, wind, backing, mix, additions, occupied)
    return _merge_woodwind(tracks, [*target.notes, *moved], wind.program, additions, target=target)


def restore_woodwind_phrases(tracks, mix, sketch, palette, *, original=()):
    """在校时完成后接回分散到不同伴奏轨的木管乐句，不再改动演奏时间。"""
    if not mix or palette.mode == "exact":
        return tracks
    wind, backing = _woodwind_guide(sketch)
    if wind is None:
        return tracks
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    notes = [n for t in active for n in t.notes]
    pairs = pair_onsets(notes, wind.notes, .12)
    matches = {id(notes[i]): m for i, m in pairs.items() if not has_onset(backing, m, .07)}
    raw = index_onsets((n.pitch, n.start) for n in mix)
    choir = index_onsets((n.pitch, n.start) for t in sketch if 52 <= t.program <= 54
                         and not t.is_drum and not t.default_muted for n in t.notes)
    revised = _whole_phrases(tracks, active, wind, matches, raw, palette, choir)
    if revised is not tracks or palette.target(wind.program) != wind.program:
        return revised
    if palette.mode == "auto":
        revised = _fragmented_sax(tracks, active, wind, backing, raw)
        if revised is not tracks:
            return revised

    parts = [t for t in active if t.role == "other" or
             (t.role == "recovered" and t.source_engine == "consensus")]
    if any(t.control_changes or t.pitch_bends for t in parts):
        return tracks
    part_ids = set(map(id, parts))
    if any(64 <= t.program < 80 and (id(t) not in part_ids or palette.target(t.program) != t.program)
           for t in active):
        return tracks
    confirmed = {id(n) for t in parts for n in t.notes if id(n) in matches
                 and has_onset(raw, matches[id(n)], .08) and not has_onset(choir, n, .12)}
    if len(confirmed) < max(20, .3 * len(wind.notes)):
        return tracks
    if not choir:
        restored = _fragmented_solo(tracks, original, parts, wind, confirmed, raw)
        if restored is not tracks:
            return restored
    return _choir_line(tracks, parts, wind, confirmed, backing)


def _phrase_shift(notes, pairs, raw):
    """以原声和速写共同确认的起音为锚点，给出整句的候选起音。"""
    times = [n.start for n in notes]
    starts = times.copy()
    anchors = {i: m.start - times[i] for i, m in pairs.items() if has_onset(raw, m, .06)}
    # 休止两侧的乐句可能有不同偏移，不跨休止借用锚点。
    breaks = [0]
    breaks.extend(i for i in range(1, len(notes)) if times[i] - notes[i - 1].end > .6)
    breaks.append(len(notes))
    phrase = 0
    for i, note in enumerate(notes):
        if i == breaks[phrase + 1]:
            phrase += 1
        if i == breaks[phrase] or has_onset(raw, note, .04):
            continue
        # 大幅度校时要求更紧的原声吻合，否则由同句多个锚点复核。
        if i in anchors and (abs(anchors[i]) <= .15 or has_onset(raw, pairs[i], .04)):
            starts[i] = pairs[i].start
            continue
        if i not in anchors and has_onset(raw, note, .08):
            continue
        left = bisect_left(times, note.start - 2.5, lo=breaks[phrase])
        right = bisect_right(times, note.start + 2.5, hi=breaks[phrase + 1])
        local = [j for j in range(left, right) if j != i and j in anchors]
        if len(local) < 3:
            continue
        shift = median(anchors[j] for j in local)
        agreed = [j for j in local if abs(anchors[j] - shift) <= .06]
        if abs(shift) < .04 or len(agreed) < max(3, .6 * len(local)):
            continue
        if i in pairs:
            delta = pairs[i].start - note.start
            if delta * shift > 0 and abs(delta - shift) <= .08:
                starts[i] = pairs[i].start
        elif agreed[0] < i < agreed[-1]:
            # 速写漏音时只在已确认的起音之间内插，避免把推测扩展到句末。
            starts[i] += shift

    return protect_spacing(times, starts, anchors)


def _align_solo(notes, pairs, raw):
    """连奏保留相邻音的衔接，短奏尽量保留原离键位置和后面的补音空间。"""
    starts = _phrase_shift(notes, pairs, raw)
    output = []
    for i, (note, start) in enumerate(zip(notes, starts)):
        duration = note.end - note.start
        end = note.end + (start - note.start)
        if i + 1 < len(notes):
            gap = notes[i + 1].start - note.end
            if abs(gap) <= .02 and start != note.start:
                # 极短装饰音的原间隙可能超过校时后的起音间距。
                end = starts[i + 1] - min(gap, .5 * (starts[i + 1] - start))
            else:
                if gap > .02 and start > note.start:
                    end = max(note.end, start + .5 * duration)
                end = min(end, starts[i + 1] - min(0., gap))
        output.append(replace(note, start=start, end=end))
    return output


def _fill_solo_gaps(notes, guide, pairs, raw, backing):
    """只在已经确认的独奏内部补缺，原有音符的起止和力度均不改动。"""
    used = {id(n) for n in pairs.values()}
    onsets = index_onsets((n.pitch, n.start) for n in notes)
    starts = [n.start for n in notes]
    sounding_until = list(accumulate((n.end for n in notes), max))
    additions = []
    for candidate in guide:
        if id(candidate) in used or not has_onset(raw, candidate, .05):
            continue
        if has_onset(onsets, candidate, .15) or has_onset(backing, candidate, .05):
            continue
        i = bisect_left(starts, candidate.start)
        if not 0 < i < len(notes) or (i - 1 not in pairs and i not in pairs):
            continue
        left, right = notes[i - 1], notes[i]
        if right.start - left.end > 1. or candidate.start < sounding_until[i - 1]:
            continue
        if additions and additions[-1].start > left.start:
            left = additions[-1]
        if candidate.start < left.end or candidate.start - left.start < .08:
            continue
        end = min(candidate.end, right.start)
        if end - candidate.start < .08:
            continue
        # 按邻音限制速写力度，避免单颗补音突兀地跳到前景。
        velocity = min(candidate.velocity, max(left.velocity, right.velocity))
        additions.append(replace(candidate, end=end, velocity=velocity))
    return sorted(notes + additions, key=lambda n: n.start)


def restore_wind_solo(tracks, mix, load_guide, palette):
    """伴奏以外只有一条独奏，且多次在五秒窗缝换色时才归并。"""
    if not mix or palette.mode == "exact":
        return tracks
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    parts = [t for t in active if t.role not in ("piano", "bass")]
    if len(parts) < 2 or any(t.role not in ("other", "synth_misc") or t.pitch_bends
                             or t.control_changes or t.program < 8 for t in parts):
        return tracks
    line = sorted(((n, t.program) for t in parts for n in t.notes), key=lambda x: x[0].start)
    notes = [n for n, _ in line]
    if len(notes) < 48 or not _single_line(notes):
        return tracks
    changes = [b.start for (a, p), (b, q) in zip(line, line[1:]) if p != q and b.start - a.end < 1.4]
    if len(changes) < 4 or sum(abs(t - 5 * round(t / 5)) <= .35 for t in changes) < .8 * len(changes):
        return tracks
    sketch = [t for t in load_guide() if t.notes and not t.is_drum and not t.default_muted]
    leads = [t for t in sketch if not (t.program < 8 or 32 <= t.program < 40)]
    if len(leads) != 1 or not 56 <= leads[0].program < 80:
        return tracks
    program = leads[0].program
    if palette.target(program) != program:
        return tracks
    guide = sorted(leads[0].notes, key=lambda n: n.start)
    if not _single_line(guide):
        return tracks
    pairs = pair_onsets(notes, guide, .23)
    if len(pairs) < .7 * max(len(notes), len(guide)):
        return tracks
    raw = index_onsets((n.pitch, n.start) for n in mix)
    if sum(has_onset(raw, n, .08) for n in guide) < .6 * len(guide):
        return tracks
    # 每个被替换的音色都要与同一独奏相符，排除另有短句答奏的曲目。
    matched = {id(notes[i]) for i in pairs}
    if any(sum(id(n) in matched for n in t.notes) < .6 * len(t.notes) for t in parts):
        return tracks
    aligned = _align_solo(notes, pairs, raw)
    backing = index_onsets((n.pitch, n.start) for t in sketch if t is not leads[0] for n in t.notes)
    aligned = _fill_solo_gaps(aligned, guide, pairs, raw, backing)
    # 多轨合成一个 MIDI 通道后，同键重叠会导致提前释放。遇到这种齐奏保留原轨。
    ends = {}
    for n in aligned:
        if ends.get(n.pitch, 0) > n.start:
            return tracks
        ends[n.pitch] = n.end
    solo = replace(parts[0], name=GM_NAMES[program], program=program, notes=aligned)
    removed = {id(t) for t in parts}
    return [t for t in tracks if id(t) not in removed] + [solo]


def _alto_windows(rows, guide, backing, raw):
    """按窗找出接力演奏同一条速写旋律的来源。独奏音区和换色均须跨窗成立。"""
    pairs = pair_onsets([n for _, n in rows], guide, .23)
    votes = defaultdict(Counter)
    confirmed = set()
    for i, match in pairs.items():
        source, n = rows[i]
        if abs(match.start - n.start) <= .12 and not has_onset(backing, n, .1):
            votes[int(n.start // 5)][source] += 1
            confirmed.add(id(n))
    total = Counter(int(n.start // 5) for n in guide)
    winners = {}
    for window, counts in votes.items():
        source, count = counts.most_common(1)[0]
        if count >= max(8, .4 * total[window]) and count > sum(counts.values()) / 2:
            winners[window] = source

    chosen = {}
    for _, run in groupby(enumerate(sorted(winners)), key=lambda item: item[1] - item[0]):
        windows = [k for _, k in run]
        sources = [winners[k] for k in windows]
        if len(windows) < 4 or 64 not in sources or len(set(sources)) < 3:
            continue
        if sum(a != b for a, b in zip(sources, sources[1:])) < 3:
            continue
        section = {k: winners[k] for k in windows}
        verified = [n for source, n in rows if section.get(int(n.start // 5)) == source
                    and id(n) in confirmed and 49 <= n.pitch <= 81]
        # MuScriptor 共用高音和中音萨克斯标签。低于高音常规下限且高于次中音常规上限
        # 的音必须分别多次出现，音区含混时不从声部名称猜乐器。
        if (sum(n.pitch < 56 for n in verified) >= 3 and sum(n.pitch > 76 for n in verified) >= 3
                and sum(has_onset(raw, n, .08) for n in verified) >= .6 * len(verified)):
            chosen.update(section)
    return chosen, confirmed


def _split_sax_line(rows, chosen, solo, sketch, trumpet):
    """连续独奏允许漏检。另有声部单独支持的音留在原轨，小号和弦另行归位。"""
    line = index_onsets((n.pitch, n.start) for n in solo.notes)
    others = index_onsets((n.pitch, n.start) for t in sketch if t is not solo and t.program != 56
                          for n in t.notes)
    calls = [n for t in sketch if t.program == 56 for n in t.notes]
    brass = index_onsets((n.pitch, n.start) for n in calls)
    times = sorted(n.start for n in calls)
    occupied = PitchTimeline(trumpet.notes)
    selected, possible = [], []
    for source, n in rows:
        if chosen.get(int(n.start // 5)) != source:
            continue
        if not has_onset(line, n, .12):
            if not 49 <= n.pitch <= 81 or has_onset(others, n, .08):
                continue
            if has_onset(brass, n, .08) and not occupied.overlaps(n.pitch, n.start, n.end):
                possible.append(n)
        selected.append(n)
    chords = []
    attacks = [n.start for n in possible]
    ends = {}
    for n in possible:
        nearby = possible[bisect_left(attacks, n.start - .05):bisect_right(attacks, n.start + .05)]
        # 速写密集时要求分轨在更窄的起音窗口内也支持完整和弦。
        # 同音重击、八度加倍和挤在一起的半音不能单独证明是小号。
        if bisect_right(times, n.start + .08) - bisect_left(times, n.start - .08) > 4:
            common = {m.pitch for m in nearby if has_onset(brass, m, .035)}
            if n.pitch not in common or len({p % 12 for p in common}) < 3:
                continue
            if any(p + 1 in common for p in common):
                continue
        if n.start >= ends.get(n.pitch, 0.) and any(m.pitch != n.pitch for m in nearby):
            chords.append(n)
            ends[n.pitch] = n.end
    ids = set(map(id, chords))
    return [n for n in selected if id(n) not in ids], chords


def _alto_continuation(parts, guide, start, end, brass):
    """只接回有速写佐证的连续单声部，保护小号和弦和答奏。"""
    moved = []
    for t in parts:
        if t.role != "other" or t.program not in (56, 64) or t.pitch_bends or t.control_changes:
            continue
        src = sorted((n for n in t.notes if start <= n.start < end), key=lambda n: n.start)
        pairs = pair_onsets(src, guide, .09)
        if t.program == 64:
            if (len(pairs) >= max(8, .65 * len(src)) and _single_line(src)
                    and all(49 <= n.pitch <= 81 for n in src)):
                moved.extend(src)
            continue
        starts = [n.start for n in src]
        single = [n for n in src if 49 <= n.pitch <= 81
                  and bisect_right(starts, n.start + .045) - bisect_left(starts, n.start - .045) == 1]
        verified = {id(src[i]) for i in pairs}
        for phrase in separate_phrases(single, gap=.14):
            if (len(phrase) >= 8 and _single_line(phrase)
                    and sum(id(q) in verified for q in phrase) >= .55 * len(phrase)):
                moved.extend(n for n in phrase if not has_onset(brass, n, .08))
    return sorted(moved, key=lambda n: n.start)


def _alto_gaps(tracks, line, guide):
    """不覆盖总谱已有的同键起音，不让新音拖入下一次吹奏。"""
    occupied = PitchTimeline([n for t in tracks if not t.is_drum for n in t.notes])
    starts = [n.start for n in line]
    extra = []
    for n in guide:
        if occupied.gap_end(n) < n.end or n.end - n.start < .05:
            continue
        i = bisect_left(starts, n.start)
        if (i and line[i - 1].end > n.start + .04) or (i < len(line) and starts[i] - n.start < .06):
            continue
        if extra:
            if n.start - extra[-1].start < .06:
                continue
            extra[-1].end = min(extra[-1].end, n.start)
        stop = min(n.end, starts[i]) if i < len(line) else n.end
        extra.append(replace(n, end=stop, velocity=recovered_velocity(n, 65, True)))
    return extra


def restore_sax_descent(tracks, mix, sketch):
    """复核小号长音在分窗处突然换成合成器、随后连续下行的独奏。"""
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    guide = [t for t in sketch if t.notes and not t.is_drum and not t.default_muted]
    leads = [t for t in active if 80 <= t.program < 88]
    sax = [t for t in guide if 64 <= t.program <= 67]
    if len(leads) != 1 or len(sax) != 1 or any(80 <= t.program < 88 for t in guide):
        return tracks
    parts = [t for t in active if t.role == "other" and not t.pitch_bends and not t.control_changes]
    lead = leads[0]
    if lead not in parts:
        return tracks
    tail = sorted(lead.notes, key=lambda n: n.start)
    cut = round(tail[0].start / 5) * 5
    # 只处理全曲唯一一窗的临时音色。跨两八度的下行和窗两侧都要有独立证据。
    if (abs(tail[0].start - cut) > .1 or max(n.end for n in tail) > cut + 5.05
            or tail[0].pitch - min(n.pitch for n in tail) < 24
            or len(pair_onsets(tail, sax[0].notes, .1)) < 2):
        return tracks
    heads = [ph for t in parts if t.program == 56 for ph in separate_phrases(t.notes, gap=.14)
             if abs(ph[-1].end - cut) <= .05 and ph[-1].end - ph[-1].start >= .5]
    if len(heads) != 1:
        return tracks
    head = heads[0]
    phrase = head + tail
    if (abs(head[-1].pitch - tail[0].pitch) > 2 or not _single_line(phrase)
            or any(b.start - a.start < .045 for a, b in zip(phrase, phrase[1:]))
            or any(b.start - a.end > .14 for a, b in zip(phrase, phrase[1:]))
            or not pair_onsets(head, sax[0].notes, .1)
            or len(pair_onsets(phrase, mix, .08)) < .5 * len(phrase)):
        return tracks
    # 只接到前文已被速写充分确认的独奏。合奏或另有同时演奏的中音声部时保留原轨。
    altos = [t for t in active if t.program == 65]
    if any(n.end > head[0].start and n.start < tail[-1].end for t in altos for n in t.notes):
        return tracks
    targets = [t for t in altos if t in parts and len(t.notes) >= 32
               and max(n.end for n in t.notes) <= head[0].start
               and len(pair_onsets(t.notes, sax[0].notes, .1)) >= .5 * len(t.notes)]
    if not targets:
        return tracks
    target = max(targets, key=lambda t: len(t.notes))
    return _merge_woodwind(tracks, target.notes + phrase, 65, target=target)


def extend_alto_solo(tracks, mix, sketch, palette):
    """中音萨克斯在合奏中断掉时，沿速写单线检查到下一处长休止。"""
    if not mix or palette.mode != "auto":
        return tracks
    active = [t for t in tracks if not t.is_drum and not t.default_muted and t.notes]
    targets = [t for t in active if t.program == 65]
    guide = [t for t in sketch if not t.is_drum and not t.default_muted and t.notes]
    winds = [t for t in guide if 64 <= t.program <= 67]
    if len(targets) != 1 or len(winds) != 1:
        return tracks
    target, solo = targets[0], winds[0]
    if (target.role != "other" or target.pitch_bends or target.control_changes
            or len(target.notes) < 32):
        return tracks
    edge = max(n.end for n in target.notes)
    preceding = [n for n in target.notes if edge - 5 <= n.start < edge]
    if len(pair_onsets(preceding, solo.notes, .1)) < max(10, .5 * len(preceding)):
        return tracks
    trail = [n for n in solo.notes if edge <= n.start]
    tail = next(separate_phrases(trail, gap=1.2), [])
    if len(tail) < 16 or tail[0].start - edge > 1.:
        return tracks
    backing = index_onsets((n.pitch, n.start) for t in guide if t is not solo for n in t.notes)
    raw = pair_onsets(tail, mix, .05)
    clean = [n for i, n in enumerate(tail) if i in raw and not has_onset(backing, n, .08)
             and 49 <= n.pitch <= 81]
    if (len(clean) < .75 * len(tail)
            or sum(n.start < q.end - .08 for q, n in zip(clean, clean[1:])) > .08 * len(clean)):
        return tracks
    brass = index_onsets((n.pitch, n.start) for t in guide if t.program == 56 for n in t.notes)
    line = _alto_continuation(active, clean, edge, max(n.end for n in tail), brass)
    if len(line) < 8 or not _single_line(line):
        return tracks
    extra = _alto_gaps(tracks, line, clean)
    return _merge_woodwind(tracks, target.notes + line, 65, extra, target=target)


def restore_ensemble_sax(tracks, mix, load_guide, palette):
    """大乐队中保留铜管答奏及独立分轨，只复核其他伴奏里被切成多种音色的独奏。"""
    if not mix or palette.mode == "exact" or palette.target(65) != 65:
        return tracks
    active = [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]
    parts = [t for t in active if t.role == "other" and not t.pitch_bends and not t.control_changes]
    trumpets = [t for t in parts if t.program == 56]
    if len(trumpets) != 1 or any(t.program == 65 for t in active):
        return tracks
    donors = [t for t in parts if not 56 <= t.program <= 63]
    if not any(t.program == 64 for t in donors) or len(donors) < 3:
        return tracks
    sketch = [t for t in load_guide() if t.notes and not t.is_drum and not t.default_muted]
    sax = [t for t in sketch if 64 <= t.program <= 67]
    if len(sax) != 1 or not any(t.program == 56 for t in sketch):
        return tracks
    backing = index_onsets((n.pitch, n.start) for t in sketch if t is not sax[0] for n in t.notes)
    raw = index_onsets((n.pitch, n.start) for n in mix)
    rows = sorted(((t.program, n) for t in donors for n in t.notes), key=lambda row: row[1].start)
    chosen, confirmed = _alto_windows(rows, sorted(sax[0].notes, key=lambda n: n.start), backing, raw)
    if not chosen:
        return tracks
    # 不能仅凭音色编号区分来自两个同名轨道的乐句。
    counts = Counter(t.program for t in donors)
    if any(counts[program] != 1 for program in chosen.values()):
        return tracks
    selected, chords = _split_sax_line(rows, chosen, sax[0], sketch, trumpets[0])
    if not selected:
        return tracks
    # 跨轨的同键长尾会截断后一次重奏。仅在两次起音均有双重依据时收齐前音。
    notes = list(selected)
    previous = {}
    for i, n in enumerate(selected):
        j = previous.get(n.pitch)
        if j is not None and selected[j].end > n.start:
            if n.start - selected[j].start < .08 or not all(
                id(m) in confirmed and has_onset(raw, m, .08) for m in (selected[j], n)
            ):
                return tracks
            notes[j] = replace(selected[j], end=n.start)
        previous[n.pitch] = i
    moved = set(map(id, selected + chords))
    result = []
    for t in tracks:
        if t is trumpets[0] and chords:
            result.append(replace(t, notes=sorted(t.notes + chords, key=lambda n: (n.start, n.pitch))))
            continue
        kept = [n for n in t.notes if id(n) not in moved]
        if len(kept) == len(t.notes):
            result.append(t)
        elif kept:
            result.append(replace(t, notes=kept))
    source = next(t for t in donors if t.program == 64)
    result.append(replace(source, name=GM_NAMES[65], program=65, notes=notes))
    return result
