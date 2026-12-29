"""联合转谱中复核误归其他乐器的吉他声部。"""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import replace
from statistics import median
from typing import NamedTuple

from .accompaniment import pair_onsets
from .instrumentation import GM_NAMES
from .postprocess import separate_phrases
from .recovery import PitchTimeline, has_onset, index_onsets, recovered_velocity
from .residual_piano import park_residual
from .review import RESIDUAL_PROGRAMS
from .schema import CanonicalNote, CanonicalTrack


def _active(tracks):
    return [t for t in tracks if t.notes and not t.is_drum and not t.default_muted]


def _index(notes):
    return index_onsets((n.pitch, n.start) for n in notes)


def _strum_pairs(notes, starts, owner):
    # 只从原谱统计搭配，新增音不能给后续补音投票。
    voicings = Counter()
    for i, n in enumerate(notes):
        stop = bisect_right(starts, n.start + .045)
        for j in range(i + 1, stop):
            if owner[id(n)] == owner[id(notes[j])]:
                low, high = sorted((n.pitch, notes[j].pitch))
                voicings[owner[id(n)], low, high] += 1
    return voicings


def _matched_guitars(tracks, sketch):
    """速写和专轨需要双向吻合，避免按另一件乐器的旋律扩充和弦。"""
    parts = [t for t in _active(tracks) if t.role == "guitar" and 24 <= t.program < 32]
    if not parts:
        return None
    guide = _active(sketch)
    line = sorted((n for t in guide if 24 <= t.program < 32 for n in t.notes), key=lambda n: n.start)
    notes = sorted((n for t in parts for n in t.notes), key=lambda n: n.start)
    matches = pair_onsets(notes, line, .05)
    if len(matches) < max(24, .5 * len(notes), .55 * len(line)):
        return None
    return parts, guide, line, notes, matches


def _add_chord_notes(tracks, parts, extra):
    # 同一轨至少四处有证据，偶发的单音保留原谱。
    revised = {id(t): replace(t, notes=sorted(t.notes + add, key=lambda n: n.start))
               for t, add in zip(parts, extra) if len(add) >= 4}
    return [revised.get(id(t), t) for t in tracks] if revised else tracks


def complete_guitar_chords(tracks, mix, sketch, palette):
    """从反复扫弦中补回遗漏的吉他和弦最低音，沿用当下专轨的音色。"""
    if palette.mode != "auto" or not mix:
        return tracks
    matched = _matched_guitars(tracks, sketch)
    if not matched:
        return tracks
    parts, guide, line, notes, matches = matched
    if any(t.control_changes or t.pitch_bends for t in parts):
        return tracks

    starts = [n.start for n in notes]
    owner = {id(n): i for i, t in enumerate(parts) for n in t.notes}
    voicings = _strum_pairs(notes, starts, owner)
    occupied = PitchTimeline([n for t in tracks if not t.is_drum for n in t.notes])
    backing = _index(n for t in guide if not 24 <= t.program < 32 for n in t.notes)
    raw = pair_onsets(line, mix, .05)
    strong_threshold = .6
    min_spacing = .09
    # 较弱的起音不能抢走后续强起音的位置。邻近的同音证据只取自原来的同一条轨。
    strong = sorted(line[i].start for i, hit in raw.items()
                    if hit.confidence >= strong_threshold and occupied.gap_end(line[i]) >= line[i].end)
    anchors = [dict() for _ in parts]
    for j in sorted(matches):
        note = notes[j]
        anchors[owner[id(note)]].setdefault(note.pitch, []).append(note.start)
    extra = [[] for t in parts]
    last = -1.
    ends = {}
    for i, hit in sorted(raw.items()):
        n = line[i]
        if (hit.confidence <= .3 or not .08 <= n.end - n.start <= .6 or n.start - last < min_spacing
                or n.start < ends.get(n.pitch, 0.) or occupied.gap_end(n) < n.end or has_onset(backing, n, .08)):
            continue
        lo, hi = bisect_left(starts, n.start - .045), bisect_right(starts, n.start + .045)
        if (hi - lo < 2 or lo == 0 or hi == len(notes)
                or n.start - starts[lo - 1] > .7 or starts[hi] - n.start > .7):
            continue
        chord = notes[lo:hi]
        dest = owner[id(chord[0])]
        # 隔八度的低音容易来自贝斯，紧邻二度可能来自另一声部，均不补。
        interval = min(q.pitch for q in chord) - n.pitch
        if (not 2 <= len({q.pitch for q in chord}) <= 5 or not 3 <= interval < 12
                or any(owner[id(q)] != dest for q in chord)):
            continue
        repeats = max((voicings[dest, n.pitch, notes[j].pitch] for j in range(lo, hi)
                       if j in matches and abs(matches[j].start - n.start) <= .05), default=0)
        if repeats < 2:
            continue
        if hit.confidence < strong_threshold:
            # 弱音需反复出现的三、四、五度搭配，且附近至少两次有分轨与速写共同确认的低音。
            times = anchors[dest].get(n.pitch, ())
            if (interval not in (3, 4, 5, 7) or repeats < 12
                    or bisect_right(times, n.start + 5.) - bisect_left(times, n.start - 5.) < 2
                    or bisect_left(strong, n.start) != bisect_left(strong, max(n.start + min_spacing, n.end))):
                continue
        target = parts[dest]
        velocity = min(recovered_velocity(n, target.program, True), int(median(q.velocity for q in chord)))
        end = min(n.end, max(q.end for q in chord) + .05)
        if end - n.start < .05:
            continue
        extra[dest].append(replace(n, end=end, velocity=velocity))
        last = n.start
        ends[n.pitch] = end

    return _add_chord_notes(tracks, parts, extra)


def restore_upper_guitar(tracks, sketch, cues):
    """常规合谱后，接回速写和吉他分轨共同支持的和弦上方旋律。"""
    if not cues:
        return tracks
    matched = _matched_guitars(tracks, sketch)
    if not matched:
        return tracks
    parts, guide, line, notes, _ = matched
    backing = _index(n for t in guide if not 24 <= t.program < 32 for n in t.notes)
    occupied = PitchTimeline(n for t in tracks if not t.is_drum for n in t.notes)
    owner = {id(n): i for i, t in enumerate(parts) for n in t.notes}
    starts = [n.start for n in notes]
    played = [Counter(n.pitch for n in t.notes) for t in parts]
    added = [[] for _ in parts]
    for i, cue in sorted(pair_onsets(line, cues, .05).items()):
        n = line[i]
        end = min(n.end, cue.end)
        if (cue.confidence < .5 or not 52 <= n.pitch <= 88
                or not .10 <= end - n.start <= 1.2 or has_onset(backing, n, .08)
                or occupied.overlaps(n.pitch, n.start - .07, end)):
            continue
        chord = notes[bisect_left(starts, n.start - .055):bisect_right(starts, n.start + .055)]
        if not chord or max(q.pitch for q in chord) > n.pitch - 2:
            continue
        dest = owner[id(chord[0])]
        target = parts[dest]
        # 失真吉他的泛音也可能被两路同时识别，只接回本轨多次弹过的音。
        if (played[dest][n.pitch] < 2 or target.control_changes or target.pitch_bends
                or any(owner[id(q)] != dest for q in chord)):
            continue
        if added[dest] and added[dest][-1].end > n.start:
            continue
        harmonic = any(n.pitch - q.pitch in (12, 19, 24) for q in chord)
        velocity = recovered_velocity(n, target.program, direct=False, crossing=harmonic)
        added[dest].append(replace(n, end=end, velocity=velocity))
    return _add_chord_notes(tracks, parts, added)


def recover_short_chords(tracks, mix, sketch, palette):
    """已有电吉他只接住少数短奏时，补上同一音型中反复出现的缺音。"""
    if palette.mode != "auto" or not mix:
        return tracks
    guide = _active(sketch)
    leads = [t for t in guide if 24 <= t.program < 32]
    if len(leads) != 1 or leads[0].program < 26:
        return tracks
    lead = leads[0]
    if sum(n.end - n.start <= .14 for n in lead.notes) < .5 * len(lead.notes):
        return tracks
    parts = [t for t in tracks if not t.is_drum and t.notes and 24 <= t.program < 32]
    if any(t.default_muted for t in parts):
        return tracks
    # 已经由速写生成的声部不能反过来充当独立依据。
    targets = [t for t in parts if t.program == lead.program and t.role in ("other", "guitar")
               and t.source_engine != "consensus" and not t.pitch_bends and not t.control_changes]
    if len(targets) != 1:
        return tracks
    target = targets[0]
    matches = pair_onsets(lead.notes, [n for t in parts for n in t.notes], .08)
    if len(matches) > .5 * len(lead.notes):
        return tracks
    ids = set(map(id, target.notes))
    known = Counter(lead.notes[i].pitch for i, n in matches.items()
                    if id(n) in ids and lead.notes[i].end - lead.notes[i].start <= .14)
    if sum(known.values()) < 12:
        return tracks
    occupied = PitchTimeline([n for t in tracks if not t.is_drum for n in t.notes])
    backing = _index(n for t in guide if t is not lead for n in t.notes)
    raw = pair_onsets(lead.notes, mix, .05)
    ends = {}
    extra = []
    for i, n in sorted(enumerate(lead.notes), key=lambda pair: pair[1].start):
        if i in matches or i not in raw or known[n.pitch] < 2 or has_onset(backing, n, .08):
            continue
        if (not .025 <= n.end - n.start <= .14 or n.velocity < 60
                or n.start < ends.get(n.pitch, 0.) or occupied.gap_end(n) < n.end):
            continue
        extra.append(replace(n, velocity=recovered_velocity(n, target.program, True)))
        ends[n.pitch] = n.end
    if len(extra) < 12 or len({int(n.start) for n in extra}) < 4:
        return tracks
    updated = replace(target, notes=sorted(target.notes + extra, key=lambda n: n.start))
    return [updated if t is target else t for t in tracks]


def tighten_short_strums(tracks, mix, sketch, palette):
    """只收短成片短奏中的拖尾，不改起音、力度或控制曲线。"""
    if not mix or palette.mode != "auto":
        return tracks
    active = _active(sketch)
    guitars = [t for t in active if 24 <= t.program < 32]
    if not guitars:
        return tracks
    # 两条速写吉他共用一个音高时，短拨弦可能叠在持续的和弦上。
    voices = Counter(p for t in guitars for p in {n.pitch for n in t.notes})
    guide = [n for t in guitars for n in t.notes]
    backing = _index(n for t in active if not 24 <= t.program < 32 for n in t.notes)
    parts = [t for t in _active(tracks) if t.role in ("guitar", "other") and 24 <= t.program < 32
             and not t.pitch_bends and not t.control_changes]
    notes = [n for t in parts for n in t.notes]
    if len(notes) < 32:
        return tracks
    pairs = pair_onsets(notes, guide, .05)
    raw = pair_onsets(notes, mix, .05)
    matched = {id(notes[i]) for i in pairs}
    verified = {id(notes[i]): q for i, q in pairs.items() if i in raw and abs(raw[i].end - q.end) < .05
                and voices[q.pitch] == 1 and not has_onset(backing, q, .08)}
    revised = {}
    for t in parts:
        # 混有同音长奏的另一把吉他时，速写可能只跟住短奏，不能用少数音决定整轨。
        if 2 * sum(id(n) in matched for n in t.notes) < len(t.notes):
            continue
        hits = [n for n in t.notes if id(n) in verified]
        short = [n for n in hits if verified[id(n)].end - verified[id(n)].start <= .12]
        if len(short) < max(32, .65 * len(hits), .2 * len(t.notes)) or len({int(n.start) for n in short}) < 5:
            continue
        # 单音反复要在相同音高上持续得到短奏证据，不能凭整轨风格切断偶发长音。
        starts = sorted(n.start for n in short)
        pitches = Counter(n.pitch for n in hits)
        repeated = {p for p, count in Counter(n.pitch for n in short).items()
                    if count >= max(5, .8 * pitches[p])}
        candidates = {}
        for n in short:
            chord = bisect_right(starts, n.start + .045) - bisect_left(starts, n.start - .045) >= 2
            if n.end - n.start > .8 or (not chord and n.pitch not in repeated):
                continue
            off = max(n.start + .055, verified[id(n)].end)
            if n.end - off >= .05:
                candidates[id(n)] = replace(n, end=off)
        if len(candidates) >= 4:
            revised[id(t)] = replace(t, notes=[candidates.get(id(n), n) for n in t.notes])
    return [revised.get(id(t), t) for t in tracks] if revised else tracks


def _short_plucks(notes, guitar, short, backing):
    """短和弦按组识别，单音必须在同一音高上反复得到短拨弦支持。"""
    total = Counter(n.pitch for n in notes)
    support = Counter(notes[i].pitch for i in short)
    repeated = {p for p, count in support.items() if count >= max(3, .75 * total[p])}
    if len(repeated) < 3:
        return [], notes

    times = sorted(n.start for n in notes)
    anchors = sorted(notes[i].start for i in short)
    known = _index(notes)
    nearby = pair_onsets(notes, guitar.notes, .06)
    moved, kept = [], []
    for i, n in enumerate(notes):
        duration = round(n.end - n.start, 6)
        chord = bisect_left(times, n.start + .04) - bisect_right(times, n.start - .04) > 1
        if i in short and duration <= .04 and chord:
            moved.append(i)
        elif n.pitch in repeated and duration < .05 and not has_onset(backing, n, .08):
            # 同键快速重奏中缺乏速写对应的音保留在键盘，不能把两次按键合成一拨。
            hits = known[n.pitch]
            same_attack = bisect_left(anchors, n.start + .04) > bisect_right(anchors, n.start - .04)
            isolated = bisect_left(hits, n.start + .1) - bisect_right(hits, n.start - .1) == 1
            if i in nearby or (same_attack and isolated):
                moved.append(i)
                continue
            kept.append(n)
        else:
            kept.append(n)

    # 另有键盘旋律经过时，起音有偏移或按键较长的边界音可能是同度齐奏。
    ordered = sorted(kept, key=lambda n: n.start)
    piano = [n.start for n in ordered]
    line = []
    for i in moved:
        n = notes[i]
        if i in nearby and (abs(nearby[i].start - n.start) > .025 or n.end - n.start > .04):
            lo, hi = bisect_left(piano, n.start - .4), bisect_right(piano, n.start + .4)
            if any(abs(v.start - n.start) > .06 and abs(v.pitch - n.pitch) <= 5 for v in ordered[lo:hi]):
                kept.append(n)
                n = replace(n, velocity=recovered_velocity(n, guitar.program, True, crossing=True))
        line.append(n)
    return line, kept


def _upper_chords(notes):
    """速写另有键盘时只取同起同收的紧密高声部，避免把独立低音补成断续的吉他。"""
    ordered = sorted(notes, key=lambda n: n.start)
    starts = [n.start for n in ordered]
    supported = set()
    for n in ordered:
        lo, hi = bisect_right(starts, n.start - .04), bisect_left(starts, n.start + .04)
        top = sorted((v for v in ordered[lo:hi] if abs(v.end - n.end) < .04),
                     key=lambda v: v.pitch)[-3:]
        if (len({v.pitch for v in top}) == 3 and top[-1].pitch - top[0].pitch <= 10
                and n in top):
            supported.add(id(n))
    return supported


def _repeated_plucks(key, guitar, guide, raw, backing, existing):
    """吉他分轨近乎静音时，寻找被钢琴模型反复接住的短拨弦。"""
    keyboard = sorted((n.start, n.pitch) for t in guide if t.program < 8 for n in t.notes)
    times = [t for t, _ in keyboard]
    acoustic = [n for t in [*existing, *guide] if t.program in (24, 25) for n in t.notes]
    starts = sorted(n.start for n in acoustic)
    ends = sorted(n.end for n in acoustic)
    pedals = [sorted((cc.time, cc.value) for cc in key.control_changes if cc.number == number)
              for number in (64, 66, 67)]

    def independent(note):
        # 只接回木吉他休止时的独立段落，已有长音的尾部也算在内。
        if bisect_left(starts, note.end + .7) > bisect_right(ends, note.start - .7):
            return False
        # 键盘通常高出至少纯四度。只容忍密集伴奏中一次孤立的低音，且必须避开同音和相邻半音。
        lo = bisect_left(times, note.start - 5.)
        hi = bisect_right(times, note.start + 5.)
        low = [pitch for _, pitch in keyboard[lo:hi] if pitch < note.pitch + 5]
        if low and (len(low) > 1 or hi - lo < 10 or abs(low[0] - note.pitch) < 2):
            return False
        # 既不拆有踏板延续的音，也不拆弹奏中途踏板有变化的音。
        for events in pedals:
            i = bisect_left(events, (note.start,))
            if i and events[i - 1][1] >= 64:
                return False
            if i < len(events) and events[i][0] <= note.end:
                return False
        return True

    pairs = pair_onsets(key.notes, guitar.notes, .05)
    hits = [key.notes[i] for i, n in pairs.items()
            if n.end - n.start <= .14 and key.notes[i].end - key.notes[i].start <= .08
            and has_onset(raw, n, .05) and not has_onset(backing, n, .08)]
    total = Counter(n.pitch for n in key.notes)
    support = Counter(n.pitch for n in hits)
    pitches = {p for p, count in support.items() if count >= 4 and 2 * count > total[p]}
    selected = [n for n in hits if n.pitch in pitches and independent(n)]
    pitches = {n.pitch for n in selected}
    if len(pitches) < 3 or len(selected) < 16 or len({int(n.start) for n in selected}) < 4:
        return [], key.notes, set()
    moved = set(map(id, selected))
    kept = [n for n in key.notes if id(n) not in moved]
    known = _index(selected)
    # 补新音缺少钢琴专轨的交叉确认，仍须六成以上的重复起音支持。
    pitches = {p for p in pitches if support[p] >= .6 * total[p]}
    allowed = {id(n) for n in guitar.notes if n.pitch in pitches and n.end - n.start <= .14
               and has_onset(known, n, 2.) and independent(n)}
    return selected, kept, allowed


def restore_short_guitar(tracks, mix, sketch, palette):
    """电吉他整段漏失、钢琴轨有大量短促拨弦时，按已有音型接回遗漏起音。"""
    if palette.mode != "auto" or not mix:
        return tracks
    keys = [t for t in _active(tracks) if t.role == "piano" and t.program == 0]
    guide = _active(sketch)
    guitars = [t for t in guide if 26 <= t.program < 32]
    if len(keys) != 1 or len(guitars) != 1:
        return tracks
    key, guitar = keys[0], guitars[0]
    existing = [t for t in tracks if 24 <= t.program < 32 and not t.is_drum]
    if any(t.default_muted for t in existing):
        return tracks
    missing_electric = not any(t.program >= 26 for t in existing)
    sparse = (all(t.role == "recovered" for t in existing)
              and sum(len(t.notes) for t in existing) <= .1 * len(guitar.notes))
    if not sparse and not missing_electric:
        return tracks
    if (len(key.notes) < 48 or key.pitch_bends or guitar.pitch_bends or guitar.control_changes
            or any(cc.number not in (64, 66, 67) for cc in key.control_changes)):
        return tracks
    raw = _index(mix)
    backing = _index(n for t in guide if t is not guitar for n in t.notes)
    pairs = pair_onsets(key.notes, guitar.notes, .03)
    matched = {i for i, n in pairs.items() if n.end - n.start < .18 and has_onset(raw, n, .05)}
    short = {i for i in matched if key.notes[i].end - key.notes[i].start < .05
             and not has_onset(backing, key.notes[i], .08)}
    by_pitch = not sparse or len(short) < max(24, .35 * len(key.notes))
    if by_pitch:
        if not missing_electric:
            return tracks
        line, kept, allowed = _repeated_plucks(key, guitar, guide, raw, backing, existing)
        if not line or len(kept) < 16:
            return tracks
    elif existing or any(t.program < 8 for t in guide):
        # 不重分已经有独立键盘依据的音。
        allowed = _upper_chords(guitar.notes)
        line, kept = [], key.notes
    else:
        if len(matched) < .5 * len(key.notes):
            return tracks
        allowed = None
        line, kept = _short_plucks(key.notes, guitar, short, backing)
        if len(line) < 24 or len(kept) < 16:
            return tracks
    occupied = PitchTimeline([n for t in tracks if not t.is_drum for n in t.notes])
    extra = []
    ends = {}
    for n in sorted(guitar.notes, key=lambda n: n.start):
        if allowed is not None and id(n) not in allowed:
            continue
        if (.04 <= n.end - n.start <= .18 and n.velocity >= 45 and not has_onset(backing, n, .08)
                and has_onset(raw, n, .05) and occupied.gap_end(n) >= n.end
                and n.start >= ends.get(n.pitch, 0.)):
            extra.append(replace(n, velocity=recovered_velocity(n, guitar.program, True)))
            ends[n.pitch] = n.end
    if by_pitch:
        if len(line) + len(extra) < 24:
            return tracks
    elif len(extra) < 24 or len({int(n.start) for n in extra}) < 4:
        return tracks
    result = [replace(t, notes=sorted(kept, key=lambda n: n.start)) if t is key and line else t for t in tracks]
    result.append(CanonicalTrack("短拨弦 · " + GM_NAMES[guitar.program], program=guitar.program, role="guitar",
                                 notes=sorted(line + extra, key=lambda n: n.start),
                                 source_engine="consensus", has_native_velocity=True))
    return result


class _Phrase(NamedTuple):
    notes: list[CanonicalNote]
    start: float
    end: float
    first_hit: float
    last_hit: float
    pitch: float

    @property
    def density(self):
        return len(self.notes) / (self.end - self.start)


def _supported_phrases(track, lead, backing, raw):
    """每个起音只投一票。键盘和吉他的音尾校准不同，交界两侧比较起音密度。"""
    matches = pair_onsets(track.notes, lead.notes, .08)
    supported = {id(track.notes[i]) for i, n in matches.items()
                 if not has_onset(backing, n, .08) and has_onset(raw, n, .05)}
    for phrase in separate_phrases(track.notes, gap=.7):
        hits = [n for n in phrase if id(n) in supported]
        if (len(phrase) < 24 or len(hits) < .5 * len(phrase) or len({int(n.start) for n in hits}) < 4
                or sum(has_onset(backing, n, .08) for n in phrase) > .25 * len(phrase)):
            continue
        start, end = phrase[0].start, max(n.end for n in phrase)
        yield _Phrase(phrase, start, end, hits[0].start, max(n.end for n in hits),
                      median(n.pitch for n in phrase))


def _continues(a, b):
    first, second = sorted((a, b), key=lambda row: row.start)
    if (abs(second.start - first.end) > .5 or second.first_hit - first.last_hit > .75
            or abs(first.pitch - second.pitch) > 5):
        return False
    densities = first.density, second.density
    return max(densities) <= 1.5 * min(densities)


def reconnect_guitar(tracks, mix, sketch, palette):
    """其他伴奏在分窗交界从电吉他换到键盘时，检查前后是否仍是同一声部。"""
    if palette.mode != "auto" or not mix:
        return tracks
    parts = [t for t in _active(tracks) if t.role == "other" and len(t.notes) >= 24
             and not t.control_changes and not t.pitch_bends]
    guitars = [t for t in parts if 26 <= t.program <= 31]
    keys = [t for t in parts if t.program < 8]
    if len(guitars) != 1 or not keys:
        return tracks
    guitar = guitars[0]
    guide = _active(sketch)
    leads = [t for t in guide if t.program == guitar.program]
    if len(leads) != 1:
        return tracks
    lead = leads[0]
    backing = _index(n for t in guide if t is not lead for n in t.notes)
    raw = _index(mix)
    sources = list(_supported_phrases(guitar, lead, backing, raw))
    occupied = PitchTimeline(guitar.notes)
    moved = []
    for key in keys:
        for candidate in _supported_phrases(key, lead, backing, raw):
            if not any(_continues(source, candidate) for source in sources):
                continue
            line = [n for n in candidate.notes if not occupied.overlaps(n.pitch, n.start, n.end)]
            if len(line) >= .9 * len(candidate.notes):
                moved.extend(line)
                occupied = PitchTimeline(guitar.notes + moved)
    if not moved:
        return tracks
    ids = set(map(id, moved))
    result = []
    for t in tracks:
        if t is guitar:
            result.append(replace(t, notes=sorted(t.notes + moved, key=lambda n: n.start)))
        elif any(t is key for key in keys):
            kept = [n for n in t.notes if id(n) not in ids]
            if kept:
                result.append(replace(t, notes=kept))
        else:
            result.append(t)
    return result


def _repeated_support(notes, confirmed):
    """只用连续四音都经确认的动机补足速写在反复段中的漏检。"""
    known = set(map(id, confirmed))
    phrases = set()
    supported = set(known)
    ordered = sorted(notes, key=lambda n: n.start)
    for i in range(len(ordered) - 3):
        group = ordered[i:i + 4]
        if (group[-1].start - group[0].start <= 1.5 and len({n.pitch for n in group}) >= 3
                and all(id(n) in known for n in group)):
            phrases.add(tuple(n.pitch for n in group))
    for i in range(len(ordered) - 3):
        group = ordered[i:i + 4]
        if group[-1].start - group[0].start <= 1.5 and tuple(n.pitch for n in group) in phrases:
            supported.update(map(id, group))
    return [n for n in notes if id(n) in supported]


def _possible_unison(note, raw, guitar_starts):
    """两次同音检测也可能是同一拨弦的长短两个估计，另有独立扫弦时保留齐奏。"""
    lo, hi = note.start - .05, note.start + .05
    starts = raw[note.pitch]
    return (bisect_right(starts, hi) - bisect_left(starts, lo) >= 2
            and bisect_right(guitar_starts, hi) - bisect_left(guitar_starts, lo) >= 2)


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
    if any(t.program == guitar.program and (t.default_muted or t.role == "guitar")
           for t in tracks if not t.is_drum):
        return tracks, []
    backing = _index(n for t in guide if t is not guitar for n in t.notes)
    raw = _index(mix)
    pairs = pair_onsets(notes, guitar.notes, .06)
    confirmed = [notes[i] for i, n in pairs.items()
                 if has_onset(raw, n, .05) and not has_onset(backing, n, .08)]
    if len(confirmed) * 3 < len(notes) * 2:
        return tracks, []
    # 完整录音中的电吉他可能只在前半首出现。不能靠一个密集段决定整条贝斯轨。
    windows = Counter(int(n.start // 5) for n in notes)
    verified = _repeated_support(notes, confirmed)
    supported = Counter(int(n.start // 5) for n in verified)
    if (len(verified) < .8 * len(notes)
            or any(count >= 8 and supported[i] * 2 < count for i, count in windows.items())):
        return tracks, []

    # 两个分离输出中反复出现相同的旋律。保留速写另有声部支持的齐奏和较长的铺底。
    result = tracks
    held = []
    guitar_starts = sorted(n.start for t in _active(tracks) if t.role == "guitar" for n in t.notes)
    for t in _active(tracks):
        if t.role != "other" or t.program not in RESIDUAL_PROGRAMS["guitar_double"]:
            continue
        doubles = {id(t.notes[i]) for i, n in pair_onsets(t.notes, confirmed, .035).items()
                   if t.notes[i].end <= n.end + .08 and not has_onset(backing, t.notes[i], .08)
                   and not _possible_unison(n, raw, guitar_starts)}
        result, rows = park_residual(result, t, doubles, "guitar_double")
        held.extend(rows)
    if len(held) < .25 * len(confirmed):
        return tracks, []
    restored = CanonicalTrack(GM_NAMES[guitar.program], program=guitar.program, role="guitar",
                              notes=notes, source_engine="consensus", has_native_velocity=True)
    return [restored if t is source else t for t in result], held
