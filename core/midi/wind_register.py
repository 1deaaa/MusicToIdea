"""用独立窗口复核连续解码里的越界铜管乐句。"""

from collections import Counter, defaultdict

from .postprocess import in_instrument_range, separate_phrases


def _isolated_high_phrases(tracks):
    horn = tracks.get((60, False))
    if not horn:
        return []
    high = [
        n for n in horn.notes if n.pitch > 69 and not in_instrument_range(60, n.pitch)
    ]
    phrases = []
    for phrase in separate_phrases(high):
        if len(phrase) < 4:
            continue
        start, stop = phrase[0].start, max(n.end for n in phrase)
        brass = [
            tr
            for (g, drum), tr in tracks.items()
            if not drum
            and g != 60
            and 56 <= g <= 63
            and any(in_instrument_range(g, p.pitch) for p in phrase)
        ]
        if any(
            n.start < stop + 1 and n.end > start - 1 for tr in brass for n in tr.notes
        ):
            continue
        phrases.append(phrase)
    return phrases


def _evidence(events):
    evidence = defaultdict(list)
    for time, pitch, gm in events:
        evidence[pitch].append((time, gm))
    return evidence


def _hits(note, evidence):
    return {g for t, g in evidence[note.pitch] if note.start - .15 <= t < note.end}


def review_register(tracks, listen):
    """整句超出音域、目标铜管没有真实进入时，仅采纳复核支持的现有木管。"""
    targets = {g: tr for (g, drum), tr in tracks.items() if not drum and 68 <= g <= 73}
    phrases = _isolated_high_phrases(tracks)
    if not targets or not phrases:
        return 0

    horn = tracks[60, False]
    evidence = _evidence(listen([n.start for phrase in phrases for n in phrase]))
    moved = set()
    for phrase in phrases:
        votes = Counter()
        for n in phrase:
            votes.update(_hits(n, evidence))
        if not votes:
            continue
        winner, hits = votes.most_common(1)[0]
        if (
            winner not in targets
            or hits < max(3, len(phrase) / 4)
            or hits * 2 <= sum(votes.values())
        ):
            continue
        target = targets[winner]
        if any(not in_instrument_range(winner, n.pitch) for n in phrase):
            continue
        for n in phrase:
            if any(
                m.pitch == n.pitch and m.start < n.end and n.start < m.end
                for m in target.notes
            ):
                continue
            target.notes.append(n)
            moved.add(id(n))
    if moved:
        horn.notes = [n for n in horn.notes if id(n) not in moved]
    return len(moved)


def _low_flute_phrases(tracks):
    """长笛整句偏低且实际越界时，检查是否是同一段被误认的圆号。"""
    horn = tracks.get((60, False))
    flute = tracks.get((72, False)) or tracks.get((73, False))
    if not horn or not flute:
        return []
    phrases = []
    for phrase in separate_phrases(flute.notes):
        if len(phrase) < 8 or max(n.pitch for n in phrase) > 72:
            continue
        if not any(n.pitch < 59 for n in phrase):
            continue
        end = max(n.end for n in phrase)
        if not any(n.start < end and n.end > phrase[0].start for n in horn.notes):
            phrases.append(phrase)
    return phrases


def _woodwind_votes(phrase, views):
    """先比较同音，再检查同音稀少的短句是否有一致的邻近声部。"""
    votes = Counter()
    verified = set()
    agreements = 0
    context = Counter()
    conflicting = False
    start = phrase[0].start - .2
    stop = max(n.end for n in phrase) + .2
    pitches = {p for n in phrase for p in range(n.pitch - 4, n.pitch + 5)}
    for view in views:
        wood = brass = 0
        for i, note in enumerate(phrase):
            hits = _hits(note, view)
            found = {g for g in hits if 68 <= g <= 73}
            if found:
                verified.add(i)
                votes.update(found)
                wood += 1
            brass += any(56 <= g <= 63 for g in hits)
        agreements += wood >= 2 and wood > brass
        nearby = {(t, g) for p in pitches for t, g in view.get(p, ()) if start <= t <= stop}
        programs = {g for _, g in nearby}
        conflicting |= any(56 <= g <= 63 for g in programs)
        if wood and len(nearby) >= 5 and len(programs) == 1:
            context.update(programs)
    if agreements >= 2 and len(verified) >= max(3, len(phrase) / 2):
        return [g for g, count in votes.most_common() if count >= 3]
    if not conflicting and 2 <= len(verified) and len(phrase) <= 6:
        return [g for g, count in context.items() if count >= 2 and votes[g] >= 2]
    return []


def _horn_confirmed(phrase, views):
    """跨家族改归圆号需要三个不同起点均支持，拒绝其他音色主导的窗口。"""
    for view in views:
        votes = Counter(g for n in phrase for g in _hits(n, view))
        if votes[60] < max(4, len(phrase) / 4) or votes[60] * 3 < sum(votes.values()) * 2:
            return False
    return True


def shifted_assignments(tracks, listen):
    """只对音域与声部冲突的片段复听，返回归并后可执行的音色调整。"""
    if not any(68 <= g <= 73 and not drum for g, drum in tracks):
        return []
    high = _isolated_high_phrases(tracks) if (56, False) in tracks else []
    low = _low_flute_phrases(tracks)
    if not high and not low:
        return []
    starts = [n.start for phrase in high + low for n in phrase]
    views = [_evidence(listen(starts, offset)) for offset in (1.25, 2.5, 3.75)]
    plans = []
    for phrase in high:
        programs = _woodwind_votes(phrase, views)
        if programs:
            plans.append((56, phrase, programs))
    for phrase in low:
        if _horn_confirmed(phrase, views):
            plans.append((73, phrase, [60]))
    return plans


def apply_shifted(tracks, plans):
    """在碎轨归并完成后执行，避免局部移动改变全曲数量阈值。"""
    counts = Counter(t.program for t in tracks if not t.is_drum and not t.default_muted)
    by_program = {
        t.program: t for t in tracks
        if counts[t.program] == 1 and not t.is_drum and not t.default_muted
        and not t.pitch_bends and not t.control_changes and t.notes
    }
    total = 0
    for program, phrase, choices in plans:
        source = by_program.get(program)
        if source is None:
            continue
        # MuScriptor 的 flutes 在音区校准前使用 72，校准后通常是 73。
        targets = [by_program.get(g) or (by_program.get(73) if g == 72 else None) for g in choices]
        indices = defaultdict(list)
        for note in phrase:
            indices[note.pitch].append(note.start)
        matches = [n for n in source.notes if any(abs(n.start - s) <= .026 for s in indices[n.pitch])]
        target = next((t for t in targets if t and all(in_instrument_range(t.program, n.pitch)
                                                       for n in matches)), None)
        if not matches or target is None:
            continue
        moved = set()
        for n in matches:
            if any(m.pitch == n.pitch and m.start < n.end and n.start < m.end for m in target.notes):
                continue
            target.notes.append(n)
            moved.add(id(n))
        target.notes.sort(key=lambda n: (n.start, n.pitch))
        source.notes = [n for n in source.notes if id(n) not in moved]
        total += len(moved)
    if total:
        tracks[:] = [t for t in tracks if t.notes or by_program.get(t.program) is not t]
    return total
