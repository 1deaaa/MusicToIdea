"""用独立窗口复核连续解码里的越界铜管乐句。"""

from collections import Counter, defaultdict

from .postprocess import in_instrument_range, separate_phrases


def review_register(tracks, listen):
    """整句超出音域、目标铜管没有真实进入时，仅采纳复核支持的现有木管。"""
    horn = tracks.get((60, False))
    if not horn:
        return 0
    targets = {g: tr for (g, drum), tr in tracks.items() if not drum and 68 <= g <= 73}
    if not targets:
        return 0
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
    if not phrases:
        return 0

    evidence = defaultdict(list)
    for time, pitch, gm in listen([n.start for phrase in phrases for n in phrase]):
        evidence[pitch].append((time, gm))
    moved = set()
    for phrase in phrases:
        votes = Counter()
        for n in phrase:
            votes.update(
                {g for t, g in evidence[n.pitch] if n.start - 0.15 <= t < n.end}
            )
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
