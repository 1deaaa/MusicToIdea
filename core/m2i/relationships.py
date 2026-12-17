"""跨轨连接、同度加倍和重复乐句证据。只标候选，不自动归并。"""
from itertools import combinations, groupby

from .theory import time_to_bar_beat


def _profile(track, start, end):
    notes = sorted((n.start, n.end, n.pitch) for n in track.notes if start <= n.start < end)
    frames, tones, phrases = set(), set(), {}
    for a, b, p in notes:
        left = round(a * 20)
        for t in range(left, max(left + 1, round(min(b, end) * 20))):
            frames.add(t)
            tones.add((t, p))
    for i in range(len(notes)-3):
        line = notes[i:i+4]
        gaps = [round((n[0]-m[0])*10) for m, n in zip(line, line[1:])]
        if min(gaps) > 0 and max(gaps) <= 15 and len({n[2] for n in line}) >= 3:
            key = tuple(n[2] - line[0][2] for n in line[1:]) + tuple(gaps)
            phrases.setdefault(key, line[0])
    return notes, frames, tones, phrases


def _handoffs(left, right, grid):
    # 同时起奏的不同声部打断连接链，不把齐奏识别为换手。
    chain = []
    changes = returns = 0
    examples = []
    rows = sorted(left + right)
    for _, group in groupby(rows, key=lambda n: round(n[0]*25)):
        chord = list(group)
        if len(chord) != 1:
            chain.clear()
            continue
        n = chord[0]
        if chain and (not -.05 <= n[0]-chain[-1][1] <= .35 or abs(n[2]-chain[-1][2]) > 7):
            chain.clear()
        if chain and chain[-1][3] != n[3]:
            changes += 1
            if len(chain) >= 2 and chain[-2][3] == n[3] and chain[-1][1]-chain[-1][0] <= 1.5:
                returns += 1
                if len(examples) < 4:
                    mid = chain[-1]
                    examples.append(dict(via=mid[3], bar=time_to_bar_beat(mid[0], grid)[0],
                                         seconds=round(mid[0], 3), pitches=[chain[-2][2], mid[2], n[2]]))
        chain = [*chain[-1:], n]
    return changes, returns, examples


def scan(tracks, grid, indices, start=0., end=float("inf"), *, focus=None):
    profiles = {}
    for i in indices:
        notes, frames, tones, phrases = _profile(tracks[i], start, end)
        if notes:
            profiles[i] = ([(a,b,p,i) for a,b,p in notes], frames, tones, phrases)

    def overlap(a, b):
        return round(100 * len(a & b) / min(len(a), len(b)), 1)

    report = []
    for i, j in combinations(profiles, 2):
        if focus is not None and focus not in (i, j):
            continue
        a, af, at, ap = profiles[i]
        b, bf, bt, bp = profiles[j]
        changes, returns, examples = _handoffs(a, b, grid)
        repeats = []
        for key in sorted(ap.keys() & bp.keys()):
            x, y = ap[key], bp[key]
            if abs(x[0]-y[0]) > 2:
                repeats.append([round(x[0], 2), round(y[0], 2), y[2]-x[2]])
        report.append(dict(tracks=[i, j], notes=[len(a), len(b)], simultaneous_pct=overlap(af, bf),
                           unison_pct=overlap(at, bt), handoffs=changes, returns=returns,
                           examples=examples, repeated_shapes=len(repeats), repeated_examples=repeats[:3]))
    return sorted(report, key=lambda r: (-r["returns"], -r["repeated_shapes"], -r["handoffs"]))
