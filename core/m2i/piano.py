"""从分轨谱提炼钢琴声部。旋律和低音只读，取舍仅作用于内声。"""

from collections import Counter
from dataclasses import replace
from itertools import groupby

from core.midi.schema import CanonicalTrack
from .theory import time_to_bar_beat
from .voicing import octave_positions


def _fits_hands(pitches, reach):
    """存在一个左右分割点，每手至多五键。仅检验静态跨度，不推断指法。"""
    keys = sorted(set(pitches))
    for split in range(max(0, len(keys)-5), min(5, len(keys))+1):
        if split and keys[split-1] - keys[0] > reach:
            continue
        if split < len(keys) and keys[-1] - keys[split] > reach:
            continue
        return True
    return False


def _snapshots(notes):
    active = []
    for start, group in groupby(sorted(notes, key=lambda n: n.start), key=lambda n: n.start):
        active = [n for n in active if n.end > start + 1e-7]
        active.extend(group)
        yield start, active


def _risks(notes, grid, reach):
    counts = Counter()
    examples = []
    for start, active in _snapshots(notes):
        pitches = sorted(n.pitch for n in active)
        flags = []
        if not _fits_hands(pitches, reach):
            flags.append("span")
        if pitches[0] < 21 or pitches[-1] > 108:
            flags.append("range")
        if len(pitches) != len(set(pitches)):
            flags.append("same_key")
        if any(0 < b-a <= 2 and b < 48 for a, b in zip(pitches, pitches[1:])):
            flags.append("low_second")
        if flags:
            counts.update(flags)
            if len(examples) < 8:
                bar, beat = time_to_bar_beat(start, grid)
                examples.append(dict(bar=bar, beat=round(beat, 3), pitches=pitches, flags=flags))
    return dict(counts=dict(counts), examples=examples)


def _place(note, active, upper, lower, previous, reach):
    # 只移动整八度。无合理位置时宁可省略内声，保留原始外声的演奏。
    pitches = [n.pitch for n in active]
    positions = []
    for p in octave_positions(note.pitch, 48, min(upper-1, 84)):
        if p <= lower or any(abs(p-q) <= 1 for q in pitches):
            continue
        if not _fits_hands([*pitches, p], reach):
            continue
        motion = min((abs(p-q) for q in previous), default=0)
        positions.append((motion + abs(note.pitch-p)*0.35, p))
    return min(positions)[1] if positions else None


def reduce_piano(melody, bass, harmony, grid, *, sparse, full, reach=12):
    """按原起音组取内声，跨入下一组外声时也不得产生新跨度冲突。"""
    if not melody.notes or (bass is not None and not bass.notes):
        raise ValueError("旋律和指定的低音轨必须含有音符")
    if sparse & full:
        raise ValueError("留白和加厚的小节不能重叠")
    anchors = [*melody.notes, *(bass.notes if bass else [])]
    lead_ids = {id(n) for n in melody.notes}
    support = [n for track in harmony for n in track.notes]
    # 在每个外声起点重新核对仍在响的内声，避免跨句延续的和弦抢占下一句。
    events = []
    for kind, notes in enumerate((anchors, support)):
        for t, group in groupby(sorted(notes, key=lambda n: n.start), key=lambda n: n.start):
            events.append((t, kind, list(group)))
    held, inner, active, previous = [], [], [], []
    shortened = 0
    for t, kind, group in sorted(events, key=lambda event: event[:2]):
        held = [n for n in held if n.end > t+1e-7]
        active = [n for n in active if n.end > t+1e-7]
        if kind == 0:
            held.extend(group)
            keep = []
            for n in active:
                keys = [a.pitch for a in held+keep]
                if (any(abs(n.pitch-p) <= 1 for p in keys)
                        or not _fits_hands(keys+[n.pitch], reach)
                        or any((n.pitch >= a.pitch) if id(a) in lead_ids else (n.pitch <= a.pitch)
                               for a in held)):
                    n.end = t
                    shortened += 1
                else:
                    keep.append(n)
            active = keep
            continue
        bar, _ = time_to_bar_beat(t, grid)
        limit = 0 if bar in sparse else 3 if bar in full else 1
        upper = min((n.pitch for n in held if id(n) in lead_ids), default=85)
        lower = max((n.pitch for n in held if id(n) not in lead_ids), default=20)
        # 优先补外声没有的音级，再看力度和时值，避免总是重复根音。
        played = {n.pitch % 12 for n in held+active}
        options = sorted(group, key=lambda n: (-n.velocity, -n.end, n.pitch))
        chosen = []
        for n in options:
            if len(active) >= limit or n.pitch % 12 in played:
                continue
            pitch = _place(n, held+active, upper, lower, previous, reach)
            if pitch is None:
                continue
            voice = replace(n, pitch=pitch, velocity=max(1, round(n.velocity*0.72)))
            chosen.append(pitch)
            active.append(voice)
            inner.append(voice)
            played.add(pitch % 12)
        if chosen:
            previous = chosen
    inner = sorted((n for n in inner if n.end-n.start >= .03), key=lambda n: (n.start, n.pitch))
    parts = [CanonicalTrack("钢琴 · 旋律", notes=list(melody.notes))]
    if bass:
        parts.append(CanonicalTrack("钢琴 · 低音", notes=list(bass.notes)))
    if inner:
        parts.append(CanonicalTrack("钢琴 · 内声", notes=inner))
    return parts, dict(melody_notes=len(melody.notes), bass_notes=len(bass.notes) if bass else 0,
                       inner_source=len(support), inner_kept=len(inner), shortened=shortened,
                       before=_risks(anchors+support, grid, reach), after=_risks(anchors+inner, grid, reach))
