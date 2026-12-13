"""复调被聚入长笛时，在已有木管间分配连续的低声部。"""

from dataclasses import replace
from statistics import median

from .postprocess import separate_phrases
from .recovery import PitchTimeline
from .schema import CanonicalNote, CanonicalTrack


def _inner_notes(phrase: list[CanonicalNote], occupied: PitchTimeline):
    chords = []
    for note in phrase:
        if not chords or note.start - chords[-1][0].start > .055:
            chords.append([])
        chords[-1].append(note)
    # 单旋律、二重奏及偶发的多音重叠不足以证明有持续的内声部。
    if sum(len(group) >= 3 for group in chords) < 4:
        return

    lines: list[list[tuple[CanonicalNote, int]]] = []
    for group in chords:
        top = max(n.pitch for n in group)
        for n in group:
            if n.pitch == top or not 59 <= n.pitch <= 69:
                continue
            choices = []
            for line in lines:
                prev = line[-1][0]
                step = abs(prev.pitch - n.pitch)
                gap = n.start - prev.end
                if step <= 5 and -.04 <= gap < .85 and prev.start < group[0].start:
                    choices.append((step + 5 * abs(gap), line))
            if choices:
                target = min(choices, key=lambda pair: pair[0])[1]
            else:
                target = []
                lines.append(target)
            target.append((n, top - n.pitch))

    for line in lines:
        # 整句处于下层才移动，避免逐音越过阈值导致音色反复切换。
        if len(line) < 4 or median(n.pitch for n, _ in line) > 66:
            continue
        if any(occupied.overlaps(n.pitch, n.start - .015, n.end + .015) for n, _ in line):
            continue
        if sum(span >= 5 for _, span in line) >= len(line) * .65:
            yield from (n for n, _ in line)


def separate_inner_voice(tracks: list[CanonicalTrack]) -> list[CanonicalTrack]:
    """仅在配器明确时分流。保留音符的力度、起止、同度齐奏与最高声部。"""
    def existing(program):
        matches = [t for t in tracks if t.role == "wind" and t.program == program and
                   t.notes and not t.default_muted and not t.is_drum]
        if len(matches) == 1 and not matches[0].control_changes and not matches[0].pitch_bends:
            return matches[0]
        return None

    flute, clarinet = existing(73), existing(71)
    if not flute or not clarinet:
        return tracks
    occupied = PitchTimeline(clarinet.notes)
    moved = [n for phrase in separate_phrases(flute.notes) for n in _inner_notes(phrase, occupied)]
    if not moved:
        return tracks
    ids = {id(n) for n in moved}
    result = []
    for track in tracks:
        if track is flute:
            track = replace(track, notes=[n for n in track.notes if id(n) not in ids])
        elif track is clarinet:
            track = replace(track, notes=sorted(track.notes + moved, key=lambda n: (n.start, n.pitch)))
        result.append(track)
    return result
