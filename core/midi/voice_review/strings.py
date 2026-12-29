"""复核弦键合奏中的音色与漏奏，保留原谱里的齐奏和音尾。"""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from ..recovery import PitchTimeline, has_onset
from ..schema import CanonicalNote
from .continuity import indexed_events, reassign
from .features import WINDOW_SECONDS, align

_BOWED = (40, 41, 42, 43)
_CONFUSED = (16, 64, 65, 66, 67, 73)


def _string_votes(result, notes, guide, protected):
    matches = align(notes, guide, .075)
    hits = {j: int(guide[k, 3]) for j, k in matches.items() if guide[k, 3] in _BOWED}
    support = 0
    choices = {}
    for i in np.unique(notes[:, 4]).astype(int):
        track = result[i]
        if track.role not in ("other", "recovered") or protected(track):
            continue
        program = track.program
        if program not in (*_CONFUSED, 0, 48):
            continue
        ids = np.flatnonzero(notes[:, 4] == i)
        anchors = np.array([j for j in ids if j in hits], dtype=int)
        # 只有管乐或风琴成段指向提琴时才处理。键盘和合奏碎轨只能跟随，不能触发。
        if program in _CONFUSED and len(anchors) >= .8 * len(ids):
            support += len(anchors)
        if len(anchors) < (.85 if program == 0 else .6) * len(ids):
            continue
        for j in ids:
            if program == 0 and j in matches and j not in hits:
                continue
            # 同轨、相近音区的邻音投票，避免在快句里逐音切换大小提琴。
            local = anchors[(abs(notes[anchors, 0] - notes[j, 0]) <= .55)
                            & (abs(notes[anchors, 1] - notes[j, 1]) < 10)]
            if not len(local):
                continue
            target, count = Counter(hits[q] for q in local).most_common(1)[0]
            if count > len(local) / 2:
                choices[j] = target
            elif j in hits:
                choices[j] = hits[j]
    return choices if support >= 16 else {}


def reconnect_strings(result, guide, protected, cancel):
    """速写只有提琴和键盘时，检查其他伴奏中整句错归的管乐和风琴。"""
    if not np.any(guide[:, 3] == 40) or not any(t.program in _CONFUSED for t in result):
        return 0
    events = indexed_events(result)
    notes = np.asarray(events, dtype=float).reshape(-1, 7)
    chosen = {}
    for start in np.unique(guide[guide[:, 3] == 40, 0] // WINDOW_SECONDS) * WINDOW_SECONDS:
        if cancel:
            cancel()
        end = start + WINDOW_SECONDS
        g = guide[(guide[:, 0] >= start) & (guide[:, 0] < end)]
        keyboard = g[:, 3] < 8
        if not keyboard.any() or not np.all(keyboard | np.isin(g[:, 3], _BOWED)):
            continue
        lo, hi = np.searchsorted(notes[:, 0], [start, end])
        if hi - lo + len(g) > 4000:
            continue
        votes = _string_votes(result, notes[lo:hi], g, protected)
        chosen.update({lo + j: program for j, program in votes.items()})
    return reassign(result, events, chosen)


def _gaps(line, notes, attacks, occupied):
    # 只相信双方对具体乐器的共识。速写经常把整个弦乐组写成一把提琴。
    matches = align(line, notes, .075)
    same = [(i, j) for i, j in matches.items() if notes[j, 3] == line[i, 3]]
    if len(same) < max(12, .8 * len(matches)):
        return
    target = Counter(int(notes[j, 4]) for _, j in same).most_common(1)[0][0]
    # 共同起音校准两路力度。三种音源的补音都有偏响的反例，再留约 2 dB 余量。
    ratios = [notes[j, 5] / max(1, line[i, 5]) for i, j in same]
    scale = min(1., np.median(ratios))
    part = []
    for i in align(line, attacks, .06):
        start, pitch, end, _, _, velocity = line[i]
        matched = round(velocity * scale)
        note = CanonicalNote(int(pitch), float(start), float(end), max(1, round(matched * .88)))
        if not occupied.overlaps(pitch, start - .025, end + .025) and not has_onset(
            occupied.starts, note, .11
        ):
            part.append(note)
    # 已很完整的乐句里，零星缺口常是泛音或另一个演奏者。
    if len(part) >= max(6, .08 * len(line)) and len({n.pitch for n in part}) >= 3:
        for note in part:
            yield target, note


def complete_strings(result, guide, raw, protected, cancel):
    """只向现有轨道补音。两路推理的候选有关联，混音起音只用于排除弱音。"""
    strings = guide[np.isin(guide[:, 3], _BOWED)]
    if len(strings) < 20 or not len(raw):
        return 0
    notes = np.asarray(indexed_events(result), dtype=float).reshape(-1, 7)
    if not np.isin(notes[:, 3], strings[:, 3]).any():
        return 0
    # 辅助轨也参与占用检查，避免重新放出已被静音的音符。
    occupied = PitchTimeline(n for t in result if not t.is_drum for n in t.notes)
    extra = defaultdict(list)
    last = {}
    for start in np.unique(strings[:, 0] // WINDOW_SECONDS) * WINDOW_SECONDS:
        if cancel:
            cancel()
        end = start + WINDOW_SECONDS
        g = strings[(strings[:, 0] >= start) & (strings[:, 0] < end)]
        lo, hi = np.searchsorted(notes[:, 0], [start, end])
        attacks = raw[(raw[:, 0] >= start) & (raw[:, 0] < end) & (raw[:, 3] >= .5)]
        if len(g) + len(attacks) + hi - lo > 4000:
            continue
        pending = []
        for track in np.unique(g[:, 4]):
            line = g[g[:, 4] == track]
            if len(line) >= 20:
                pending.extend(_gaps(line, notes[lo:hi], attacks, occupied))
        # 同一缺音可能在多个速写声部出现，合并后按时间顺序只接一次。
        for i, note in sorted(pending, key=lambda pair: pair[1].start):
            if result[i].role not in ("other", "recovered") or protected(result[i]):
                continue
            if note.start >= last.get(note.pitch, 0):
                extra[i].append(note)
                last[note.pitch] = max(note.end + .025, note.start + .11)
    for i, part in extra.items():
        merged = sorted(result[i].notes + part, key=lambda n: (n.start, n.pitch))
        result[i] = replace(result[i], notes=merged)
    return sum(map(len, extra.values()))
