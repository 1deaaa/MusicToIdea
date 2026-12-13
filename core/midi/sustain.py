"""用原声和、差通道的共同长音核对管弦声部中的断裂和误触发。"""

from bisect import bisect_left
from dataclasses import replace
from itertools import pairwise
from statistics import median

from .ensemble import notes_by_pitch, section
from .schema import CanonicalNote


def _between(rows, start, stop):
    lo = bisect_left(rows, start, key=lambda n: n.start)
    hi = bisect_left(rows, stop, key=lambda n: n.start)
    return rows[lo:hi]


def _longest(index, n):
    matches = _between(index.get(n.pitch, ()), n.start - 0.09, n.start + 0.09)
    return max(matches, key=lambda a: a.end, default=None)


def _anchors(mix, side, mid_index):
    """过滤检测器双复音槽重影，取两路都能确认的持续区间。"""
    previous = {}
    for n in sorted(mix, key=lambda a: (a.start, -a.end)):
        if n.end - n.start < 0.75 or n.confidence < 0.42:
            continue
        peer = _longest(side, n)
        if not peer or peer.confidence < 0.42 or n.confidence + peer.confidence < 1.10:
            continue
        end = min(n.end, peer.end)
        if end - n.start < 0.72:
            continue
        # 中置通道把长音拆成首尾相接两片，而侧声道完整覆盖时，保留共同的尾音。
        if peer.end > n.end + 0.15:
            tail = _between(mid_index[n.pitch], n.end - 0.04, n.end + 0.04)
            if any(abs(t.end - peer.end) < 0.10 and t.confidence >= 0.5 for t in tail):
                end = peer.end
        if n.start < previous.get(n.pitch, 0):
            continue
        previous[n.pitch] = end
        yield n._replace(end=end)


def _independent_attack(n, mix, side, stem):
    """任一检测视角也发现已有的同键重击时，保留原本的分句。"""
    return any(_longest(ix, n) is not None for ix in (mix, side, stem))


def _late_entry(rows, cue, indices, phrase):
    """只提前孤立迟入，保护前音、和弦齐奏与有独立起音依据的入口。"""
    mid, side, stem = indices
    peer = _longest(stem, cue)
    if not peer:
        return
    start = max(cue.start, peer.start)
    i = bisect_left(rows, start, key=lambda n: n.start)
    if i == len(rows) or (i and rows[i - 1].end > start - 0.04):
        return
    n = rows[i]
    if not 0.12 <= n.start - start <= 0.35 or n.end - n.start < 0.3:
        return
    if min(peer.end, cue.end) < n.start + 0.15 or _independent_attack(
        n, mid, side, stem
    ):
        return
    if any(
        m.pitch != n.pitch for m in _between(phrase, n.start - 0.045, n.start + 0.045)
    ):
        return
    rows[i] = replace(n, start=start)


def _repair_line(notes, anchors, indices, phrase):
    """只连接长音内部没有复奏依据的片段，保留两侧时值与真实换气。"""
    rows = list(notes)
    for cue in anchors:
        near = _between(rows, cue.start - 0.12, cue.start + 0.16)
        if not near:
            _late_entry(rows, cue, indices, phrase)
            continue
        first = min(near, key=lambda a: abs(a.start - cue.start))
        if first.end >= cue.end - 0.12 or first.end - first.start < 0.19:
            continue
        later = _between(rows, first.start + 0.001, cue.end - 0.035)
        if len(later) > 2:
            continue
        if later and (
            any(
                right.start - left.end > 0.12 or right.start - left.start < 0.16
                for left, right in zip([first] + later, later)
            )
            or any(_independent_attack(n, *indices) for n in later)
            # 多个声部整齐重奏是独立的节奏证据，持续泛音不能吞掉和弦重击。
            or any(
                len(_between(phrase, n.start - 0.045, n.start + 0.045)) >= 3
                for n in later
            )
        ):
            continue
        # 保留伸出持续区间的下一个独立音，避免跨越真实的下一次进入。
        if any(n.end > cue.end + 0.15 or n.end - n.start < 0.14 for n in later):
            continue
        end = cue.end
        next_index = bisect_left(rows, cue.end - 0.035, key=lambda n: n.start)
        if next_index < len(rows):
            end = min(end, rows[next_index].start - 0.005)
        last = later[-1] if later else first
        if end - first.end < 0.12 or end - last.end > max(0.6, last.end - first.start):
            continue
        before = bisect_left(rows, first.start, key=lambda n: n.start)
        rows[before:next_index] = [
            replace(first, end=max(end, first.end, *(n.end for n in later)))
        ]
    return rows


def _chords(anchors):
    group = []
    for n in anchors:
        if group and n.start - group[0].start > 0.09:
            yield group
            group = []
        group.append(n)
    if group:
        yield group


def _covered(index, note, end):
    """同键连续片段能否覆盖指定终点。不能越过可听的休止。"""
    stop = note.start
    for n in _between(index[note.pitch], note.start - 0.09, end):
        if n.start > stop + 0.04:
            break
        stop = max(stop, n.end)
        if stop >= end - 0.04:
            return True
    return False


def _inner_end(note, voices, mid, side, strings):
    """新增内声若被复音槽切碎，按另外两声部共同收尾处核对短尾。"""
    ends = sorted(
        n.end
        for n in voices
        if n.pitch != note.pitch and 0.2 <= n.end - note.end <= 0.65
    )
    for stop, other in pairwise(ends):
        if other - stop > 0.08:
            continue
        # 必须有跨越切点的连续音。两个视角在切点一起重奏时不连。
        peer = _longest(side, note)
        if peer is None or peer.end < note.end + 0.08:
            break
        if all(_covered(ix, note, stop) for ix in (mid, side, strings)):
            return stop
    return note.end


def _inner_parts(track, anchors, wind, strings, mid, side):
    """同一和弦内补齐弱奏内声。只在已有圆号与多路起音共同支撑处启用。"""
    existing = notes_by_pitch(track.notes)
    sorted_notes = sorted(track.notes, key=lambda m: m.start)
    templates = []
    for group in _chords(anchors):
        voices = [n for n in group if 36 <= n.pitch <= 72]
        if len({n.pitch % 12 for n in voices}) < 3:
            continue
        leaders = [
            m
            for n in voices
            for m in _between(existing[n.pitch], n.start - 0.11, n.start + 0.32)
            if _longest(wind, n) and m.end - m.start >= 0.5
        ]
        start = group[0].start
        # 管乐与弦乐分轨共同检出了和弦，但整组内声被另一族的同度音挡住。
        simultaneous = _between(sorted_notes, start - 0.11, start + 0.11)
        shared = [n for n in voices if _longest(wind, n) and _longest(strings, n)]
        if not leaders and len(shared) >= 2 and len(simultaneous) >= 2:
            level = median(m.velocity for m in simultaneous)
            wanted = {
                n.pitch
                for n in shared
                if any(abs(n.pitch - m.pitch) <= 7 for m in simultaneous)
            }
        elif leaders:
            level = median(m.velocity for m in leaders)
            wanted = {
                n.pitch
                for n in voices
                if any(2 <= abs(m.pitch - n.pitch) <= 10 for m in leaders)
            }
        else:
            # 同一织体内的和弦再现。只借用已确认的音色，不复制音高、节奏或时值。
            current = {n.pitch for n in voices}
            matches = [
                (keys & current, v)
                for time, keys, v in templates
                if start - time <= 8.0 and len({p % 12 for p in keys & current}) >= 3
            ]
            if not matches or not _between(sorted_notes, start - 1.0, start + 1.0):
                continue
            wanted, level = matches[-1]
        added = []
        for n in voices:
            if n.pitch not in wanted:
                continue
            support = _longest(strings, n)
            if not support or support.end < n.start + 0.8 * (n.end - n.start):
                continue
            end = min(n.end, support.end)
            if support.end >= n.end - 0.04:
                extended = _inner_end(n, voices, mid, side, strings)
                if extended > n.end:
                    end = extended
            for m in existing[n.pitch]:
                if m.end > n.start:
                    end = min(end, m.start - 0.01)
                    break
            if end - n.start >= 0.72:
                added.append(
                    CanonicalNote(
                        n.pitch, n.start, end, max(1, min(65, round(level * 0.58)))
                    )
                )
        if leaders and added:
            templates.append((start, {m.pitch for m in leaders + added}, level))
        yield from added


def reconcile_sustains(tracks, mix, side, stems):
    """保持原先的声部划分，仅修复多路检测确认的持续区间。"""
    side_index = notes_by_pitch(side)
    mid_index = notes_by_pitch(mix)
    anchors = list(_anchors(mix, side_index, mid_index))
    if not anchors:
        return tracks
    by_pitch = notes_by_pitch(anchors)
    support = {role: notes_by_pitch(notes) for role, notes in stems.items()}
    result = []
    for tr in tracks:
        role = section(tr)
        if (
            role not in support
            or tr.pitch_bends
            or tr.control_changes
            or tr.program == 45
        ):
            result.append(tr)
            continue
        notes = []
        phrase = sorted(tr.notes, key=lambda n: n.start)
        for pitch, rows in notes_by_pitch(phrase).items():
            notes.extend(
                _repair_line(
                    rows,
                    by_pitch[pitch],
                    (mid_index, side_index, support[role]),
                    phrase,
                )
            )
        if role == "wind" and tr.program == 60 and "strings" in support:
            notes.extend(
                _inner_parts(
                    replace(tr, notes=notes),
                    anchors,
                    support["wind"],
                    support["strings"],
                    mid_index,
                    side_index,
                )
            )
        result.append(
            replace(tr, notes=sorted(notes, key=lambda n: (n.start, n.pitch)))
        )
    return result
