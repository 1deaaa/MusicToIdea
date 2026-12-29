"""以速写声部为线索，在联合谱中寻找被分到其他音轨的连续演奏。"""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .features import align


def _targets(notes, guide, roles):
    """生成换色建议。速写只投票，不复制其音符、时间或力度。"""
    paired = align(guide, notes, 0.074)
    families = notes[:, 3].astype(int) // 8
    groups = {int(i): np.flatnonzero(notes[:, 4] == i) for i in np.unique(notes[:, 4])}
    for track in np.unique(guide[:, 4]):
        seq = np.flatnonzero(guide[:, 4] == track)
        if len(seq) < 12:
            continue
        matched = np.array([paired[j] for j in seq if j in paired], dtype=int)
        if len(matched) < max(9, 0.27 * len(seq)):
            continue
        votes = families[matched]
        program = int(guide[seq[0], 3])
        target = program // 8
        # 速写常用颤弓表示整组弦乐。仅在密集和弦和分轨弦乐共同支持时归为合奏。
        ensemble = (
            program == 44
            and len(matched) >= 80
            and (np.diff(guide[seq, 0]) < 0.055).mean() > 0.24
            and np.isin(votes, [5, 6]).mean() >= 0.47
        )
        if ensemble:
            program, target = 48, 6
        support = np.count_nonzero(votes == target)
        strong = support >= 0.6 * len(votes)
        if not (
            ensemble
            or target in (2, 7, 8, 9)
            or (target == 1 and strong)
            or program == 40
            or (target == 3 and support > 0.9 * len(votes))
        ):
            continue

        for i in np.unique(notes[matched, 4]).astype(int):
            ids = groups[i]
            source = families[ids[0]]
            role = roles[i]
            if source in (target, 4, 7, 8, 9) or role in ("guitar", "bass"):
                continue
            hits = matched[notes[matched, 4] == i]
            if ensemble:
                if (
                    role == "piano"
                    or source not in (0, 2, 5)
                    or len(hits) < max(6, 0.35 * len(ids))
                ):
                    continue
                if source == 2 and (votes == 2).mean() > 0.2:
                    continue
            elif target == 3:
                if source != 11 or len(hits) < 3:
                    continue
            elif program == 40:
                # 仅处理其他伴奏中误标为钢琴或合奏的独奏，不抢已有弦乐组。
                if not (
                    role == "other"
                    and source in (0, 6)
                    and not np.any(guide[:, 3] == 44)
                    and (votes == 0).mean() > 0.5
                    and 2 <= support < 0.15 * len(votes)
                ):
                    continue
            elif strong:
                if role == "piano" and len(hits) > 0.2 * len(votes):
                    continue
            elif not (
                (
                    target in (8, 9)
                    and source in (6, 10, 11)
                    and role != "piano"
                    and len(hits) >= max(8, 0.65 * len(ids))
                )
                or (
                    target in (2, 8, 9)
                    and support >= max(7, 0.2 * len(votes))
                    and len(hits) < 0.2 * len(votes)
                )
            ):
                continue

            selected = ids if len(hits) >= 0.6 * len(ids) else hits
            if ensemble and len(hits) > 0.4 * len(ids):
                # 补齐相邻的合奏音，保留速写另行确认的小提琴独奏。
                selected = [
                    j
                    for j in ids
                    if np.any(
                        (abs(notes[hits, 0] - notes[j, 0]) <= 0.6)
                        & (abs(notes[hits, 1] - notes[j, 1]) <= 12)
                    )
                ]
            for j in selected:
                if (
                    ensemble
                    and source == 5
                    and np.any(
                        (guide[:, 3] == 40)
                        & (guide[:, 1] == notes[j, 1])
                        & (abs(guide[:, 0] - notes[j, 0]) < 0.08)
                    )
                ):
                    continue
                yield j, program


def indexed_events(tracks):
    """在声部事件末尾附上原音符下标，便于保留演奏。"""
    return sorted(
        (n.start, n.pitch, n.end, t.program, i, n.velocity, j)
        for i, t in enumerate(tracks)
        if not t.is_drum and not t.default_muted
        for j, n in enumerate(t.notes)
    )


def reconnect(tracks, guide, cancel):
    """对新谱重新分组。保持原音符对象，跨窗口检查同音齐奏和相互冲突的建议。"""
    events = indexed_events(tracks)
    if not events:
        return 0
    notes = np.asarray(events, dtype=float)
    roles = [t.role for t in tracks]
    votes = defaultdict(set)
    for start in range(0, int(notes[-1, 0]) + 1, 30):
        if cancel:
            cancel()
        lo, hi = np.searchsorted(notes[:, 0], [start, start + 30])
        g = guide[(guide[:, 0] >= start) & (guide[:, 0] < start + 30)]
        for j, program in _targets(notes[lo:hi], g, roles):
            votes[lo + j].add(program)
    chosen = {i: next(iter(v)) for i, v in votes.items() if len(v) == 1}
    return reassign(tracks, events, chosen)


def connect_wind_chords(tracks, guide, winds):
    """只接回和新补管乐同拍、同音区且速写也认领的伴奏音。"""
    if not winds:
        return 0
    events = indexed_events(tracks)
    notes = np.asarray(events, dtype=float)
    votes = defaultdict(set)
    velocity_caps = {}
    for wind in winds:
        # 原伴奏力度可能是新长笛声部的两倍。只压住超出该声部重音的部分。
        if wind.program == 73:
            velocity_caps[73] = round(np.percentile([n.velocity for n in wind.notes], 95))
        anchors = np.array([(n.start, n.pitch) for n in wind.notes])
        line = guide[guide[:, 3] == wind.program]
        # 只匹配补音所在的窗口，避免长曲同音匹配矩阵过大。
        for block in np.unique(anchors[:, 0] // 30):
            start = block * 30
            lo, hi = np.searchsorted(notes[:, 0], [start, start + 30])
            local = line[(line[:, 0] >= start) & (line[:, 0] < start + 30)]
            for i, j in align(local, notes[lo:hi], .07).items():
                t, pitch = local[i, :2]
                source = tracks[events[lo + j][4]]
                if source.role != "other" or source.program // 8 in (4, wind.program // 8):
                    continue
                if np.any((abs(anchors[:, 0] - t) < .15) & (abs(anchors[:, 1] - pitch) < 12)):
                    votes[lo + j].add(wind.program)
    chosen = {i: next(iter(v)) for i, v in votes.items() if len(v) == 1}
    return reassign(tracks, events, chosen, velocity_caps=velocity_caps)


def reassign(tracks, events, chosen, *, velocity_caps=None):
    """过滤可能合并齐奏的建议，再修改新谱中的轨道。"""
    if not chosen:
        return 0

    # 不能把两个齐奏乐器并为一个，即使另一个也提出了换色建议。
    by_pitch = defaultdict(list)
    for i, (time, pitch, *_) in enumerate(events):
        recent = [j for j in by_pitch[pitch] if time - events[j][0] <= 0.07]
        for j in recent:
            a, b = events[i][3] // 8, events[j][3] // 8
            if a == b:
                continue
            if i in chosen and chosen[i] // 8 == b:
                chosen.pop(i)
            if j in chosen and chosen[j] // 8 == a:
                chosen.pop(j)
            if i in chosen and j in chosen and chosen[i] // 8 == chosen[j] // 8:
                chosen.pop(i)
                chosen.pop(j)
        by_pitch[pitch] = [*recent, i]

    changes = defaultdict(dict)
    for index, program in chosen.items():
        _, _, _, _, track, _, note = events[index]
        changes[track][note] = program
    for i, programs in changes.items():
        track = tracks[i]
        groups = defaultdict(list)
        for j, note in enumerate(track.notes):
            target = programs.get(j, track.program)
            if target != track.program and velocity_caps and target in velocity_caps:
                note = replace(note, velocity=min(note.velocity, velocity_caps[target]))
            groups[target].append(note)
        original = groups.pop(track.program, [])
        if original:
            tracks[i] = replace(track, notes=original)
        for program, part in groups.items():
            new = replace(
                track, notes=part, program=program, name=f"声部衔接 GM {program + 1}"
            )
            if original:
                tracks.append(new)
            else:
                tracks[i] = new
                original = part
    return len(chosen)
