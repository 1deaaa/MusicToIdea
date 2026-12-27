"""利用整曲速写把拆散的乐句接回同一音色。"""

from collections import Counter, defaultdict

import numpy as np

from .features import align

# 钢琴、吉他和弦乐常被速写当作兜底音色，不据此合并其他声部。
_DISTINCT_FAMILIES = {1, 2, 7, 8, 9, 10}


def fragment_programs(notes, guide):
    """以现有音色为锚，合并被拆到多轨的声部。返回原轨序号到 GM 编号的建议。"""
    matches = align(notes, guide, 0.068)
    groups = defaultdict(list)
    for track in np.unique(notes[:, 4]):
        ids = np.flatnonzero(notes[:, 4] == track)
        source = int(notes[ids[0], 3] // 8)
        if source == 4 or len(ids) < 4:
            continue
        votes = Counter(int(guide[matches[i], 3]) for i in ids if i in matches)
        families = Counter()
        for program, count in votes.items():
            families[program // 8] += count
        if not families:
            continue
        target, count = families.most_common(1)[0]
        if target not in _DISTINCT_FAMILIES or count < max(
            4, 0.35 * len(ids), 0.64 * votes.total()
        ):
            continue
        groups[target].append((int(track), source, votes))

    suggestions = {}
    for target, tracks in groups.items():
        if len({source for _, source, _ in tracks}) < 2:
            continue
        programs = Counter()
        for _, _, votes in tracks:
            for program, count in votes.items():
                if program // 8 == target:
                    programs[program] += count
        if programs.total() < 16 or np.sum(notes[:, 3] // 8 == target) < 5:
            continue
        program = programs.most_common(1)[0][0]
        for track, source, _ in tracks:
            if source not in (0, target):
                suggestions[track] = program
    return suggestions


def _phrases(notes, indices):
    """按时间分组，避免把相距太远的两段演奏一起换色。"""
    gaps = np.diff(notes[indices, 0])
    return np.split(indices, np.flatnonzero(gaps > 0.7) + 1)


def phrase_programs(notes, guide, event, tone, phrase):
    n = len(notes)
    own = notes[:, 3].astype(int) // 8
    programs = notes[:, 3].astype(int)
    family = np.full(n, -1)
    target = np.full(n, -1)
    # 同音齐奏不能为换色投票。速写本身也须对这个起音有唯一归属。
    twins = (abs(notes[:, 0, None] - notes[:, 0]) < 0.068) & (
        notes[:, 1, None] == notes[:, 1]
    )
    ambiguous = twins.sum(1) > 1
    for i, j in align(notes, guide, 0.06).items():
        if ambiguous[i]:
            continue
        if (
            np.sum(
                (abs(guide[:, 0] - notes[i, 0]) < 0.062) & (guide[:, 1] == notes[i, 1])
            )
            != 1
        ):
            continue
        target[i] = int(guide[j, 3])
        family[i] = target[i] // 8
    confidence = 0.35 * (phrase + tone[:n]) + 0.3 * event[:n]
    conflicts = np.flatnonzero((family >= 0) & (family != own))
    for f in np.unique(family[conflicts]):
        for ids in _phrases(notes, conflicts[family[conflicts] == f]):
            if len(ids) < 3:
                continue
            new = confidence[ids, f]
            old = confidence[ids, own[ids]]
            if new.mean() < 0.4 or (new - old).mean() < 0.15:
                continue
            moved = ids[(old < 0.48) & (new - old > -0.12)]
            programs[moved] = target[moved]

    # 先看整句，再看局部。避免仅因一个重音改变连续声部。
    for track in np.unique(notes[:, 4]):
        for ids in _phrases(notes, np.flatnonzero(notes[:, 4] == track)):
            moved = ids[programs[ids] // 8 != own[ids]]
            if not len(moved):
                continue
            program, count = Counter(programs[moved]).most_common(1)[0]
            if count >= max(3, len(ids) * 0.44):
                programs[ids] = program
                continue
            for j in moved:
                near = ids[
                    (abs(notes[ids, 0] - notes[j, 0]) <= 0.62)
                    & (abs(notes[ids, 1] - notes[j, 1]) <= 12)
                ]
                supporters = programs[near] // 8 == program // 8
                if len(near) >= 2 and supporters.sum() < 2:
                    programs[j] = int(notes[j, 3])
                elif (
                    len(near) >= 3
                    and supporters.mean() >= 0.5
                    and confidence[near, program // 8].mean() > 0.25
                ):
                    programs[near[~ambiguous[near]]] = program
    # 归位后也要给已经存在的同音齐奏保留独立音色。
    for j in np.flatnonzero(ambiguous & (programs != notes[:, 3])):
        if np.any(twins[j] & (own == programs[j] // 8)):
            programs[j] = int(notes[j, 3])
    return programs
