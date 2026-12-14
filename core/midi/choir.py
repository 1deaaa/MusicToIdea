"""用人声分轨中的重复复音起音辨认合唱，保护独唱和局部滑音。"""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence

import numpy as np

from .schema import CanonicalNote


VOCAL_ROLES = frozenset({"vocals", "lead_vocals", "backing_vocals"})


def audible_candidates(candidates, vocal, mix):
    """在 16 kHz 同步信号上排除比原曲低 40 dB 以上的残余起音。"""
    for note in candidates:
        start = max(0, round(note.start * 16000))
        end = min(len(vocal), len(mix), start + 1600)
        if end <= start:
            yield note
            continue
        voice = vocal[start:end]
        reference = mix[start:end]
        if np.dot(voice, voice) >= 1e-4 * np.dot(reference, reference):
            yield note


def vocal_onset_groups(notes: Iterable[CanonicalNote]) -> list[list[CanonicalNote]]:
    """合并同一发音的近邻起音，同键的两个预测槽只计一次。"""
    groups: list[list[CanonicalNote]] = []
    for note in sorted(notes, key=lambda n: n.start):
        if note.end - note.start < 0.06:
            continue
        if not groups or note.start - groups[-1][0].start > 0.045:
            groups.append([])
        if not any(n.pitch == note.pitch for n in groups[-1]):
            groups[-1].append(note)
    return groups


def resolve_vocal_phrases(
    mono: Sequence[CanonicalNote], candidates: Iterable[CanonicalNote],
) -> list[CanonicalNote]:
    """仅在成组复音反复出现且单旋律漏音或失配时采用多声部解码。"""
    groups = vocal_onset_groups(candidates)
    chord_count = sum(len(group) > 1 for group in groups)
    if chord_count < 3 or chord_count * 6 < len(groups):
        return list(mono)
    lead = sorted(mono, key=lambda n: n.start)
    starts = [n.start for n in lead]
    matched: set[int] = set()
    for group in groups:
        for n in group:
            lo = bisect_left(starts, n.start - 0.12)
            hi = bisect_right(starts, n.start + 0.12)
            for i in range(lo, hi):
                if lead[i].pitch == n.pitch and i not in matched:
                    matched.add(i)
                    break
    # 按音高和起音一致率保护专精引擎表现稳定的主唱。
    if lead and len(matched) * 3 >= len(lead) * 2:
        return lead
    attacks = [g[0].start for g in groups]
    replaced: set[int] = set()
    additions = []
    for group, t in zip(groups, attacks):
        # 滑窗随乐句移动，不在固定切片边缘截断长音。
        window = groups[bisect_left(attacks, t - 5.0):bisect_right(attacks, t + 5.0)]
        lo, hi = bisect_left(starts, t - 5.0), bisect_right(starts, t + 5.0)
        if sum(len(g) for g in window) < 1.5 * (hi - lo):
            continue
        if sum(len(g) > 1 for g in window) < 2:
            continue
        # 独唱已覆盖的起音保留其时值，只替换在同一音节上明显失配的音。
        nearby = range(bisect_left(starts, t - 0.09), bisect_right(starts, t + 0.09))
        if len(group) >= 2:
            replaced.update(i for i in nearby if i not in matched)
        for n in group:
            if not any(lead[i].pitch == n.pitch for i in nearby):
                additions.append(n)
    kept = [n for i, n in enumerate(lead) if i not in replaced]
    return sorted(kept + additions, key=lambda n: (n.start, n.pitch))
