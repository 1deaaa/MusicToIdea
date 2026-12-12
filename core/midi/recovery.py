"""总谱合并时用独立混音起音证据找回遗漏音符。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from typing import Callable, Iterable, Sequence

from .schema import CanonicalNote, CanonicalTrack

Onsets = Iterable[tuple[int, float]]


def _index(events: Onsets) -> dict[int, list[float]]:
    result = defaultdict(list)
    for pitch, start in events:
        result[pitch].append(start)
    for starts in result.values():
        starts.sort()
    return result


def _near(index, note: CanonicalNote, tolerance: float) -> bool:
    times = index.get(note.pitch, ())
    i = bisect_left(times, note.start - tolerance)
    return i < len(times) and times[i] <= note.start + tolerance


def recover_missing(
    stems: Sequence[CanonicalTrack],
    merged: Sequence[CanonicalTrack],
    evidence: Callable[[], Onsets],
) -> list[CanonicalTrack]:
    """只恢复合并时消失且原曲同音高起音支持的事件，保留原轨供单独核对。"""
    active = _index(
        (n.pitch, n.start) for tr in merged if not tr.is_drum and not tr.default_muted for n in tr.notes
    )
    missing = [
        (i, n) for i, tr in enumerate(stems)
        if not tr.is_drum and not tr.default_muted and tr.role != "drums"
        for n in tr.notes if not _near(active, n, 0.08)
    ]
    result = list(merged)
    if not missing or sum(not tr.is_drum for tr in merged) >= 15:
        return result

    mix = _index(evidence())
    # 八度歧义只允许在同一原轨已多次确认的重复乐句内补缺。
    confirmed = defaultdict(list)
    for i, n in missing:
        if _near(mix, n, 0.08):
            confirmed[i, n.pitch].append(n.start)
    for times in confirmed.values():
        times.sort()
    recovered = CanonicalTrack("Recovered notes", program=0, role="recovered", source_engine="consensus")
    previous = {}
    for i, n in sorted(missing, key=lambda pair: (pair[1].start, pair[1].pitch, -pair[1].velocity)):
        if not _near(mix, n, 0.08):
            times = confirmed[i, n.pitch]
            count = bisect_right(times, n.start + 2) - bisect_left(times, n.start - 2)
            if count < 2 or not _near(mix, replace(n, pitch=n.pitch + 12), 0.08):
                continue
        prev = previous.get(n.pitch)
        if prev is not None:
            if n.start - prev.start < 0.035:
                continue
            prev.end = min(prev.end, n.start)
        note = replace(n, velocity=max(1, min(85, round(n.velocity * 0.75))))
        recovered.notes.append(note)
        previous[n.pitch] = note
    if recovered.notes:
        result.append(recovered)
    return result
