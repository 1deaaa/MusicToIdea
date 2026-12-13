"""总谱合并时用独立混音起音证据找回遗漏音符。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from typing import Callable, Iterable, Sequence

from .schema import CanonicalNote, CanonicalTrack

Onsets = Iterable[tuple[int, float]]


class PitchTimeline:
    """按音高索引已发声区间，前缀最大音尾覆盖同音交叠及长踏音。"""

    def __init__(self, notes):
        self.starts = defaultdict(list)
        self.ends = defaultdict(list)
        self.releases = defaultdict(list)
        for n in sorted(notes, key=lambda n: n.start):
            self.starts[n.pitch].append(n.start)
            self.releases[n.pitch].append(n.end)
            ends = self.ends[n.pitch]
            ends.append(max(n.end, ends[-1] if ends else 0))

        for releases in self.releases.values():
            releases.sort()

    def single_voice(self, pitch, time):
        """同一音高在切分点前后只能有一条持续声部，防止重复分割齐奏。"""
        starts = bisect_right(self.starts[pitch], time + 0.08)
        releases = bisect_right(self.releases[pitch], time - 0.08)
        return starts - releases == 1

    def crosses(self, pitch, time):
        """检查较早开始的同音声部是否明显越过新起点。"""
        k = bisect_left(self.starts[pitch], time - 0.08)
        return k > 0 and self.ends[pitch][k - 1] > time + 0.06

    def overlaps(self, pitch, start, end):
        """同音是否在指定开区间内发声。"""
        k = bisect_left(self.starts[pitch], end)
        return k > 0 and self.ends[pitch][k - 1] > start

    def gap_end(self, n):
        starts = self.starts[n.pitch]
        k = bisect_right(starts, n.start + 0.08)
        if k and (
            starts[k - 1] >= n.start - 0.08 or self.ends[n.pitch][k - 1] > n.start
        ):
            return n.start
        return starts[k] - 0.01 if k < len(starts) else float("inf")


def index_onsets(events: Onsets) -> dict[int, list[float]]:
    result = defaultdict(list)
    for pitch, start in events:
        result[pitch].append(start)
    for starts in result.values():
        starts.sort()
    return result


def has_onset(index, note: CanonicalNote, tolerance: float) -> bool:
    times = index.get(note.pitch, ())
    i = bisect_left(times, note.start - tolerance)
    return i < len(times) and times[i] <= note.start + tolerance


def recover_missing(
    stems: Sequence[CanonicalTrack],
    merged: Sequence[CanonicalTrack],
    evidence: Callable[[], Onsets],
) -> list[CanonicalTrack]:
    """只恢复合并时消失且原曲同音高起音支持的事件，保留原轨供单独核对。"""
    active = index_onsets(
        (n.pitch, n.start) for tr in merged if not tr.is_drum and not tr.default_muted for n in tr.notes
    )
    missing = [
        (i, n) for i, tr in enumerate(stems)
        if not tr.is_drum and not tr.default_muted and tr.role != "drums"
        for n in tr.notes if not has_onset(active, n, 0.08)
    ]
    result = list(merged)
    if not missing:
        return result

    mix = index_onsets(evidence())
    # 八度歧义只允许在同一原轨已多次确认的重复乐句内补缺。
    confirmed = defaultdict(list)
    for i, n in missing:
        if has_onset(mix, n, 0.08):
            confirmed[i, n.pitch].append(n.start)
    for times in confirmed.values():
        times.sort()
    # 补音保留来源音色，独立于原轨的静音状态及演奏曲线。弦乐/管乐复核只使用原始声部。
    recovered: dict[int, CanonicalTrack] = {}
    sounding = PitchTimeline(n for tr in merged if not tr.is_drum and not tr.default_muted for n in tr.notes)
    previous = {}
    for i, n in sorted(missing, key=lambda pair: (pair[1].start, pair[1].pitch, -pair[1].velocity)):
        direct = has_onset(mix, n, 0.08)
        if not direct:
            times = confirmed[i, n.pitch]
            count = bisect_right(times, n.start + 2) - bisect_left(times, n.start - 2)
            if count < 2 or not has_onset(mix, replace(n, pitch=n.pitch + 12), 0.08):
                continue
        prev = previous.get(n.pitch)
        if prev is not None:
            if n.start - prev.start < 0.035:
                continue
            prev.end = min(prev.end, n.start)
        source = stems[i]
        if i not in recovered:
            recovered[i] = CanonicalTrack(f"补音 · {source.name}", program=source.program,
                                          role="recovered", source_engine="consensus")
        # 同度持续音上的新攻击与仅有八度支持的音容易过亮，保留音型并退到背景。
        gain = 0.75 if direct else 0.53
        if sounding.crosses(n.pitch, n.start):
            gain *= 0.76
        if source.program in (26, 80, 81):
            gain *= 0.8
        note = replace(n, velocity=max(1, min(85, round(n.velocity * gain))))
        recovered[i].notes.append(note)
        previous[n.pitch] = note
    result.extend(recovered.values())
    return result
