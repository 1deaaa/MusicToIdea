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


def _recovered_velocity(note, program, direct, crossing=False):
    """独立原声证据不足或有同度持续音时，退到伴奏层。"""
    gain = .75 if direct else .53
    if crossing:
        gain *= .76
    if program in (26, 80, 81):
        gain *= .8
    return max(1, min(85, round(note.velocity * gain)))


def _restore_rhythm_guitar(stems, result, active, mix):
    """仅复核本次合谱把整条吉他静音的情形。持续扫弦不能按零散补音处理。"""
    sources = [t for t in stems if t.role == "guitar" and not t.is_drum]
    guitars = [(i, t) for i, t in enumerate(result) if t.role == "guitar" and not t.is_drum]
    if len(sources) != 1 or len(guitars) != 1 or sources[0].default_muted:
        return False
    i, track = guitars[0]
    source = sources[0]
    if (not track.default_muted or not 24 <= track.program <= 31 or source.program != track.program
            or len(track.notes) != len(source.notes) or len(track.notes) < 48):
        return False
    # 合谱可改变力度。音符本身须逐个对应，避免解开手动静音或拼接后的参考轨。
    if any((a.pitch, a.start, a.end) != (b.pitch, b.start, b.end)
           for a, b in zip(source.notes, track.notes)):
        return False
    # 同度起音本来就会被逐音恢复排除。极少与其他声部齐奏时，沿用精度更高的逐音确认。
    if sum(has_onset(active, n, .08) for n in track.notes) < .05 * len(track.notes):
        return False
    groups = []
    for note in sorted(track.notes, key=lambda n: n.start):
        if not groups or note.start - groups[-1][0].start > .05:
            groups.append([])
        groups[-1].append(note)
    chords = [g for g in groups if len({n.pitch for n in g}) >= 3]
    if len(chords) < .5 * len(groups):
        return False
    # 其他声部已覆盖的音不能证明吉他存在。独立证据跨段成立后才保留整把吉他的齐奏。
    confirmed = [g[0].start for g in chords if len({
        n.pitch for n in g if has_onset(mix, n, .08) and not has_onset(active, n, .08)
    }) >= 2]
    if len(confirmed) * 3 < len(chords) or len({int(t) for t in confirmed}) < 16:
        return False
    # 用合谱时已按分轨响度均衡的力度，避免扫弦恢复后突然压过主旋律。
    notes = [replace(n, velocity=_recovered_velocity(n, track.program, has_onset(mix, n, .08)))
             for n in track.notes]
    result[i] = replace(track, notes=notes, default_muted=False, aux_reason="")
    return True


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
    if _restore_rhythm_guitar(stems, result, active, mix):
        guitar = index_onsets((n.pitch, n.start) for t in result if t.role == "guitar" and not t.is_drum
                              for n in t.notes)
        missing = [(i, n) for i, n in missing if not has_onset(guitar, n, .08)]
    # 八度歧义只允许在同一原轨已多次确认的重复乐句内补缺。
    confirmed = defaultdict(list)
    for i, n in missing:
        if has_onset(mix, n, 0.08):
            confirmed[i, n.pitch].append(n.start)
    for times in confirmed.values():
        times.sort()
    # 补音保留来源音色，独立于原轨的静音状态及演奏曲线。弦乐/管乐复核只使用原始声部。
    recovered: dict[int, CanonicalTrack] = {}
    sounding = PitchTimeline(n for tr in result if not tr.is_drum and not tr.default_muted for n in tr.notes)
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
        velocity = _recovered_velocity(n, source.program, direct, sounding.crosses(n.pitch, n.start))
        note = replace(n, velocity=velocity)
        recovered[i].notes.append(note)
        previous[n.pitch] = note
    result.extend(recovered.values())
    return result
