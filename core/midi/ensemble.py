"""对混音和管弦分轨分别复听，补入有双重起音证据的缺音。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from statistics import median

from .mix_evidence import Candidate
from .harmonics import partials
from .recovery import _index, _near
from .postprocess import (
    ORCHESTRAL_WIND_PROGRAMS,
    ORCHESTRAL_STRING_PROGRAMS,
    in_instrument_range,
)
from .schema import CanonicalNote, CanonicalTrack


def section(track):
    """仅选择启用的真实管弦声部，不让同一分轨的钟琴、竖琴等触发补音。"""
    if track.default_muted or track.is_drum:
        return None
    if track.role == "wind" and track.program in ORCHESTRAL_WIND_PROGRAMS:
        return "wind"
    if track.role == "strings" and track.program in ORCHESTRAL_STRING_PROGRAMS:
        return "strings"
    return None


def has_ensemble(tracks):
    counts = defaultdict(int)
    for track in tracks:
        counts[section(track)] += len(track.notes)
    return counts["wind"] >= 80 and counts["strings"] >= 60


class _Timeline:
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

    def gap_end(self, n):
        starts = self.starts[n.pitch]
        k = bisect_right(starts, n.start + 0.08)
        if k and (
            starts[k - 1] >= n.start - 0.08 or self.ends[n.pitch][k - 1] > n.start
        ):
            return n.start
        return starts[k] - 0.01 if k < len(starts) else float("inf")


def _support(notes):
    index = defaultdict(list)
    for n in sorted(notes, key=lambda n: n.start):
        index[n.pitch].append(n)
    return index


def _match(index, n):
    seq = index.get(n.pitch, ())
    pos = bisect_left(seq, n.start - 0.08, key=lambda x: x.start)
    hits = []
    while pos < len(seq) and seq[pos].start <= n.start + 0.08:
        hits.append(seq[pos])
        pos += 1
    return min(hits, key=lambda x: abs(x.start - n.start), default=None)


def _wind_dynamics(track, wave, mix_idx, wind):
    """仅对两次独立检测均未支持，且本轨谐波很弱的音符柔化力度。"""
    uncertain = [
        n for n in track.notes if not _near(mix_idx, n, 0.1) and not _match(wind, n)
    ]
    if not uncertain or wave is None or track.pitch_bends:
        return track

    def strength(z):
        return z[:3].sum() / max(1e-6, z[6])

    gains = {}
    # 采两次以保护慢起音。单独的低音量不构成串音证据。
    attack = partials(wave, uncertain, 0.055)
    body = partials(wave, uncertain, 0.145)
    for n, a, b in zip(uncertain, attack, body):
        if n.end - n.start < 0.145:
            b = a

        ratio = max(strength(a), strength(b))
        if ratio < 0.16:
            gains[id(n)] = 0.55 + 0.45 * ratio / 0.16
    return replace(
        track,
        notes=[
            replace(n, velocity=max(1, round(n.velocity * gains[id(n)])))
            if id(n) in gains
            else n
            for n in track.notes
        ],
    )


def _wind_anchors(wave, notes):
    """近似纯音的旋律也会分到管乐。保留原音，但不据此新增管乐声部。"""
    if wave is None:
        return notes
    spectrum = partials(wave, notes)
    return [
        n
        for n, z in zip(notes, spectrum)
        if z[1] + z[2] > 0.1 * z[0] and sum(z[:3]) > 0.08 * z[6]
    ]


def _restrike(track, role, mix_index, support, anchors, occupied, lanes):
    """按独立检测到的同键连击拆分长音。首音、音尾、力度和原有齐奏保持不变。"""
    other = support["strings" if role == "wind" else "wind"]
    result = []
    for note in track.notes:
        primary = mix_index.get(note.pitch, ())
        if (
            note.end - note.start < 0.2
            or not _match(mix_index, note)
            or not _match(support[role], note)
        ):
            result.append(note)
            continue
        first = bisect_left(primary, note.start + 0.1, key=lambda n: n.start)
        start = note.start
        for j in range(first, len(primary)):
            hit = primary[j]
            if hit.start > note.end - 0.09:
                break
            if (
                hit.start - start < 0.1
                or hit.confidence < 0.45
                or hit.end - hit.start < 0.07
            ):
                continue
            if not occupied.single_voice(hit.pitch, hit.start) or _match(other, hit):
                continue
            # 任一检测通道另有延续声部时，两种解释都成立，避免把长音剪断。
            if any(lane.crosses(hit.pitch, hit.start) for lane in lanes):
                continue
            peer = _match(support[role], hit)
            if (
                peer is None
                or abs(peer.start - hit.start) > 0.05
                or peer.end - peer.start < 0.07
            ):
                continue
            if role == "wind" and peer not in anchors:
                continue
            result.append(replace(note, start=start, end=hit.start - 0.005))
            start = hit.start
        result.append(replace(note, start=start) if start != note.start else note)
    if len(result) == len(track.notes):
        return track
    return replace(track, notes=sorted(result, key=lambda n: (n.start, n.pitch)))


def review_ensemble(
    tracks: list[CanonicalTrack],
    mix: list[Candidate],
    stems: dict[str, list[Candidate]],
    wind_wave=None,
):
    """检测器的第二复音槽可能重复报告同键，同一瞬间只补一次。"""
    if not mix or not all(stems.get(role) for role in ("wind", "strings")):
        return tracks
    active = [tr for tr in tracks if not tr.default_muted and not tr.is_drum]
    timeline = _Timeline(n for tr in active for n in tr.notes)
    support = {role: _support(notes) for role, notes in stems.items()}
    wind_anchors = set(_wind_anchors(wind_wave, stems["wind"]))
    mix_idx = _index((n.pitch, n.start) for n in mix)
    result = [
        _wind_dynamics(tr, wind_wave, mix_idx, support["wind"])
        if section(tr) == "wind"
        else tr
        for tr in tracks
    ]
    # 邻近声部同时提供音色和力度参考。保留原声部，不增加额外 MIDI 通道。
    mix_support = _support(mix)
    mix_timeline = _Timeline(mix)
    stem_timelines = {role: _Timeline(notes) for role, notes in stems.items()}
    instruments = defaultdict(list)
    for i, tr in enumerate(result):
        role = section(tr)
        if (
            role
            and not tr.pitch_bends
            and not any(c.number == 64 for c in tr.control_changes)
        ):
            anchors = _wind_anchors(wind_wave, tr.notes) if role == "wind" else tr.notes
            instruments[role].extend((n.start, n.pitch, i, n.velocity) for n in anchors)
            result[i] = _restrike(
                tr,
                role,
                mix_support,
                support,
                wind_anchors,
                timeline,
                (mix_timeline, stem_timelines[role]),
            )
    for seq in instruments.values():
        seq.sort()
    additions = defaultdict(list)
    previous = {}
    for n in sorted(mix, key=lambda n: n.start):
        if n.confidence < 0.45 or n.end - n.start < 0.07:
            continue
        limit = timeline.gap_end(n)
        if limit - n.start < 0.07:
            continue
        hits = [(role, _match(index, n)) for role, index in support.items()]
        hits = [(role, hit) for role, hit in hits if hit and hit.end - n.start >= 0.07]
        if len(hits) != 1:
            continue
        role, hit = hits[0]
        if role == "wind" and hit not in wind_anchors:
            continue
        # 管弦归属还需同族乐句在场。冲突音和孤立进入不自动配器。
        seq = instruments[role]
        left = bisect_left(seq, (n.start - 1.5,))
        right = bisect_left(seq, (n.start + 1.5,))
        if right - left < 2:
            continue
        local = [
            row
            for row in seq[left:right]
            if abs(row[1] - n.pitch) <= 12
            and in_instrument_range(result[row[2]].program, n.pitch)
        ]
        if not local:
            continue
        prev = previous.get(n.pitch)
        if prev and n.start - prev.start < 0.08:
            continue
        if prev:
            prev.end = min(prev.end, n.start - 0.005)
        _, _, target, _ = min(
            local, key=lambda x: abs(x[1] - n.pitch) + 4 * abs(x[0] - n.start)
        )
        velocity = round(median(v for _, _, _, v in local) * 0.72)
        note = CanonicalNote(
            n.pitch, n.start, min(n.end, hit.end, limit), max(1, min(85, velocity))
        )
        additions[target].append(note)
        previous[n.pitch] = note
    for i, extra in additions.items():
        tr = result[i]
        result[i] = replace(
            tr, notes=sorted(tr.notes + extra, key=lambda n: (n.start, n.pitch))
        )
    return result
