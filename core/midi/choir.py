"""用人声分轨中的重复复音起音辨认合唱，保护独唱和局部滑音。"""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import pairwise
from statistics import median

import numpy as np

from .accompaniment import pair_onsets
from .schema import CanonicalNote, CanonicalTrack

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


def _lower_interval(high, low):
    return 3 <= high.pitch - low.pitch <= 5


def vocal_bleed_anchors(notes: Sequence[CanonicalNote]) -> Sequence[CanonicalNote]:
    """总人声的响度主要来自主唱，不能据此认定较轻的下声部盖住了同音伴奏。"""
    ordered = sorted(notes, key=lambda n: n.start)
    starts = [n.start for n in ordered]
    lead = []
    for n in ordered:
        left = bisect_left(starts, n.start - .08)
        right = bisect_right(starts, n.start)
        if any(_lower_interval(v, n) and v.end >= n.end and n.velocity <= .7 * v.velocity
               for v in ordered[left:right]):
            continue
        # 仍有独立复音时，不能假设整轨只有一个主唱。
        if lead and lead[-1].end > n.start:
            return notes
        lead.append(n)
    return lead


def _duet_strength(wave, high, low):
    """在共同发声的中段找两个音各自的谱峰，避开换字的瞬态。"""
    start, end = max(high.start, low.start), min(high.end, low.end)
    sr = 16000
    center = round((start + end) * sr / 2)
    half = round(min(.05, (end - start) * .45) * sr)
    frame = wave[center - half:center + half]
    if len(frame) < .07 * sr or np.max(np.abs(frame)) < 1e-5:
        return 0.
    spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)), 4096))
    peak = spectrum.max()

    def strength(pitch):
        fundamental = 440 * 2 ** ((pitch - 69) / 12) * 4096 / sr
        best = 0.
        for harmonic in (1, 2, 3):
            k = harmonic * fundamental
            radius = max(2, k * .034)
            left, right = round(k - radius), round(k + radius)
            if left < 3 or right + 3 >= len(spectrum):
                continue
            value = spectrum[left:right + 1].max()
            if value >= 1.2 * max(spectrum[left - 3], spectrum[right + 3]):
                best = max(best, value)
        return best

    return min(strength(high.pitch), strength(low.pitch)) / max(peak, 1e-8)


def lower_harmonies(track: CanonicalTrack, candidates, wave_16k) -> list[CanonicalNote]:
    """主旋律稳定时保留同起同收的下方和声，允许乐句中间缺一个字。"""
    from .postprocess import in_instrument_range

    lead = track.notes
    if not lead or any(a.end > b.start for a, b in pairwise(lead)):
        return []
    groups = vocal_onset_groups(candidates)
    lower = {}
    crowded = []
    for group in groups:
        if len(group) > 2:
            crowded.append(group[0].start)
        elif len(group) == 2:
            low, high = sorted(group, key=lambda n: n.pitch)
            if _lower_interval(high, low) and abs(high.end - low.end) < .14:
                lower[id(high)] = low
    if not lower:
        return []
    pairs = pair_onsets(lead, [n for group in groups for n in group], .08)
    if len(pairs) * 3 < len(lead) * 2:
        return []

    phrases = []
    previous = None
    for i, guide in sorted(pairs.items()):
        high, low = lead[i], lower.get(id(guide))
        if low is None or abs(high.start - low.start) > .08 or abs(high.end - low.end) > .14:
            continue
        start, end = max(high.start, low.start), min(high.end, low.end)
        if end - start < .09:
            continue
        if previous is None or i != previous + 1 or high.start - lead[previous].end > .65:
            phrases.append([])
        phrases[-1].append((i, replace(low, start=start, end=end)))
        previous = i

    additions = {}

    def accept(phrase, *, across_gap=False):
        if across_gap and all(i in additions for i, _ in phrase):
            return
        if len({lead[i].pitch for i, _ in phrase}) < 3:
            return
        if not all(in_instrument_range(track.program, low.pitch) for _, low in phrase):
            return
        strengths = [_duet_strength(wave_16k, lead[i], low) for i, low in phrase]
        if median(strengths) < .2:
            return
        scale = .52 if across_gap else .62
        for (i, low), strength in zip(phrase, strengths):
            # 跨缺口时不能仅靠另一侧的强和声带入只有微弱旁瓣的音。
            if i in additions or (across_gap and strength < .05):
                continue
            additions[i] = replace(low, velocity=round(scale * lead[i].velocity))

    for phrase in phrases:
        accept(phrase)
    # 只核对相邻两段，不跨越密集合唱，也不在缺口处凭空补音。
    # 靠两侧共同确认的和声再轻一些，不改动已独立成立的乐句。
    for left, right in pairwise(phrases):
        i, j = left[-1][0], right[0][0]
        if j != i + 2 or lead[j].start - lead[i].end > .65:
            continue
        gap = lead[i + 1].start
        index = bisect_left(crowded, gap - .08)
        if index < len(crowded) and crowded[index] <= gap + .08:
            continue
        accept(left + right, across_gap=True)
    return [additions[i] for i in sorted(additions)]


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
