"""从单声部的发声能量校准相对力度，保留整轨原有响度基准。"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .schema import CanonicalNote

_MIN_NOTES = 32


def match_relative_power(
    velocities: np.ndarray,
    indices: Sequence[int] | np.ndarray,
    powers: Sequence[float] | np.ndarray,
    minimum: int,
    maximum: int,
    *,
    strength: float,
    limit_db: float,
) -> np.ndarray:
    """按常见音源的平方力度响应换算。只补偿相对于整轨中位数的偏差。"""
    if len(indices) < _MIN_NOTES:
        return velocities
    current = velocities[indices].astype(float)
    residual = 10 * np.log10(powers) - 40 * np.log10(current)
    correction = np.clip(
        (residual - np.median(residual)) * strength, -limit_db, limit_db
    )
    result = velocities.copy()
    result[indices] = np.clip(
        np.rint(current * 10 ** (correction / 40)), minimum, maximum
    )
    return result


def balance_sax_repeats(notes, bends, wave, sr):
    """终混后只调整接入长弯音的连续吐音，避免牵动整首的力度均衡。"""
    ordered = sorted(range(len(notes)), key=lambda i: notes[i].start)
    result = list(notes)
    run = []
    for i in ordered:
        n = notes[i]
        if run and not -.03 <= n.start - notes[run[-1]].end <= .14:
            run.clear()
        if n.end - n.start < .18:
            run.append(i)
            continue
        shorts, run = run, []
        if (len(shorts) < 6 or n.end - n.start < .5
                or not any(n.start <= t < n.end and value for t, value in bends)):
            continue
        group = [notes[j] for j in shorts]
        if Counter(q.pitch for q in group).most_common(1)[0][1] < len(group) / 2:
            continue
        if sum(q.start < n.end and q.end > group[0].start for q in notes) != len(group) + 1:
            continue
        for j, q in zip(shorts, _balance_attacks(group, n, wave, sr)):
            result[j] = q
    return result


def _balance_attacks(shorts, sustain, wave, sr):
    """以独奏句末的长音为基准，只衰减与录音强弱明显不符的密集吐音。"""
    left, mid, right = (round(t * sr) for t in (shorts[0].start, sustain.start, sustain.end))
    if not 0 <= left < mid < right <= len(wave):
        return shorts
    short = float(np.mean(wave[left:mid] ** 2))
    long = float(np.mean(wave[mid:right] ** 2))
    if not (short > 1e-12 and long > 1e-12 and sustain.velocity > 0):
        return shorts
    # 同一乐器跨音区采样也有音量差，保留录音中真实的重奏，不把强弱颠倒。
    current = np.median([n.velocity for n in shorts]) / sustain.velocity
    expected = max(1., (short / long) ** .25)
    if current < expected * 10 ** (3 / 40):
        return shorts
    scale = max(10 ** (-6 / 40), expected / current)
    return [replace(n, velocity=max(1, round(n.velocity * scale))) for n in shorts]


def match_bass_dynamics(
    notes: Sequence[CanonicalNote],
    velocities: np.ndarray,
    wave: np.ndarray,
    sr: int,
    maximum: int,
) -> np.ndarray:
    """略过拨弦噪声，用音头之后的短窗复核低音力度，排除明显重叠和近静音。"""
    if len(notes) < _MIN_NOTES:
        return velocities
    starts = np.array([n.start for n in notes])
    ends = np.array([n.end for n in notes])
    # MIDI 回读可能按松键先后排列，写回力度时仍使用原音符下标。
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    # 留出少量换指交叠。若有持续的第二条低音线，整段保留谐波估计。
    overlap = np.maximum.accumulate(ends)[:-1] > starts[1:] + 0.025
    if overlap.mean() > 0.15:
        return velocities
    left = np.rint((starts + 0.015) * sr).astype(int)
    stop = np.minimum(ends - 0.015, np.r_[starts[1:] - 0.005, np.inf])
    right = np.minimum(np.rint(stop * sr).astype(int), left + round(0.16 * sr))
    valid = (left >= 0) & (right <= len(wave)) & (right - left > 0.03 * sr)
    valid[1:] &= ~overlap
    indices = np.flatnonzero(valid)
    if len(indices) < _MIN_NOTES:
        return velocities
    powers = np.array([np.mean(wave[left[i] : right[i]] ** 2) for i in indices])
    if not np.isfinite(powers).all():
        return velocities
    active = powers > max(1e-12, powers.max() * 0.001)
    return match_relative_power(
        velocities,
        order[indices[active]],
        powers[active],
        32,
        maximum,
        strength=0.75,
        limit_db=3.0,
    )
