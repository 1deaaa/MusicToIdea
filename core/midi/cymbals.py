"""用细分鼓件和原声尾响复核 ADTOF 的宽泛镲片类别。"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .schema import CanonicalNote


def _envelope(wave: np.ndarray, start: float) -> tuple[float, float, float]:
    """比较击打前、瞬态、60–120 毫秒尾响的高频电平，减少低频鼓件干扰。"""
    # 与打击乐分支共用 44.1 kHz 单声道输入，20 毫秒一帧，每个频点 50 Hz。
    first = round(start * 44100) - 5 * 882
    if first < 0 or first + 11 * 882 > wave.size:
        return (np.nan,) * 3
    frames = wave[first:first + 11 * 882].reshape(11, 882)
    spectrum = np.fft.rfft(frames * np.hanning(882))
    power = np.mean(abs(spectrum[:, 110:350]) ** 2, axis=1)
    level = 10 * np.log10(power + 1e-10)
    return np.median(level[:4]), max(level[4:9]), np.median(level[8:])


def _profiles(wave, times):
    """去除整体音量，分别比较 4.5–20.5 kHz 的起音与尾响频谱形状。"""
    profiles = np.zeros((len(times), 2, 32))
    window = np.hanning(882)
    for i, t in enumerate(times):
        first = round(t * 44100) - 882
        if first < 0 or first + 9 * 882 > len(wave):
            continue
        frames = wave[first:first + 9 * 882].reshape(9, 882)
        power = abs(np.fft.rfft(frames * window)) ** 2
        bands = power[:, 90:410].reshape(9, 32, 10).mean(2)
        profiles[i] = np.log10(np.stack([bands[:4].max(0), bands[4:].mean(0)]) + 1e-9)
    profiles -= profiles.mean(axis=2, keepdims=True)
    profiles /= np.maximum(np.linalg.norm(profiles, axis=2, keepdims=True), 1e-6)
    return profiles


def _match_rides(wave, times, target, candidates, accents=None):
    """只从此前确认的 Ride 取样；新增结果不递推，不跨曲复用。"""
    anchors = np.flatnonzero(target == 51)
    pending = np.flatnonzero(candidates & (target == 49))
    if len(anchors) < 3 or not len(pending):
        return
    profiles = _profiles(wave, times)
    for i in pending:
        gap = abs(times[anchors] - times[i])
        peers = anchors[(gap > .055) & (gap < 5)]
        if len(peers) < 3:
            continue
        similarity = (profiles[peers] * profiles[i]).sum(axis=2)
        if np.all((similarity > .85).sum(axis=0) >= 3):
            target[i] = 51
    if accents is None:
        return
    # 扩展到相邻乐句时，起音和尾响须在同一击上都相似。
    # 若同曲已识别出音色相似的重镲，保留歧义，不让规则吞掉重音。
    confirmed = target == 51
    for i in pending[target[pending] == 49]:
        gap = np.abs(times - times[i])
        peers = np.flatnonzero((gap > .055) & (gap < 8) & (confirmed | accents))
        similarity = (profiles[peers] * profiles[i]).sum(axis=2)
        alike = peers[np.all(similarity > .8, axis=1)]
        if not accents[alike].any() and confirmed[alike].sum() >= 2:
            target[i] = 51


def balance_cymbals(notes: list[CanonicalNote], detected: list[CanonicalNote]) -> list[CanonicalNote]:
    """同类击打唯一匹配时融合独立力度，减轻同时敲底鼓造成的整段能量偏高。"""
    from bisect import bisect_left, bisect_right

    result = list(notes)
    for pitches in ((49, 52, 55, 57), (51, 53, 59)):
        hits = sorted((n.start, n.velocity) for n in detected if n.pitch in pitches)
        times = [t for t, _ in hits]
        primary = sorted(n.start for n in notes if n.pitch in pitches)
        for i, n in enumerate(notes):
            if n.pitch not in pitches:
                continue
            j = bisect_left(times, n.start - .05)
            if bisect_right(times, n.start + .05) != j+1:
                continue
            t, velocity = hits[j]
            if bisect_right(primary, t+.05) - bisect_left(primary, t-.05) != 1:
                continue
            result[i] = replace(n, velocity=round((n.velocity + velocity) / 2))
    return result


def refine_cymbals(
    notes: list[CanonicalNote], wave: np.ndarray, kit: np.ndarray, drum: np.ndarray,
    keys: Sequence[int], fps: int, *, dense_ride: bool = True, timbre: bool = True,
) -> list[CanonicalNote]:
    """只改重复且有其他鼓件证据的 49 号音，保留其他击打、力度和时间。"""
    indices = sorted((i for i, n in enumerate(notes) if n.pitch == 49), key=lambda i: notes[i].start)
    if len(indices) < 3:
        return notes
    times = np.array([notes[i].start for i in indices])
    hats = np.array([n.start for n in notes if n.pitch in (42, 44, 46)])
    frames = np.rint(times * fps).astype(int)
    # 两分支可能相差一帧。没有完整模型证据的末尾不改归属。
    length = min(len(kit), len(drum))
    if not length:
        return notes
    windows = (frames[:, None] + np.arange(-2, 3)).clip(0, length - 1)
    lanes = {key: i for i, key in enumerate(keys)}

    def peaks(scores, pitches):
        cols = [lanes[p] for p in pitches]
        return scores[windows[:, :, None], cols].max(axis=(1, 2))

    # 把水镲、中国镲也视为可能的重音，任一分支支持就保留原击。
    accents = (49, 52, 55, 57)
    crash = peaks(kit, accents)
    alternate = peaks(drum, accents)
    rides_gm = (51, 53, 59)
    ride = peaks(kit, rides_gm)
    peaks_open = peaks(kit, (46,))
    peaks_closed = peaks(kit, (42, 44))
    hat = np.maximum(peaks_open, peaks_closed)
    weak = (crash < .03) & (alternate < .14) & (frames < length)
    if weak.sum() < 3:
        return notes
    before, peak, tail = np.array([_envelope(wave, t) for t in times]).T
    weak &= np.isfinite(tail)
    decay = peak - tail
    # 只用高频快速衰减、鼓件明确的击打确认节奏型。连续重镲也可能等间隔。
    anchors = weak & (crash < .003) & (np.maximum(hat, ride) > .65) & (decay > 7)
    target = np.full(len(times), 49)
    eligible = weak & (crash < .01) & (alternate < .06) & (peak - before < 28)
    for i in np.flatnonzero(eligible):
        distance = np.abs(times - times[i])
        near = weak & (distance > .055) & (distance < 3)
        support = np.count_nonzero(near & anchors)
        if support < 2 or np.median(decay[near]) <= 7:
            continue
        # 保护休止后的突然强击和节奏里突出的长尾。衰减慢的音需要更密集的证据。
        if tail[i] >= np.median(tail[near]) + 10:
            continue
        if decay[i] <= 7 and not (support >= 4 and crash[i] < .002):
            continue
        rides = np.count_nonzero(near & (ride > .45))
        hi_hats = np.count_nonzero(near & (ride < .25) & (hat > .6))
        if rides >= 2 and ride[i] > .5:
            target[i] = 51
        elif hi_hats >= 2 and hat[i] > .55 and ride[i] < .25 and (hi_hats >= rides or ride[i] < .1):
            # 已有踩镲时，避免把两个不同声部挤成同键重击。
            if np.any(np.abs(hats - times[i]) <= .05):
                continue
            target[i] = 46 if peaks_open[i] > peaks_closed[i] else 42
        elif rides >= 3 and crash[i] < .004 and max(ride[i], hat[i]) > .5:
            target[i] = 51

    # 两侧独立确认同一种镲片时，复核中间单次漏判。不递推，避免吞掉一串重音。
    # 底鼓叠击也会使瞬态突出。两路重音分数均接近零时，允许用前后同类击打校正。
    bridge = eligible | (weak & (crash < .002) & (alternate < .01))
    for i in np.flatnonzero(bridge & (target == 49) & (crash < .005) & (alternate < .025)):
        if i == 0 or i + 1 == len(times) or times[i + 1] - times[i - 1] > 1.25:
            continue
        pitch = target[i - 1]
        if pitch == 49 or target[i + 1] != pitch or tail[i] > max(tail[i - 1], tail[i + 1]) + 8:
            continue
        if (pitch == 51 and ride[i] >= .2) or (
            pitch in (42, 46) and hat[i] >= .55 and not np.any(np.abs(hats - times[i]) <= .05)
        ):
            target[i] = pitch

    if dense_ride:
        # 密集叮叮镲的尾响会连在一起。要求两个输出头连续指向 Ride，
        # 邻近至少四击有明显衰减，同时保护突出长尾及任一输出头认可的重镲。
        joint = weak & (ride > .6) & (peaks(drum, rides_gm) > .7) & (ride > hat)
        for i in np.flatnonzero(joint & (target == 49) & (crash < .01) & (alternate < .06)):
            distance = np.abs(times - times[i])
            peers = joint & (distance > .055) & (distance < 2)
            if np.count_nonzero(peers & (decay > 7)) < 4:
                continue
            if tail[i] < np.median(tail[peers]) + 8 and decay[i] > 0:
                target[i] = 51

    if timbre and dense_ride:
        candidates = (weak & (crash < .01) & (alternate < .05)
                      & (ride > .5) & (peaks(drum, rides_gm) > .5))
        _match_rides(wave, times, target, candidates, crash > .2)

    result = list(notes)
    for i in np.flatnonzero(target != 49):
        index = indices[i]
        result[index] = replace(notes[index], pitch=int(target[i]))
    return result
