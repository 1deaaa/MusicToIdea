"""用细分鼓件和原声尾响复核 ADTOF 的宽泛镲片类别。"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .cymbal_audio import _envelope, _profiles, cymbal_peaks
from .schema import CanonicalNote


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


def _crash_velocities(wave, times, velocity, attack, floor):
    """同击的鼓声会抬高力度，结合起音和尾响，只减轻相对过响的重镲。"""
    # 原轨强弱接近时，不凭其他鼓件和伴奏泄漏造成的差异改写重音。
    if np.ptp(np.percentile(velocity, [10, 90])) < 20:
        return velocity
    tail, _ = cymbal_peaks(wave, times + .08)
    if not np.isfinite(tail).all() or np.median(tail) < floor:
        return velocity

    center = np.median(velocity)
    observed = .5 * (attack - np.median(attack) + tail - np.median(tail))
    expected = 40 * np.log10(np.maximum(velocity, 1) / max(center, 1))
    # 允许 1 dB 偏差，最多回收 3 dB，不再削弱本已偏轻的击打。
    gain = np.clip(.6 * (observed - expected + 1), -3, 0)
    complete = (times >= 0) & (times + .16 <= len(wave) / 44100)
    return np.where(complete & (velocity >= center), np.rint(velocity * 10 ** (gain / 40)), velocity)


def balance_kit_dynamics(notes: list[CanonicalNote], wave: np.ndarray,
                         kit_indices: Sequence[int]) -> list[CanonicalNote]:
    """分别校准闭镲、Ride 和重镲。跨分段共用基准，跳过管弦打击乐分支。"""
    result = list(notes)
    for pitch in (42, 51, 49):
        indices = [i for i in kit_indices if notes[i].pitch == pitch]
        if len(indices) < 16:
            continue
        times = np.array([notes[i].start for i in indices])
        high, full = cymbal_peaks(wave, times)
        center = np.median(high)
        # 高频缺失、底噪占主导或输入异常时，不根据微小起伏改写力度。
        floor = max(-35, np.median(full) - 45)
        if not np.isfinite(high).all() or center < floor:
            continue
        velocity = np.array([notes[i].velocity for i in indices])
        if pitch == 49:
            adjusted = _crash_velocities(wave, times, velocity, high, floor)
        else:
            median = np.median(velocity)
            # 以振幅近似正比于力度平方估算相对变化，保留模型原有的部分强弱差。
            target = median * 10 ** (np.clip(high - center, -18, 12) / 40)
            # 回升只限偏轻的击打，避免把疑似串音变成重音。
            boost = np.clip(median - velocity, 0, 6)
            # 闭镲的短促音头更适合用高频峰值估计。Ride 尾响会叠到下一击，保留更多原始力度。
            weight, reduction = (.9, 26) if pitch == 42 else (.6, 16)
            adjusted = np.rint(velocity + np.clip(weight * (target - velocity), -reduction, boost))
        for i, value in zip(indices, adjusted):
            if value != notes[i].velocity:
                result[i] = replace(notes[i], velocity=int(value))
    return result


def _match_stick_hats(wave, times, hats, target, strong, candidates, tail, opened):
    """同曲内用踩镲和重镲两组音色对照，保护有歧义的重音。"""
    pending = np.flatnonzero(candidates & (target == 49))
    if not len(pending) or strong.sum() < 3 or candidates.sum() < 3 or len(hats) < 8:
        return
    references = _profiles(wave, hats)
    profiles = _profiles(wave, times)
    accents = profiles[strong]
    for i in pending:
        if np.any(abs(hats - times[i]) <= .05):
            continue
        near = candidates & (abs(times - times[i]) < 6)
        if near.sum() < 3 or tail[i] > np.median(tail[near]) + 4:
            continue
        # 起音与尾响取较低的相似度。至少四个踩镲样本要胜过最相似的重镲。
        similarity = (references * profiles[i]).sum(2).min(1)
        closest = (accents * profiles[i]).sum(2).min(1).max()
        if np.count_nonzero(similarity > max(.8, closest + .05)) >= 4:
            target[i] = 46 if opened[i] else 42


def _match_layered_hits(times, hats, target, pulse, tail, ride_hits, stick_hits, opened, protected):
    """两路模型反复检出铃鼓叠击时，按脚踩和鼓棒证据区分伴奏镲片。"""
    for i in np.flatnonzero(pulse & (target == 49) & ~protected):
        distance = abs(times - times[i])
        peers = pulse & (distance < 6) & (distance > .055)
        if peers.sum() < 3 or tail[i] >= np.median(tail[peers]) + 5:
            continue
        if ride_hits[i]:
            target[i] = 51
        elif stick_hits[i] and not np.any(abs(hats - times[i]) <= .05):
            target[i] = 46 if opened[i] else 42


def _match_tambourine(times, target, pulse, protected):
    """铃鼓持续主导宽类镲片时，保留混入其中的重音、踩镲与稀疏段。"""
    if pulse.sum() < max(24, .6 * len(times)):
        return
    # 单击的铃鼓分数在真实 Ride 上也会很高，要求局部连奏与整段证据一致。
    left = np.searchsorted(times, times - 3.)
    right = np.searchsorted(times, times + 3., side="right")
    counts = np.r_[0, np.cumsum(pulse)]
    sustained = counts[right] - counts[left] >= np.maximum(12, .6 * (right - left))
    target[pulse & sustained & ~protected & np.isin(target, (49, 51))] = 54


def _coincides(notes, times, pitches):
    """以实际起音配对，兼容未按时间排序的鼓轨。"""
    starts = np.sort([n.start for n in notes if n.pitch in pitches])
    return (np.searchsorted(starts, times + .05, side="right")
            > np.searchsorted(starts, times - .05))


def _snare_ride_context(times, snare, joint):
    """军鼓常让 Ride 多出重镲分数。只接受附近反复出现同种叠击的乐段。"""
    def count(events):
        return np.searchsorted(events, times + 10) - np.searchsorted(events, times - 10)

    total = count(times[snare])
    matched = count(times[snare & joint])
    return snare & (matched >= 6) & (matched >= .6 * total)


def _match_dominant_rides(wave, times, target, repeated, tail, possible):
    """摇摆节奏的间隔长短交替。要求整段与邻近击打都由两路一致的 Ride 主导。"""
    if repeated.sum() < max(32, .7 * len(times)):
        return
    profiles = None
    for i in np.flatnonzero((repeated | possible) & (target == 49)):
        distance = abs(times - times[i])
        near = (distance < 4) & (distance > .055)
        peers = near & repeated
        if peers.sum() < max(8, .65 * near.sum()):
            continue
        if tail[i] >= np.median(tail[peers]) + 4:
            continue
        if not repeated[i]:
            # 重拍上的 Ride 偶有少量重镲分数。只接受夹在同音色连奏中的击打。
            if min(peers[:i].sum(), peers[i + 1:].sum()) < 3:
                continue
            if profiles is None:
                profiles = _profiles(wave, times)
            similarity = (profiles[peers] * profiles[i]).sum(axis=2)
            if np.count_nonzero(np.all(similarity > .9, axis=1)) < 3:
                continue
        target[i] = 51


def _match_ride_phrases(wave, times, target, possible, tail, accents):
    """局部转入 Ride 的乐句，用两侧已经确认的同音色击打对照重镲。"""
    confirmed = target == 51
    if confirmed.sum() < 8:
        return
    profiles = None
    for i in np.flatnonzero(possible & (target == 49)):
        distance = abs(times - times[i])
        near = (distance > .055) & (distance < 5)
        peers = confirmed & near
        if peers.sum() < 8 or peers.sum() <= .6 * near.sum():
            continue
        if min(peers[:i].sum(), peers[i + 1:].sum()) < 2 or tail[i] >= np.median(tail[peers]) + 4:
            continue
        if profiles is None:
            profiles = _profiles(wave, times)
        similarity = (profiles * profiles[i]).sum(axis=2).min(axis=1)
        threshold = max(.85, similarity[accents].max(initial=-1.) + .03)
        if np.count_nonzero(similarity[peers] > threshold) >= 4:
            target[i] = 51


def _match_steady_rides(wave, times, target, repeated, tail, accents):
    """连奏时尾音相接，用两路模型、稳定间隔及同曲音色共同验证叮叮镲。"""
    if repeated.sum() < 12 or accents.sum() < 3:
        return
    profiles = None
    for i in np.flatnonzero(repeated & (target == 49)):
        distance = abs(times - times[i])
        near = distance < 4
        peers = near & repeated
        if peers.sum() < max(8, .6 * near.sum()) or tail[i] >= np.median(tail[peers]) + 4:
            continue
        gaps = np.diff(times[near])
        step = np.median(gaps)
        if not .1 < step < .55 or np.mean(abs(gaps - step) < .15 * step) < .8:
            continue
        if profiles is None:
            profiles = _profiles(wave, times)
        similarity = (profiles[peers & (distance > .055)] * profiles[i]).sum(axis=2)
        if np.count_nonzero(np.all(similarity > .9, axis=1)) >= 3:
            target[i] = 51


def refine_cymbals(
    notes: list[CanonicalNote], wave: np.ndarray, kit: np.ndarray, drum: np.ndarray,
    keys: Sequence[int], fps: int, *, dense_ride: bool = True, timbre: bool = True,
    learned: bool = True,
) -> list[CanonicalNote]:
    """先按节奏和音色复核，再独立检查残留的重镲，始终保留原始起音和力度。"""
    result = _refine_patterns(notes, wave, kit, drum, keys, fps, dense_ride=dense_ride, timbre=timbre)
    if learned and timbre and dense_ride:
        from .ride_review import review
        return review(result, wave, kit, drum, keys, fps)
    return result


def _refine_patterns(notes, wave, kit, drum, keys, fps, *, dense_ride, timbre):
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
        other_ride = peaks(drum, rides_gm)
        joint = weak & (ride > .6) & (other_ride > .7) & (ride > hat)
        for i in np.flatnonzero(joint & (target == 49) & (crash < .01) & (alternate < .06)):
            distance = np.abs(times - times[i])
            peers = joint & (distance > .055) & (distance < 2)
            if np.count_nonzero(peers & (decay > 7)) < 4:
                continue
            if tail[i] < np.median(tail[peers]) + 8 and decay[i] > 0:
                target[i] = 51

    if timbre and dense_ride:
        candidates = weak & (crash < .01) & (alternate < .05) & (ride > .5) & (other_ride > .5)
        _match_rides(wave, times, target, candidates, crash > .2)
        accents = (crash > .2) & (alternate > .4)
        # 相邻强拍上的底鼓与重镲常成组叠击。保留较弱的一击，避免被连续伴奏覆盖。
        with_kick = _coincides(notes, times, (35, 36))
        accent_times = times[accents]
        near_accent = (np.searchsorted(accent_times, times + 1.)
                       > np.searchsorted(accent_times, times - 1., side="right"))
        protected = weak & (target == 49) & with_kick & near_accent
        # 脚踩镲可能与真实 Crash 同时发生，两个分支都偏向鼓棒击打才允许改判。
        stick = peaks(kit, (42, 46))
        other_stick = peaks(drum, (42, 46))
        pedal = peaks(kit, (44,))
        stick_hits = (stick > pedal) & (other_stick > peaks(drum, (44,)))
        faint = weak & (crash < .02) & (alternate < .08)
        struck = faint & (decay > 4) & (stick > .5) & (other_stick > .7) & stick_hits
        _match_stick_hats(wave, times, hats, target, (crash > .25) & (alternate > .5),
                          struck, tail, peaks_open > peaks_closed)
        # 弱铃鼓证据也常见于脚踩镲与 Ride 叠击，只用于辅助判断。
        if 54 in lanes:
            tamb = peaks(kit, (54,))
            other_tamb = peaks(drum, (54,))
            pulse = (faint & (tamb > .025) & (other_tamb > .1) & (other_stick > .55)
                     & (tamb > 2 * crash) & (other_tamb > 2 * alternate))
            _match_layered_hits(times, hats, target, pulse, tail, (pedal > stick) & (ride > .5),
                                stick_hits, peaks_open > peaks_closed, protected)
            sustained = faint & (tamb > .15) & (other_tamb > .35)
            _match_tambourine(times, target, sustained, protected)
        repeated = joint & candidates & ~protected
        possible = joint & (ride > .8) & (other_ride > .85) & ~protected
        # Ride 与重镲可同时敲响。保留底鼓重拍，军鼓串入的重镲分数须由邻近叠击解释。
        snare = _coincides(notes, times, (38, 40))
        if 38 in lanes and 40 in lanes:
            snare |= (peaks(kit, (38, 40)) > .5) & (peaks(drum, (38, 40)) > .7)
        snare &= ~with_kick
        possible &= repeated | _snare_ride_context(times, snare, joint) | ((alternate < .05) & ~with_kick)
        _match_dominant_rides(wave, times, target, repeated, tail, possible)
        _match_steady_rides(wave, times, target, repeated, tail, accents)
        _match_ride_phrases(wave, times, target, possible, tail, accents)

    result = list(notes)
    for i in np.flatnonzero(target != 49):
        index = indices[i]
        result[index] = replace(notes[index], pitch=int(target[i]))
    return result
