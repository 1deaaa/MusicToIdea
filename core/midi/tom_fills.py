"""从分离鼓轨的共振峰恢复短过门内的通鼓高低。"""

from dataclasses import replace

import numpy as np

from .schema import CanonicalNote


_TOMS = (41, 43, 45, 47, 48, 50)


def _resonances(wave, times, support):
    """比较击打前和起音、鼓身、尾响三个窗，弱击只允许匹配本段已确认的共振。"""
    sr = 44100
    starts = np.rint(times * sr).astype(int)
    offsets = (np.array([-.105, -.015, .025, .065]) * sr).astype(int)
    indices = starts[:, None, None] + offsets[:, None] + np.arange(sr // 10)
    if indices.min() < 0 or indices.max() >= len(wave):
        return None
    # 100 毫秒窗补零到 5 Hz 一格。扣掉起音前已在响的低频，避免把底鼓尾音当成落地通鼓。
    spectra = np.abs(np.fft.rfft(wave[indices] * np.hanning(sr // 10), n=sr // 5))[:, :, :45]
    before, body = spectra[:, 0], spectra[:, 2]
    residual = np.maximum(0, spectra[:, 1:] - .7 * before[:, None])
    peaks = residual[:, :, 12:].argmax(axis=2) + 12
    attack, center, tail = peaks.T
    rows = np.arange(len(times))
    strength = body[rows, center]
    stable = (abs(attack - center) <= 3) | (abs(tail - center) <= 2)
    clear = (strength > 1.6 * before[rows, center]) & (strength > .55 * body.max(axis=1))
    reliable = stable & clear & (center >= 14) & (center <= 42) & (support > .04)
    if reliable.mean() < .6 or (len(times) < 5 and not reliable.all()):
        return None
    anchors = np.unique(center[reliable])
    if anchors[-1] < 1.23 * anchors[0]:
        return None
    for i in np.flatnonzero(~reliable):
        # 快速滚奏的前一击可能仍在发声，只接受三个窗内有持续支持的鼓面。
        bands = residual[i][:, anchors[:, None] + np.arange(-1, 2)]
        evidence = bands.max(axis=2).sum(axis=0)
        if evidence.max() <= .5 * residual[i].max(axis=1).sum():
            return None
        center[i] = anchors[evidence.argmax()]
    return center * 5


def refine_tom_fills(notes: list[CanonicalNote], wave, kit, drum, keys, fps) -> list[CanonicalNote]:
    """仅细分 ADTOF 的统一通鼓键。保留原击打位置、力度和所有叠击。"""
    indices = np.array([i for i, n in enumerate(notes) if n.pitch == 47], dtype=int)
    lanes = {p: i for i, p in enumerate(keys)}
    length = min(len(kit), len(drum))
    if len(indices) < 2 or not length or not all(p in lanes for p in _TOMS):
        return notes
    times = np.array([notes[i].start for i in indices])
    cols = [lanes[p] for p in _TOMS]
    frames = np.rint(times * fps).astype(int)[:, None] + np.arange(-2, 3)
    frames = frames.clip(0, length - 1)
    # 两个分支只确认通鼓存在。直接按各自最高分选键，同一面鼓也会反复换色。
    def confidence(scores):
        return scores[frames[:, :, None], cols].max(axis=(1, 2))

    support = np.minimum(confidence(kit), confidence(drum))
    result = list(notes)
    for group in np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > .55) + 1):
        if not 2 <= len(group) <= 16 or support[group].mean() < .18:
            continue
        hz = _resonances(wave, times[group], support[group])
        if hz is None:
            continue
        # 相近共振归到同一面鼓，防止力度变化跨过键位分界。
        order = np.argsort(hz)
        split = np.flatnonzero(hz[order[1:]] > 1.135 * hz[order[:-1]]) + 1
        if not len(split):
            continue
        # 只向下还原低通鼓。高通鼓在三套音源的相对音量相差超过 10 dB，
        # 保留 ADTOF 的中通鼓作为上限，避免换音源后同一重音突然消失。
        target = np.empty_like(hz)
        for cluster in np.split(order, split):
            target[cluster] = _TOMS[np.searchsorted([70, 96, 113], np.median(hz[cluster]))]
        # 同鼓强弱交替也会改变共振峰，只接收持续上行或下行的过门。
        steps = np.diff(target)
        if not steps.any() or (steps.max() > 0 and steps.min() < 0):
            continue
        for i, key in zip(indices[group], target):
            result[i] = replace(notes[i], pitch=int(key))
    return result
