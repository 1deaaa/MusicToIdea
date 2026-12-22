"""跟拍模式的五拍子复核。只有长段重复且强拍相位一致时才重建小节。"""

import numpy as np


def _beat_profiles(wave, sr, times):
    """分批取拍点附近的频带能量，固定峰值内存，不展开整曲的滑窗。"""
    size = 4096
    window = np.hanning(size)
    offsets = np.arange(size) - size // 8
    low_bins = max(1, round(155 * size / sr))
    profiles = []
    low = []
    for first in range(0, len(times), 64):
        centers = np.rint(times[first:first + 64] * sr).astype(int)
        indices = centers[:, None] + offsets
        samples = wave[indices.clip(0, len(wave) - 1)]
        samples[(indices < 0) | (indices >= len(wave))] = 0
        spectrum = np.abs(np.fft.rfft(samples * window))[:, :1024]
        low.extend(spectrum[:, :low_bins].mean(axis=1))
        profiles.extend(np.log1p(spectrum.reshape(len(centers), 128, 8).mean(axis=2)))
    features = np.asarray(profiles)
    features -= features.mean(axis=0)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    return features, np.asarray(low)


def five_beat_grid(beats, downbeats, wave, sr):
    """优先采信稳定下拍。下拍紊乱时，用跨段的五拍周期与低频重音共同投票。"""
    if len(beats) < 40 or np.any(np.diff(beats) <= 0):
        return None
    idx = np.searchsorted(beats, downbeats)
    idx = np.clip(idx, 1, len(beats) - 1)
    idx -= (downbeats - beats[idx - 1] < beats[idx] - downbeats).astype(int)
    gaps = np.diff(idx)
    if len(gaps) >= 7:
        if np.mean(gaps == 5) >= .85 and np.mean(np.abs(beats[idx] - downbeats) < .06) >= .9:
            return beats, downbeats
        if any(np.mean(gaps == n) >= .72 for n in (2, 3, 4, 6)):
            return None
    if wave is None or len(beats) < 100 or sr <= 0 or wave.ndim != 1 or not len(wave):
        return None
    intervals = np.diff(beats)
    ratios = intervals / np.median(intervals)
    steps = np.rint(ratios).astype(int)
    if steps.min() < 1 or steps.max() > 4 or np.mean(np.abs(steps - ratios) < .2) < .95:
        return None
    # 在整数倍拍距中插回漏拍，原始拍点的秒数不变。
    ticks = np.r_[0, np.cumsum(steps)]
    expanded = np.interp(np.arange(ticks[-1] + 1), ticks, beats)
    length = len(expanded) // 50 * 50
    features, low = _beat_profiles(wave, sr, expanded[:length])
    blocks = features.reshape(-1, 50, features.shape[1])

    def similarity(lag):
        return (blocks[:, :-lag] * blocks[:, lag:]).sum(axis=2).mean(axis=1)

    # 五拍和十拍必须同时优于二、三、四、六、八拍，排除单纯的均匀脉冲。
    other = np.maximum.reduce([similarity(k) for k in (2, 3, 4, 6, 8)])
    repeated = np.minimum(similarity(5), similarity(10)) > other + .1
    accents = low.reshape(-1, 10, 5).mean(axis=1)
    best = accents.argmax(axis=1)
    phase = int(np.bincount(best, minlength=5).argmax())
    distinct = accents[:, phase] > np.median(accents, axis=1) * 1.2
    if np.mean(repeated & distinct & (best == phase)) < .75:
        return None
    return expanded, expanded[phase::5]
