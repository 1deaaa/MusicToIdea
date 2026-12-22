"""鼓轨短时高频包络与音色对照，供规则和分类器共用。"""

import numpy as np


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
