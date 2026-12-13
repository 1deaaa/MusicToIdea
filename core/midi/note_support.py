"""原曲音高证据。区分起奏与持续，避免将缺少起音当作音高缺失。"""

import numpy as np


def timing_features(maps, hop, time_pitch):
    """按起音秒数和音高取两声部证据。频率范围外的候选由调用方屏蔽。"""
    idx = (time_pitch[:, 1].astype(int) - 21).clip(0, 87)
    frame = time_pitch[:, 0] / hop

    def sample(key, delta):
        values = maps[key]
        t = np.rint(frame[:, None] + delta).astype(int).clip(0, len(values) - 1)
        return values[t, idx[:, None]]

    onset = sample("onset", np.arange(-4, 5)).max(1)
    sustained = sample("frame", np.arange(1, 9))
    return np.column_stack(
        (
            onset,
            sustained.mean(1),
            sustained.max(1),
            sample("frame", np.arange(-7, -2)).mean(1),
            sample("onset2", np.arange(-4, 5)).max(1),
            sample("frame2", np.arange(1, 8)).mean(1),
        )
    )


def windows(wave, starts):
    """按起音归属划分窗口，两侧各留 4 秒供模型判断上下文。"""
    rate = 16000
    step = 24 * rate
    samples = starts * rate
    for block in np.unique(np.floor(samples / step).astype(int)):
        left = block * step
        right = min(left + step, len(wave))
        selected = np.flatnonzero((samples >= left) & (samples < right))
        if left < 0 or not len(selected):
            continue
        a = max(0, left - 4 * rate)
        yield selected, a / rate, wave[a : right + 4 * rate]


def measure_notes(wave, detector, time_pitch):
    """单次窗口推理同时比较原音、低八度和高八度。不可测处用 NaN 表示。"""
    pairs = np.asarray(time_pitch, dtype=float).reshape(-1, 2)
    result = np.full((len(pairs), 3, 6), np.nan)
    for indices, start, segment in windows(wave, pairs[:, 0]):
        maps, _ = detector.run(segment)
        local = np.repeat(pairs[indices, None, :], 3, axis=1)
        local[:, :, 0] -= start
        local[:, :, 1] += (0, -12, 12)
        block = timing_features(maps, detector.hop, local.reshape(-1, 2)).reshape(
            -1, 3, 6
        )
        block[(local[:, :, 1] < 21) | (local[:, :, 1] > 108)] = np.nan
        result[indices] = block
    return result
