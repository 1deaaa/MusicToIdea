"""原曲音高证据。区分起奏与持续，避免将缺少起音当作音高缺失。"""

import numpy as np

# 仅供管弦短音复听排序，未校准为错误概率。
MIX_LIMIT = 0.05
STEM_LIMIT = 0.20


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


def duration_features(maps, hop, notes):
    """以音符覆盖时长为界，区分起奏、延续、重叠邻音和附近八度。"""
    timing = timing_features(maps, hop, notes[:, [0, 2]])
    frame = np.maximum(maps["frame"], maps["frame2"])
    # 对长音均匀采样，起音前后各留少量余量。
    span = np.clip(notes[:, 1] - notes[:, 0], 0.04, 2)
    t = (
        np.rint((notes[:, 0, None] + span[:, None] * np.linspace(0.1, 0.9, 9)) / hop)
        .astype(int)
        .clip(0, len(frame) - 1)
    )
    pitch = notes[:, 2].astype(int) - 21

    def sample(delta):
        p = pitch + delta
        v = frame[t, p.clip(0, 87)[:, None]]
        v[(p < 0) | (p >= 88)] = 0
        return v

    levels = sample(0)
    return np.column_stack(
        (
            timing,
            levels.mean(1),
            levels.max(1),
            levels.min(1),
            *(sample(k).mean(1) for k in [-12, 12, -1, 1]),
        )
    ).astype(np.float32)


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


def measure_notes(wave, detector, time_pitch, *, ends=None):
    """单次窗口推理同时比较原音、低八度和高八度。不可测处用 NaN 表示。"""
    pairs = np.asarray(time_pitch, dtype=float).reshape(-1, 2)
    if ends is not None:
        ends = np.asarray(ends, dtype=float)
        if ends.shape != (len(pairs),) or not np.all(ends > pairs[:, 0]):
            raise ValueError("音符起止不匹配")
    result = np.full((len(pairs), 3, 6 if ends is None else 13), np.nan)
    for indices, start, segment in windows(wave, pairs[:, 0]):
        maps, _ = detector.run(segment)
        local = np.repeat(pairs[indices, None, :], 3, axis=1)
        local[:, :, 0] -= start
        local[:, :, 1] += (0, -12, 12)
        if ends is None:
            block = timing_features(maps, detector.hop, local.reshape(-1, 2)).reshape(
                -1, 3, 6
            )
        else:
            rows = np.column_stack(
                (
                    local[:, :, 0].ravel(),
                    np.repeat(ends[indices] - start, 3),
                    local[:, :, 1].ravel(),
                )
            )
            block = duration_features(maps, detector.hop, rows).reshape(-1, 3, 13)
            block[ends[indices] > len(wave) / 16000] = np.nan
        block[(local[:, :, 1] < 21) | (local[:, :, 1] > 108)] = np.nan
        result[indices] = block
    return result


def weak_sources(start, end, mix, stem):
    """返回独立弱证据掩码。只有可比较的短音才参与。"""
    valid = (start >= 0.14) & (end > start) & (end - start < 1.5)
    return (
        valid & (mix[..., :8].max(-1) < MIX_LIMIT),
        valid & (stem[..., :8].max(-1) < STEM_LIMIT),
    )


def weak_pair(start, end, mix, stem):
    """两路都缺乏音高支持的短音。分数仅用于安排试听顺序。"""
    a, b = weak_sources(start, end, mix, stem)
    return a & b
