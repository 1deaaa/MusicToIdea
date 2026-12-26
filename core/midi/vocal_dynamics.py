"""用稳定发声区校正人声起音与整句强弱。"""

from collections.abc import Sequence

import numpy as np

from .schema import CanonicalNote


def match_solo_dynamics(notes: Sequence[CanonicalNote], velocities: np.ndarray,
                        wave: np.ndarray, sr: int, minimum: int, maximum: int) -> np.ndarray:
    """以单旋律人声的实际发声能量复核力度。重叠时无法把能量分给各声部。"""
    indices, powers = [], []
    previous_end = 0.
    for i, note in enumerate(notes):
        if note.start < previous_end - .001:
            return velocities
        previous_end = note.end
        # 两端各留 15 ms，减少前后音节串入，不调整极短的装饰音。
        if note.end - note.start < .09:
            continue
        left, right = round(sr * (note.start + .015)), round(sr * (note.end - .015))
        if not 0 <= left < right <= len(wave):
            continue
        body = wave[left:right]
        power = float(np.mean(body * body))
        if power > 1e-12 and np.isfinite(power):
            indices.append(i)
            powers.append(power)
    if len(indices) < 32:
        return velocities

    # 按常见音源的平方力度响应换算。去掉整轨电平偏移，只补偿一半的相对差异。
    current = velocities[indices].astype(float)
    residual = 10 * np.log10(powers) - 40 * np.log10(current)
    correction = np.clip((residual - np.median(residual)) / 2, -2., 2.)
    result = velocities.copy()
    result[indices] = np.clip(np.rint(current * 10 ** (correction / 40)), minimum, maximum)
    return result


def _measure(note: CanonicalNote, mag: np.ndarray, times: np.ndarray, df: float):
    """复用转谱频谱，返回起音谐波、稳定谐波和宽带能量的相对分贝值。"""
    first = int(np.searchsorted(times, note.start))
    attack = int(np.searchsorted(times, min(note.end, note.start + 0.075))) + 1
    stop = int(np.searchsorted(times, min(note.end - 0.025, note.start + 0.55), side="right"))
    frames = mag[:, first:max(attack, stop)]
    if not frames.size:
        return None

    fundamental = 440 * 2 ** ((note.pitch - 69) / 12) / df
    peaks = []
    weights = (1.0, 0.58, 0.36, 0.24)
    for harmonic in range(1, 5):
        center = round(fundamental * harmonic)
        if center < 1 or center >= len(frames) * 0.96:
            break
        peaks.append(frames[center - 1:center + 2].max(axis=0))
    if not peaks:
        return None
    levels = np.asarray(peaks)
    weights = weights[:len(peaks)]
    onset = np.average(levels[:, :attack - first].max(axis=1), weights=weights)
    body = np.percentile(np.average(levels, axis=0, weights=weights), 80)
    # 单边谱按帕塞瓦尔定理换算帧能量，计入直流和奈奎斯特端点。公共比例在邻音比较时抵消。
    power = 2 * np.einsum("ij,ij->j", frames, frames) - frames[0] ** 2 - frames[-1] ** 2
    tilt = (note.pitch - 60) * 0.75 / 12
    return (
        20 * np.log10(onset + 1e-7) + tilt,
        20 * np.log10(body + 1e-7) + tilt,
        np.percentile(10 * np.log10(np.maximum(power, 1e-20)), 80),
    )


def balance_vocal_velocities(notes: Sequence[CanonicalNote], velocities: np.ndarray,
                             mag: np.ndarray, times: np.ndarray, df: float) -> np.ndarray:
    """仅补偿起音明显低估的独唱音符，所有判断都以修复前的邻音为准。"""
    if len(notes) < 3:
        return velocities
    order = sorted(range(len(notes)), key=lambda i: notes[i].start)
    starts = np.array([notes[i].start for i in order])
    values = velocities[order].astype(float)
    result = velocities.copy()
    # 重叠声部共享频谱，避免用强声部抬高和声。
    isolated = np.ones(len(order), dtype=bool)
    latest_end = -np.inf
    for j, i in enumerate(order):
        note = notes[i]
        isolated[j] = latest_end <= note.start and (j + 1 == len(order) or note.end <= starts[j + 1])
        latest_end = max(latest_end, note.end)

    measurements = {}

    def measure(i):
        if i not in measurements:
            measurements[i] = _measure(notes[order[i]], mag, times, df)
        return measurements[i]

    for j in np.flatnonzero(isolated):
        left = np.searchsorted(starts, starts[j] - 1.3, side="right")
        right = np.searchsorted(starts, starts[j] + 1.3)
        peers = [k for k in range(left, right) if k != j and isolated[k]]
        if len(peers) < 2:
            continue
        base = np.median(values[peers])
        if base - values[j] < 22:
            continue
        current = measure(j)
        if current is None:
            continue
        onset, body, rms = current
        gain = body - onset
        if gain < 6:
            continue
        nearby = [m for k in peers if (m := measure(k)) is not None]
        if len(nearby) < 2:
            continue
        _, typical_body, typical_rms = np.median(nearby, axis=0)
        deficit = typical_rms - rms
        if deficit > 6:
            continue
        # 至少保留六档弱起差异，每恢复 1 dB 最多补三档，保护真实渐弱。
        penalty = max(0, typical_body - body) * 1.6 + max(0, deficit) * 1.2
        target = min(base - 6 - round(penalty), values[j] + round(3 * gain))
        result[order[j]] = max(values[j], target)
    return result
