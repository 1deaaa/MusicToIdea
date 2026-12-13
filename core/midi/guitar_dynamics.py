"""用吉他分轨的声学包络约束多声部合奏的动态。"""

from dataclasses import replace

import numpy as np

from .schema import CanonicalNote, CanonicalTrack

_FRAME = .020
_SAMPLES = 320  # MuScriptor 输入为单声道 16 kHz。


def balance_guitar_velocities(
    tracks: list[CanonicalTrack], wave_16k: np.ndarray
) -> list[CanonicalTrack]:
    """先按整组拨弦预测合成能量，再统一补偿局部偏差，保留和弦内部强弱。"""
    from scipy.ndimage import gaussian_filter1d

    count = wave_16k.size // _SAMPLES
    if count < 50 or not tracks or any(t.has_native_velocity or t.is_drum for t in tracks):
        return tracks
    frames = wave_16k[:count * _SAMPLES].reshape(count, _SAMPLES)
    observed = np.mean(frames ** 2, axis=1)
    predicted = np.zeros(count)
    # 平方力度近似振幅，因此用四次方叠加功率。拨弦随时间衰减，留出短释放段。
    for track in tracks:
        for note in track.notes:
            start = round(note.start / _FRAME)
            length = max(3, round((note.end - note.start) / _FRAME) + 3)
            segment = predicted[start:start + length]
            segment += (note.velocity / 100) ** 4 * np.exp(-np.arange(segment.size) * _FRAME / .32)

    def envelope(power):
        return 10 * np.log10(gaussian_filter1d(power, .18 / _FRAME) + 1e-10)

    source_db, midi_db = envelope(observed), envelope(predicted)
    peak = np.percentile(source_db, 98)
    active = (midi_db > -14) & (source_db > peak - 25)
    if peak < -80 or np.count_nonzero(active) < 25:
        return tracks
    difference = source_db - midi_db
    relative = difference - np.median(difference[active])
    # 对未知音源只作部分校正。抬升限制比衰减更严格，避免把漏抄的复调补偿到单音上。
    scale = 10 ** (np.clip(.7 * relative, -8, 2) / 40)

    def adjust(note: CanonicalNote) -> CanonicalNote:
        frame = min(count - 1, round((note.start + .08) / _FRAME))
        velocity = max(1, min(120, round(note.velocity * float(scale[frame]))))
        return replace(note, velocity=velocity)

    return [replace(t, notes=[adjust(n) for n in t.notes]) for t in tracks]
