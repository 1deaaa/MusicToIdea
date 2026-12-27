"""只复核细分模型在底鼓或军鼓上额外补的闭镲。"""

import numpy as np

_HATS = (42, 44, 46)
_SNARES = (37, 38, 39, 40)
_KICKS = (35, 36)


def _near(times, hits, radius=0.05):
    ordered = np.sort(hits)
    return np.searchsorted(ordered, times - radius) < np.searchsorted(
        ordered, times + radius, side="right"
    )


def _levels(wave, times):
    """44.1 kHz 单声道，20 ms 一帧，分批提取高频瞬态及鼓身频段。"""
    window = np.hanning(882).astype("f")
    levels = np.empty((len(times), 10, 10), dtype="f")
    for start in range(0, len(times), 128):
        segment = times[start : start + 128]
        offsets = np.rint(segment * 44100).astype(int)[:, None] + np.arange(-2646, 6174)
        frames = wave[offsets.clip(0, len(wave) - 1)].reshape(-1, 10, 882)
        power = abs(np.fft.rfft(frames * window)) ** 2
        bands = np.add.reduceat(
            power, [8, 16, 30, 50, 75, 100, 130, 165, 210, 270, 360], axis=2
        )
        levels[start : start + len(segment)] = 10 * np.log10(bands[:, :, :-1] + 1e-10)
    return levels


def candidates(notes, primary, wave, kit, drum, keys, fps):
    """返回补击在最终鼓轨的下标和训练、推理共用的证据。"""
    lanes = {key: i for i, key in enumerate(keys)}
    if not all(key in lanes for key in _HATS) or not min(
        len(kit), len(drum), len(wave)
    ):
        return None
    times = np.array([n.start for n in notes])
    pitches = np.array([n.pitch for n in notes])
    hats = np.flatnonzero(np.isin(pitches, _HATS))
    if not len(hats):
        return None
    t = times[hats]
    original = {n.start for n in primary if n.pitch in (*_HATS, 49)}
    snare = np.isin(pitches, _SNARES)
    kick = np.isin(pitches, _KICKS)
    on_snare = _near(t, times[snare])
    on_kick = _near(t, times[kick])
    added = np.array([v not in original for v in t])
    use = (pitches[hats] == 42) & added & (on_snare | on_kick)
    if not use.any():
        return None

    # 频带缺失时不能将底噪当成“这一下没打”的证据。
    levels = _levels(wave, t)
    peak = levels[:, 2:6].max(1)
    if peak.max() <= -90 or np.median(peak[:, -1] - peak.max(1)) < -50:
        return None
    tom = np.isin(pitches, (41, 43, 45, 47, 48, 50))
    solo = ~added & ~on_snare & ~on_kick & ~_near(t, times[tom])
    typical = np.median(peak[solo] if solo.sum() >= 5 else peak, axis=0)
    accent = peak[:, -1] - peak[:, :7].mean(1)
    cymbals = np.isin(pitches, (*_HATS, 49, 51, 52, 53, 55, 57, 59))
    alone = ~_near(times, times[cymbals], 0.06)

    def above_drum(group, overlap):
        strikes = times[group & alone]
        if len(strikes) < 3:
            return np.zeros(len(t))
        ref = _levels(wave, strikes)[:, 2:6].max(1)
        return (accent - np.median(ref[:, -1] - ref[:, :7].mean(1))) * overlap

    frames = np.rint(t * fps).astype(int)[:, None] + np.arange(-2, 3)
    features = []
    for scores in (kit, drum):
        local = scores[frames.clip(0, len(scores) - 1)][:, :, [lanes[k] for k in _HATS]]
        features.extend([local.max((1, 2)), local[:, :, 1].max(1)])
    x = np.column_stack(
        [
            *features,
            on_snare,
            on_kick,
            peak[:, -1] - levels[:, :2, -1].mean(1),
            peak[:, -1] - levels[:, 6:, -1].mean(1),
            (peak - typical)[:, -4:],
            above_drum(snare, on_snare),
            above_drum(kick, on_kick),
        ]
    )
    return hats[use], x[use]


def review(notes, primary, wave, kit, drum, keys, fps):
    evidence = candidates(notes, primary, wave, kit, drum, keys, fps)
    if evidence is None:
        return notes
    from .hat_weights import BIAS, WEIGHTS

    indices, x = evidence
    # 两个分支任一支持脚踩镲时保留同击。其余仅否决置信度低于约 12% 的补击。
    pedal = np.maximum(x[:, 1], x[:, 3])
    rejected = set(indices[(x @ WEIGHTS + BIAS < -2.0) & (pedal < 0.5)])
    return [note for i, note in enumerate(notes) if i not in rejected]
