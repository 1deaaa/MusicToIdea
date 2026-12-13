"""在人声实际音区内，用音符中段的相对泛音强度匹配持续型 GM 音色。"""

from collections.abc import Callable

import numpy as np

from .choir import vocal_onset_groups
from .postprocess import in_instrument_range
from .schema import CanonicalTrack

DEFAULT_VOICE = 53
_ENSEMBLE = {48, 52, 53, 54, 89}
# MuseScore General SF3，SpessaSynth 4.4.16，16 kHz，力度 88。
# 分别在 45–55、57–67、69–81 每隔两半音取样，取 0.2–0.3 秒特征的中位数 × 100。
_PROFILES = {
    40: [[19, 71, 46, 31, 34, 17], [45, 53, 46, 33, 20, 33], [58, 46, 34, 33, 29, 25]],
    42: [[62, 52, 43, 23, 25, 22], [70, 47, 26, 29, 17, 28], [66, 34, 40, 30, 23, 26]],
    48: [[43, 57, 41, 29, 33, 30], [46, 60, 34, 38, 22, 26], [61, 46, 31, 44, 24, 22]],
    52: [[25, 38, 51, 47, 42, 32], [34, 63, 53, 30, 12, 20], [68, 55, 18, 12, 12, 11]],
    53: [[84, 40, 8, 23, 24, 14], [89, 14, 28, 9, 9, 11], [86, 12, 47, 8, 8, 9]],
    54: [[83, 41, 25, 16, 20, 16], [77, 56, 22, 20, 11, 10], [69, 62, 17, 12, 13, 14]],
    65: [[20, 44, 42, 36, 49, 39], [54, 47, 37, 31, 24, 40], [62, 51, 41, 30, 19, 13]],
    66: [[37, 54, 26, 44, 29, 47], [54, 53, 35, 25, 30, 36], [42, 33, 52, 57, 22, 18]],
    68: [[41, 38, 20, 57, 52, 22], [40, 33, 21, 56, 58, 21], [49, 57, 58, 27, 15, 16]],
    71: [[62, 9, 49, 6, 42, 44], [69, 8, 37, 11, 51, 40], [54, 18, 58, 23, 25, 16]],
    73: [[59, 43, 38, 39, 30, 28], [54, 48, 19, 50, 25, 28], [68, 53, 33, 15, 10, 9]],
    89: [[50, 64, 37, 25, 28, 18], [57, 69, 26, 24, 12, 10], [83, 44, 24, 19, 10, 6]],
}


def _spectrum(frame: np.ndarray, sr: int, pitch: int) -> np.ndarray | None:
    """提取前五个谐波和高次泛音群，压缩振幅后归一化。"""
    if len(frame) < sr * 0.06 or not np.isfinite(frame).all() or np.max(np.abs(frame)) < 1e-5:
        return None
    spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
    fundamental = 440 * 2 ** ((pitch - 69) / 12) * len(frame) / sr
    peaks = []
    for harmonic in range(1, 11):
        center = fundamental * harmonic
        radius = max(1, center * 0.045)
        band = spectrum[round(center - radius):round(center + radius) + 1]
        peaks.append(float(band.max(initial=0)))
    if max(peaks[:3]) < spectrum.max() * 0.15 or max(peaks) == 0:
        return None
    features = np.sqrt([*peaks[:5], max(peaks[5:])])
    return features / np.linalg.norm(features)


def match_vocal_program(track: CanonicalTrack, wave: np.ndarray, sr: int,
                        log_cb: Callable[[str], None] | None = None) -> int:
    """跨全曲均匀取样，按距离中位数选择单一音色，避免随单个字跳变。"""
    groups = vocal_onset_groups(track.notes)
    chords = sum(len(group) > 1 for group in groups)
    ensemble = chords > 0 and chords * 4 >= len(groups)
    notes = [n for n in track.notes if n.end - n.start >= 0.10 and 36 <= n.pitch <= 91]
    distances = []
    if not notes:
        return 52 if ensemble else DEFAULT_VOICE
    low, high = np.percentile([n.pitch for n in notes], [5, 95])
    programs = [
        p for p in _PROFILES if (not ensemble or p in _ENSEMBLE)
        and in_instrument_range(p, low) and in_instrument_range(p, high)
    ]
    for i in np.linspace(0, len(notes) - 1, min(len(notes), 64), dtype=int):
        note = notes[i]
        center = round(sr * (note.start + note.end) / 2)
        half = round(sr * min(0.05, (note.end - note.start) * 0.35))
        feature = _spectrum(wave[max(0, center - half):center + half], sr, note.pitch)
        if feature is None:
            continue
        register = 0 if note.pitch < 56 else 1 if note.pitch < 68 else 2
        refs = np.array([_PROFILES[p][register] for p in programs], dtype=float)
        refs /= np.linalg.norm(refs, axis=1, keepdims=True)
        distances.append(np.linalg.norm(refs - feature, axis=1))
    if not distances:
        return 52 if ensemble else DEFAULT_VOICE
    program = programs[int(np.argmin(np.median(distances, axis=0)))]
    if log_cb:
        log_cb(f"    [人声音色] 参考 {len(distances)} 个发音，匹配 GM {program}（从 0 起）")
    return program
