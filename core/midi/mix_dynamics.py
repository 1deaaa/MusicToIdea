"""用未分离的原录音检查自动合奏中同一时刻的整体强弱。"""

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from .schema import CanonicalTrack

_FPS = 50
_MAIN_DRUMS = (35, 36, 38, 40)
# 三套音源回放中，等力度的低音和主鼓击通常比其他声部响。
# 这里只估计它们在合奏中占用的功率，不直接放大这些音符。
_FAMILY_POWER = {0: 1.5, 4: 4.0}


def _recording_power(path: Path) -> np.ndarray | None:
    """按声道分别平方，防止反相抵消。分块读取，不再保留一份整曲波形。"""
    import soundfile as sf

    try:
        with sf.SoundFile(path) as source:
            if source.samplerate % _FPS or len(source) < source.samplerate * 10:
                return None
            hop = source.samplerate // _FPS
            blocks = []
            for block in source.blocks(
                blocksize=hop * 500, dtype="float32", always_2d=True
            ):
                size = len(block) // hop * hop
                if size:
                    frames = block[:size].reshape(-1, hop, source.channels)
                    blocks.append((frames * frames).mean(axis=(1, 2)))
            return np.concatenate(blocks) if blocks else None
    except (OSError, sf.LibsndfileError) as exc:
        logging.getLogger(__name__).warning(
            "无法读取合奏力度参考 %s，保留原力度：%s", path, exc
        )
        return None


def _score_power(tracks, frames):
    """用发音密度与自然衰减估计合奏功率，不依赖用户当前选用的音源。"""
    power = np.zeros(frames)
    for track in tracks:
        family = track.program // 8
        weight = 1.0 if track.is_drum else _FAMILY_POWER.get(family, 1.0)
        if track.is_drum:
            decay = 0.07
        else:
            decay = 0.5 if family in (0, 1, 3, 4) else 4.0
        for note in track.notes:
            start = int(note.start * _FPS)
            if not 0 <= start < frames:
                continue
            stop = max(start + 2, int(note.end * _FPS))
            span = power[start : stop + 15]
            age = np.arange(len(span))
            release = np.maximum(0, age - (stop - start)) / 4
            scale = 6.0 if track.is_drum and note.pitch in _MAIN_DRUMS else weight
            span += scale * (note.velocity / 100) ** 4 * np.exp(-age / (_FPS * decay) - release)
    return power


def _relative_gain(audio, score):
    from scipy.ndimage import gaussian_filter1d

    # 80 ms 平滑会覆盖快琶音和鼓的瞬态。只比较两侧都确实发声的位置。
    smooth = gaussian_filter1d(np.stack((audio, score)), 4, axis=1)
    reference, estimate = 10 * np.log10(1e-10 + np.maximum(0, smooth))
    active = (reference > reference.max() - 30) & (estimate > estimate.max() - 36)
    if active.sum() < 100:
        return None
    # 缺轨或原声与谱面错位时，相同时间点的响度差不能解释为力度问题。
    a, b = reference[active], estimate[active]
    if min(a.std(), b.std()) < 0.5 or np.corrcoef(a, b)[0, 1] < 0.35:
        return None
    diff = reference - estimate
    residual = np.where(active, diff - np.median(diff[active]), 0)
    # 只补偿部分偏差，单次估计修正不超过 3.6 dB。
    correction = 0.45 * np.clip(gaussian_filter1d(residual.clip(-10, 10), 1.5), -8, 8)
    correction[~active] = 0
    return 10 ** (correction / 40)


def balance_mix_dynamics(
    tracks: list[CanonicalTrack], path: Path
) -> list[CanonicalTrack]:
    """仅在新生成、有持续鼓组的多轨总谱上校正。保留分轨及原有表情事件。"""
    active = [t for t in tracks if t.notes and not t.default_muted]
    if sum(not t.is_drum for t in active) < 2 or not any(
        t.is_drum and len(t.notes) >= 64 for t in active
    ):
        return tracks
    audio = _recording_power(path)
    if audio is None or not np.isfinite(audio).all() or audio.max() < 1e-10:
        return tracks
    gain = _relative_gain(audio, _score_power(active, len(audio)))
    if gain is None:
        return tracks

    def adjust(track):
        if (
            not track.notes
            or track.default_muted
            or track.pitch_bends
            or any(cc.number in (7, 11) and cc.time > 0 for cc in track.control_changes)
        ):
            return track
        if not track.is_drum and track.program // 8 == 4:
            return track
        notes = []
        for note in track.notes:
            frame = int(note.start * _FPS)
            velocity = note.velocity
            if 0 <= frame < len(gain) and (
                not track.is_drum or note.pitch in _MAIN_DRUMS
            ):
                velocity = min(127, max(1, round(velocity * gain[frame])))
            notes.append(
                note if velocity == note.velocity else replace(note, velocity=velocity)
            )
        return replace(track, notes=notes)

    return [adjust(t) for t in tracks]
