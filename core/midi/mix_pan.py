"""用分轨提出固定声像，再用原录音核对合奏中的实际偏向。"""

from dataclasses import replace
from pathlib import Path
from typing import Mapping

import numpy as np

from . import mix_dynamics
from .mix_dynamics import _FPS
from .schema import CanonicalCC, CanonicalTrack


def _stem(track):
    if track.is_drum:
        return "drums"
    if track.role == "vocals":
        return None
    family = track.program // 8
    if family == 0:
        return "piano"
    if family == 3:
        return "guitar"
    if 5 <= family <= 9:
        return "other"
    return None


def _difference(power):
    return 10 * np.log10((power[:, 1] + 1e-12) / (power[:, 0] + 1e-12))


def _offset(path, mix_power):
    power = mix_dynamics._recording_power(path, stereo=True)
    if power is None or not np.isfinite(power).all() or power.mean() < mix_power * 0.001:
        return 0
    seconds = power[:len(power) // _FPS * _FPS].reshape(-1, _FPS, 2).mean(axis=1)
    level = seconds.sum(axis=1)
    active = seconds[level > level.max() * 0.01]
    if len(active) < 12:
        return 0
    delta = _difference(active)
    center = np.median(delta)
    # 交替出现的左右两把吉他不应被整组推向一侧。
    if np.mean(np.sign(center) * delta > 1) < 0.75:
        return 0
    # 等功率声像在中央附近每 dB 约 4.7 格。只取部分偏移，最多偏半程。
    return int(np.clip(np.rint(3.6 * center), -32, 32))


def position_ensemble(
    tracks: list[CanonicalTrack], mix: Path, stems: Mapping[str, Path]
) -> list[CanonicalTrack]:
    """仅为新合奏写入起始 CC10。原有声像、独奏和单声道录音保持原样。"""
    active = [t for t in tracks if t.notes and not t.default_muted]
    if len(active) < 3 or any(c.number == 10 for t in active for c in t.control_changes):
        return tracks
    roles = {_stem(t) for t in active}.intersection(stems)
    if not roles:
        return tracks
    audio = mix_dynamics._recording_power(mix, stereo=True)
    if audio is None or not np.isfinite(audio).all() or audio.max() < 1e-10:
        return tracks
    # 每 200 毫秒比较一次。原曲接近居中时无需读取各分轨。
    audio = audio[:len(audio) // 10 * 10].reshape(-1, 10, 2).mean(axis=1)
    level = audio.sum(axis=1)
    audible = level > level.max() * 0.001
    if not audible.any() or np.abs(_difference(audio[audible])).mean() < 0.8:
        return tracks
    offsets = {r: _offset(stems[r], audio.mean()) for r in roles}
    if not any(offsets.values()):
        return tracks

    groups = {}
    for track in active:
        groups.setdefault(offsets.get(_stem(track), 0), []).append(track)
    predicted = np.zeros_like(audio)
    for offset, group in groups.items():
        power = mix_dynamics._score_power(group, len(audio) * 10).reshape(-1, 10).mean(axis=1)
        side = np.sin(offset * np.pi / 128)
        predicted += power[:, None] * np.array([1 - side, 1 + side])
    level = predicted.sum(axis=1)
    use = audible & (level > level.max() * 0.001)
    if use.sum() < 60:
        return tracks
    target = _difference(audio[use])
    error = np.abs(target - _difference(predicted[use])).mean()
    baseline = np.abs(target).mean()
    if baseline - error < max(0.15, 0.1 * baseline):
        return tracks

    def position(track):
        offset = offsets.get(_stem(track), 0)
        if not offset or track.default_muted or not track.notes:
            return track
        pan = CanonicalCC(number=10, value=64 + offset, time=0)
        return replace(track, control_changes=[pan, *track.control_changes])

    return [position(t) for t in tracks]
