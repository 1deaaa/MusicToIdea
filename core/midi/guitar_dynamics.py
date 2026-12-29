"""用吉他分轨的声学包络约束多声部合奏的动态。"""

from dataclasses import replace

import numpy as np

from .postprocess import separate_phrases
from .schema import CanonicalCC, CanonicalNote, CanonicalTrack

_FRAME = .020
_SAMPLES = 320  # MuScriptor 输入为单声道 16 kHz。


def _decay(program, frames):
    # 过载的压缩使拨弦后段仍有明显能量。
    seconds = .64 if program == 29 else .32
    return np.exp(-np.arange(frames) * _FRAME / seconds)


def _power(tracks, count):
    # 平方力度近似振幅，因此用四次方叠加功率。拨弦随时间衰减，留出短释放段。
    predicted = np.zeros(count)
    for track in tracks:
        for note in track.notes:
            start = round(note.start / _FRAME)
            length = max(3, round((note.end - note.start) / _FRAME) + 3)
            segment = predicted[start:start + length]
            segment += (note.velocity / 100) ** 4 * _decay(track.program, segment.size)
    return predicted


def _envelope(power, width):
    from scipy.ndimage import gaussian_filter1d

    return 10 * np.log10(gaussian_filter1d(power, width / _FRAME) + 1e-10)


def _clean_passages(clean, drive):
    """只收集有多次持续拨弦的交替乐句，排除扫弦和长时间并奏。"""
    for phrase in separate_phrases(clean.notes):
        start, end = phrase[0].start, max(n.end for n in phrase)
        if sum(b.start - a.start > .5 for a, b in zip(phrase, phrase[1:])) < 3:
            continue
        if sum(n.end - n.start >= .5 for n in phrase) < 3:
            continue
        if any(n.start < end - .75 and n.end > start + .75 for n in drive.notes):
            continue
        if any(abs(n.end - start) < 1.4 or abs(n.start - end) < 1.4 for n in drive.notes):
            yield phrase, start, end


def _clean_expression(tracks, observed):
    """净音长和弦与过载交接时，用 CC11 保留拨弦后仍在变化的原曲动态。"""
    if (len(tracks) != 2 or {t.program for t in tracks} != {26, 29}
            or any(not t.notes or t.default_muted or t.control_changes or t.pitch_bends for t in tracks)):
        return tracks
    clean, drive = sorted(tracks, key=lambda t: t.program)
    passages = list(_clean_passages(clean, drive))
    if not passages:
        return tracks
    source = _envelope(observed, .08)
    model = _envelope(_power(tracks, len(source)), .08)
    active = (source > np.percentile(source, 98) - 18) & (model > -14)
    if np.count_nonzero(active) < 25:
        return tracks
    error = source - model
    error -= np.median(error[active])
    controls = []
    adjusted = {}
    for phrase, start, end in passages:
        left, right = max(0, int(start / _FRAME)), round(end / _FRAME)
        if right > len(error) or np.count_nonzero(active[left:right]) < .5 * (right - left):
            continue
        low, high = np.percentile(error[left:right][active[left:right]], [10, 90])
        if high - low < 6:
            continue
        # CC11 只能衰减。整句按同一比例留出渐强余量，最高力度仍遵守原来的上限。
        headroom = min(6., high, 40 * np.log10(120 / max(n.velocity for n in phrase)))
        if headroom <= 0:
            continue
        gain = 10 ** (headroom / 40)
        for n in phrase:
            adjusted[id(n)] = replace(n, velocity=round(n.velocity * gain))
        # 每 40 ms 采样一次，忽略单级抖动。释放后复位，避免影响下一句。
        last = 127
        for frame in range(left, right, 2):
            db = np.clip(.85 * error[frame] - headroom, -12, 0)
            value = round(127 * 10 ** (db / 40))
            if abs(value - last) >= 2:
                controls.append(CanonicalCC(11, value, frame * _FRAME))
                last = value
        controls.append(CanonicalCC(11, 127, end + .15))
    if not adjusted:
        return tracks
    revised = replace(clean, notes=[adjusted.get(id(n), n) for n in clean.notes], control_changes=controls)
    return [revised if t is clean else t for t in tracks]


def _fit_chord(original, current, error, total_power, rate):
    """按各弦实际发声期间在和弦中的功率占比分摊误差。"""
    def adjust(base: CanonicalNote, note: CanonicalNote) -> CanonicalNote:
        start = min(len(error) - 1, max(0, round(note.start / _FRAME)))
        stop = max(start + 1, round(note.end / _FRAME))
        local = error[start:stop]
        # 同一音的起始功率在加权平均时约掉。邻弦重拨时，旧音只承担较小的修正。
        weight = _decay(current.program, local.size) / total_power[start:stop]
        correction = rate * np.average(local, weights=weight)
        # 两轮共用原始力度的限幅，避免把漏抄声部的响度全补给单音。
        initial = max(1, base.velocity)
        change = 40 * np.log10(max(1, note.velocity) / initial) + correction
        velocity = round(initial * 10 ** (np.clip(change, -8, 2) / 40))
        return replace(note, velocity=max(1, min(120, velocity)))

    notes = [adjust(a, b) for a, b in zip(original.notes, current.notes)]
    return replace(current, notes=notes)


def balance_guitar_velocities(
    tracks: list[CanonicalTrack], wave_16k: np.ndarray
) -> list[CanonicalTrack]:
    """先校正整组拨弦力度，再复核净音长和弦的持续动态。"""
    count = wave_16k.size // _SAMPLES
    if count < 50 or not tracks or any(t.has_native_velocity or t.is_drum for t in tracks):
        return tracks
    frames = wave_16k[:count * _SAMPLES].reshape(count, _SAMPLES)
    observed = np.mean(frames ** 2, axis=1)
    source_db = _envelope(observed, .06)
    peak = np.percentile(source_db, 98)
    if peak < -80:
        return tracks
    balanced = tracks
    # 一轮校正后，叠奏各弦的相对强弱会改变。重算一次，用较小步幅补剩余误差。
    for rate in (.85, .60):
        midi_db = _envelope(_power(balanced, count), .06)
        active = (midi_db > -14) & (source_db > peak - 25)
        if np.count_nonzero(active) < 25:
            return tracks
        error = source_db - midi_db
        error -= np.median(error[active])
        power = np.maximum(10 ** (midi_db / 10), .04)
        balanced = [_fit_chord(a, b, error, power, rate) for a, b in zip(tracks, balanced)]
    return _clean_expression(balanced, observed)
