"""按分轨里的谐波走势恢复吉他、贝斯与管乐弯音，保护同通道和弦与已有表情。"""

from dataclasses import replace
import logging

import numpy as np

from .schema import CanonicalTrack
from .solo_dynamics import balance_sax_repeats

_RATE = 16000
_STEP = .010
_FFT = 4096


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _isolated(notes):
    """弯音轮影响整个通道。长音部分重叠时，只允许在独奏区间写入并回零。"""
    ordered = sorted(notes, key=lambda n: n.start)
    starts = np.array([n.start for n in ordered])
    ends = np.array([n.end for n in ordered])
    held_until = np.maximum.accumulate(ends)
    for i, n in enumerate(ordered):
        if not .18 <= n.end - n.start <= 10:
            continue
        times = np.arange(n.start + .025, n.end - .015, _STEP)
        free = np.ones(len(times), dtype=bool)
        # 进入和弦前留出 10 ms，离开后让前音先衰减 40 ms。
        first = np.searchsorted(held_until, times[0] - .04, side="right")
        stop = np.searchsorted(starts, times[-1] + .01)
        for j in range(first, stop):
            if j != i:
                free &= (times < starts[j] - .01) | (times > ends[j] + .04)
        for a, b in _runs(free):
            if b - a >= 14:
                yield n.pitch, times[a:b]


def _harmonics(wave, pitch, times, *, half_window=400):
    """在每个谐波附近找局部峰，以对数幅度抛物线插值估计相对十二平均律的偏移。"""
    from scipy.fft import rfft

    indices = np.rint(times * _RATE).astype(int)[:, None] + np.arange(-half_window, half_window)
    frames = wave[indices.clip(0, len(wave) - 1)]
    spectrum = abs(rfft(frames * np.hanning(2 * half_window).astype('f'), n=_FFT, axis=1))
    level = np.linalg.norm(spectrum, axis=1)
    peaks = np.zeros_like(spectrum)
    mid = spectrum[:, 1:-1]
    peaks[:, 1:-1] = mid * ((mid > spectrum[:, :-2]) & (mid >= spectrum[:, 2:]))
    centers = 440 * 2 ** ((pitch - 69) / 12) * np.arange(1, 11) * _FFT / _RATE
    deviation = np.zeros((len(times), len(centers)))
    weight = np.zeros_like(deviation)
    for j, center in enumerate(centers):
        lo = max(1, int(center * 2 ** (-2.1 / 12)))
        hi = min(spectrum.shape[1] - 1, int(center * 2 ** (2.1 / 12)) + 1)
        if hi <= lo:
            continue
        segment = peaks[:, lo:hi]
        idx = lo + segment.argmax(1)
        bins = spectrum[np.arange(len(times))[:, None], idx[:, None] + [-1, 0, 1]]
        a, b, c = np.log(bins + 1e-8).T
        shift = (.5 * (c - a) / np.maximum(2 * b - a - c, 1e-6)).clip(-.5, .5)
        deviation[:, j] = 12 * np.log2((idx + shift) / center)
        strength = segment.max(1) / (level + 1e-6)
        weight[:, j] = np.where((strength > .022) & (abs(deviation[:, j]) < 2), np.sqrt(strength), 0)
    return deviation, weight, level


def _contours(deviation, weight, level, *, min_partials=3):
    from scipy.ndimage import gaussian_filter1d, median_filter

    # 支持同一偏移的谐波要足够多，且占有效谐波权重的一半以上。
    close = abs(deviation[:, :, None] - deviation[:, None, :]) <= .18
    votes = (close * weight[:, None, :]).sum(2) * (weight > 0)
    selected = close[np.arange(len(level)), votes.argmax(1)] * weight
    mass = selected.sum(1)
    delta = (selected * deviation).sum(1) / np.maximum(mass, 1e-8)
    valid = ((selected > 0).sum(1) >= min_partials) & (mass > .5 * weight.sum(1))
    valid &= (abs(delta) < 1.9) & (level > max(1., .1 * level.max()))
    valid[1:-1] |= valid[:-2] & valid[2:] & (abs(delta[2:] - delta[:-2]) < .18)
    for a, b in _runs(valid):
        if b - a < 8:
            continue
        raw = median_filter(delta[a:b], size=3, mode="nearest")
        if abs(np.diff(raw)).max() > .45:
            continue
        curve = gaussian_filter1d(raw, .85, mode="nearest")
        if np.ptp(curve) < .30 or np.count_nonzero(abs(curve) < .25) < 3:
            continue
        # 减少整条弦偏调的影响，两端回零，避免改变前后音的音高。
        curve -= .5 * np.median(curve)
        curve[[0, -1]] = 0
        curve[[1, -2]] *= .5
        yield a, curve


def _periodic(wave, pitch, times, curve):
    """混合录音里，其他弦的泛音可能碰巧一致。还要能在波形中找回这一周期。"""
    lag = np.rint(_RATE / 440 * 2 ** ((69 - pitch - curve) / 12)).astype(int)
    indices = np.rint(times * _RATE).astype(int)[:, None] + np.arange(-320, 320)
    a = wave[indices.clip(0, len(wave) - 1)]
    b = wave[(indices + lag[:, None]).clip(0, len(wave) - 1)]
    similarity = 2 * (a * b).sum(1) / ((a * a + b * b).sum(1) + 1e-8)
    return np.median(similarity) >= .7


def _analyses(wave, pitch, times, instrument):
    """先检查三条谐波。管乐通常和其他乐器共用分轨，不放宽到两条。"""
    short = _harmonics(wave, pitch, times)
    yield short, 3
    if instrument in ("sax", "brass"):
        return
    if instrument == "guitar":
        # 低于标准调弦的 E2，不凭两条谐波区分吉他与串入的贝斯。
        if pitch < 40:
            return
        yield short, 2
    yield _harmonics(wave, pitch, times, half_window=640), 2


def _phrases(wave, pitch, times, instrument):
    for features, partials in _analyses(wave, pitch, times, instrument):
        detected = False
        for start, curve in _contours(*features, min_partials=partials):
            # 两条谐波也可能来自采样自带的轻微起伏。吉他只补跨度至少半个半音的滑动。
            if instrument == "guitar" and partials == 2 and np.ptp(curve) < .50:
                continue
            if instrument != "guitar" or partials == 2:
                # 管乐采样常自带颤音，铜管只跟随持续至少 50 ms 的半音级滑动。
                frames = 5 if instrument in ("sax", "brass") else 3
                depth = .50 if instrument == "brass" else .30
                if not any(b - a >= frames for a, b in _runs(abs(curve) > depth)):
                    continue
            section = times[start:start + len(curve)]
            if _periodic(wave, pitch, section, curve):
                detected = True
                yield section, curve
        if detected:
            break


def _bends(wave, notes, *, instrument="guitar"):
    events = []
    for pitch, times in _isolated(notes):
        if times[-1] + .025 > len(wave) / _RATE:
            continue
        for section, curve in _phrases(wave, pitch, times, instrument):
            for t, value in zip(section, curve):
                wheel = max(-8192, min(8191, round(float(value) * 4096)))
                events.append((float(t - .5 * _STEP), wheel))
    return sorted(events)


def restore_guitar_glides(tracks: list[CanonicalTrack], stems: dict) -> list[CanonicalTrack]:
    return _restore_glides(tracks, stems.get("guitar"), "guitar", range(24, 32))


def restore_bass_glides(tracks: list[CanonicalTrack], stems: dict) -> list[CanonicalTrack]:
    # 不推断合成贝斯的音高调制。低音分轨有多个声部时，无法确定滑音来自哪一轨。
    if sum(t.role == "bass" and not t.default_muted and not t.is_drum and bool(t.notes)
           for t in tracks) != 1:
        return tracks
    return _restore_glides(tracks, stems.get("bass"), "bass", range(32, 38))


def restore_wind_glides(tracks: list[CanonicalTrack], stems: dict) -> list[CanonicalTrack]:
    """只用本轨对应的录音，排除合成铜管及未验证的其他木管。"""
    for role in ("wind", "other"):
        tracks = _restore_glides(tracks, stems.get(role), role, (*range(56, 62), *range(64, 68)))
    return tracks


def _restore_glides(tracks, path, role, programs):
    eligible = [i for i, t in enumerate(tracks)
                if t.role == role and t.program in programs and t.notes
                and not t.default_muted and not t.is_drum and not t.pitch_bends
                and not any(cc.number in (64, 66, 100, 101) for cc in t.control_changes)]
    if not path or not eligible:
        return tracks
    try:
        import soundfile as sf
        import soxr

        data, rate = sf.read(path, dtype="float32", always_2d=True)
        if len(data) < rate * .18:
            return tracks
        wave = data.mean(1)
        del data
        if rate != _RATE:
            wave = soxr.resample(wave, rate, _RATE)
        if not np.isfinite(wave).all():
            return tracks
        result = list(tracks)
        for i in eligible:
            instrument = role
            if role in ("wind", "other"):
                instrument = "brass" if tracks[i].program < 64 else "sax"
            points = _bends(wave, tracks[i].notes, instrument=instrument)
            if points:
                notes = tracks[i].notes
                if instrument == "sax" and not any(cc.number in (7, 11) for cc in tracks[i].control_changes):
                    notes = balance_sax_repeats(notes, points, wave, _RATE)
                result[i] = replace(tracks[i], notes=notes, pitch_bends=points)
        return result
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logging.getLogger(__name__).warning("弯音复核失败，保留原谱 %s：%s", path, exc)
        return tracks
