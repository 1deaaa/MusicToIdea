"""从主唱干声恢复单音滑入与长音起伏。只写弯音轮，保留音符和已校准的力度。"""

from dataclasses import replace
import logging
from pathlib import Path

import numpy as np

from .schema import CanonicalNote, CanonicalTrack

_MODEL = Path(__file__).parents[1] / "vendor" / "swift_f0" / "model.onnx"
_HOP = 256
_RATE = 16000


def _pitch(wave):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(_MODEL), options, providers=["CPUExecutionProvider"])
    # SwiftF0 的感受野向过去和未来各覆盖约 11 帧。分块时只保留中心帧。
    count = len(wave) // _HOP
    pitch = np.empty(count)
    confidence = np.empty(count)
    for start in range(0, count, 1875):
        stop = min(start + 1875, count)
        left = max(0, start - 11)
        audio = wave[left * _HOP:(stop + 10) * _HOP]
        freq, prob = session.run(["pitch", "confidence"], {
            "audio": audio[None, :], "fmin": np.asarray(46.875, dtype=np.float32),
            "fmax": np.asarray(2093.75, dtype=np.float32),
        })
        center = slice(start - left, stop - left)
        pitch[start:stop] = freq[0, center]
        confidence[start:stop] = prob[0, center]
    frames = wave[:count * _HOP].reshape(count, _HOP)
    confidence[np.max(np.abs(frames), axis=1) < .001] = 0
    power = (frames ** 2).mean(axis=1)
    level = 10 * np.log10(power + np.r_[0, power[:-1]] + 1e-12)
    return (np.arange(count) * (_HOP / _RATE),
            69 + 12 * np.log2(np.maximum(pitch, 1) / 440), confidence, level)


def onset_bends(notes: list[CanonicalNote], time, pitch, confidence, level):
    """起音连续、音高偏离明显且很快回到谱面音高时才写入，避免把颤音或换音当成滑入。"""
    from scipy.ndimage import median_filter

    notes = sorted(notes, key=lambda n: n.start)
    bends = []
    previous_end = 0.
    for i, note in enumerate(notes):
        start = note.start
        overlap = previous_end > start
        previous_end = max(previous_end, note.end)
        if overlap or note.end - start < .24:
            continue
        # 弯音轮影响整个通道，和声进入前必须回零。
        if i + 1 < len(notes) and notes[i + 1].start < start + .23:
            continue
        lo, hi = np.searchsorted(time, [start + .008, start + .224])
        if hi - lo < 12 or confidence[lo:hi].min() < .85:
            continue
        db = level[lo:hi]
        if db.min() < max(-65, db.max() - 24):
            continue
        delta = median_filter(pitch[lo:hi] - note.pitch, 3, mode="nearest")
        if not .55 <= abs(delta[0]) <= 1.95 or abs(delta[1]) < .4:
            continue
        steps = abs(np.diff(delta))
        if (not np.isfinite(delta).all() or abs(delta[-4:]).max() > .28
                or steps.max() > .52 or steps.sum() > abs(delta[0]) + 1.):
            continue
        # 默认弯音范围上下各两个半音。音头与 note_on 对齐，稳定部分平滑收回原音。
        delta[-4:] *= [1., 2/3, 1/3, 0.]
        for j, value in enumerate(delta):
            when = float(time[lo+j]) if j else start
            bends.append((when, int(np.clip(round(value * 4096), -8192, 8191))))
    return bends


def _contours(delta, confidence, level, *, include_edges=False):
    """长音取两端稳定的部分。补查音头、音尾时只接受一段连续的可靠音高。"""
    from scipy.ndimage import gaussian_filter1d

    minimum = 8 if include_edges else 14
    if len(delta) < minimum:
        return
    # 越靠近辅音和呼吸处，对置信度和声压的要求越高。
    threshold, drop = (.90, 22) if include_edges else (.85, 24)
    valid = ((abs(delta) < 1.95) & (confidence > threshold)
             & (level > max(-65, level.max() - drop)))
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    if include_edges and len(edges) != 2:
        return
    for start, stop in edges.reshape(-1, 2):
        if stop - start < minimum:
            continue
        raw = delta[start:stop]
        smooth = gaussian_filter1d(raw, .75, mode="nearest")
        anchors = np.flatnonzero(abs(smooth) < .25)
        if len(anchors) < 3:
            continue
        left, right = anchors[0], anchors[-1] + 1
        if include_edges:
            # 允许从外侧滑向稳定音。没有回稳的滑出只交给连音判定，避免强行折返。
            if right <= len(raw) - 3:
                continue
            left, right = 0, len(raw)
        if right - left < minimum or abs(np.diff(raw[left:right])).max() > .48:
            continue
        values = smooth[left:right]
        if np.ptp(values) < .36 or abs(np.median(values)) > .30:
            continue
        # 保留音高起伏，减半持续偏移，避免把整段唱偏或音源偏调放大。
        values -= np.median(values) * .5
        values[:2] *= [0., .5]
        values[-2:] *= [.5, 0.]
        # 起止回零之后只剩微小波动时，不再牵动同一通道上前一个音的余响。
        if include_edges and abs(values).max() < .20:
            continue
        yield start + left, values


def _wheel_points(times, values):
    # MIDI 保持上一个轮值，帧间中点切换可避免曲线滞后半帧。
    for j, value in enumerate(values):
        when = times[j] - (_HOP / (2 * _RATE) if j else 0.)
        yield float(when), int(np.clip(round(value * 4096), -8192, 8191))


def _slide_to_next(note, following, start, time, pitch, confidence, level):
    """仅在前一个音的末端沿干声滑向后一个音，不改变换音时刻或重写后一个音头。"""
    from scipy.ndimage import gaussian_filter1d

    step = following.pitch - note.pitch
    if not (0 <= following.start - note.end <= .035 and 1 <= abs(step) <= 4):
        return
    lo, hi = np.searchsorted(time, [max(start, note.end - .24), note.end - .006])
    if hi - lo < 5 or note.end - time[hi - 1] > .025:
        return
    # 从换音处往前找到最后一次稳定在原音高的时刻。
    delta = pitch[lo:hi] - note.pitch
    db = level[lo:hi]
    valid = ((abs(delta) < 1.95) & (confidence[lo:hi] > .90)
             & (db > max(-65, db.max() - 24)))
    gaps = np.flatnonzero(~valid)
    offset = gaps[-1] + 1 if len(gaps) else 0
    if len(delta) - offset < 5:
        return
    values = gaussian_filter1d(delta[offset:], .65, mode="nearest")
    anchors = np.flatnonzero(abs(values) < .20)
    if not len(anchors):
        return
    values = values[anchors[-1]:]
    dest = values[-1]
    if len(values) < 5 or abs(dest) < .6 or step * dest <= 0 or abs(dest - step) > 1.5:
        return
    jumps = abs(np.diff(values))
    if jumps.max() > .55 or jumps.sum() > abs(dest) + .42:
        return
    values[0] = 0.
    yield from _wheel_points(time[hi - len(values):hi], values)
    yield following.start, 0


def _approach_pitch(note, stop, legato, time, pitch, confidence, level):
    """从可靠音头跟到首次站稳，允许较慢或超出弯音轮范围的滑入。"""
    from scipy.ndimage import gaussian_filter1d

    if stop - note.start < .135:
        return
    lo, hi = np.searchsorted(time, [note.start + .008, min(note.start + .5, stop) - .012])
    if hi - lo < 7:
        return
    delta = pitch[lo:hi] - note.pitch
    db = level[lo:hi]
    valid = ((abs(delta) < 4) & (confidence[lo:hi] > .90)
             & (db > max(-60, db.max() - 21)))
    for a, b in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
        # 允许开头有短辅音，不跨越中间的换气或音高断点。
        if a > 5:
            return
        if b - a < 7:
            continue
        raw = delta[a:b]
        values = gaussian_filter1d(raw, .7, mode="nearest")
        close = abs(values) < .27
        anchors = np.flatnonzero(close[:-1] & close[1:])
        if not len(anchors):
            return
        count = anchors[0] + 2
        values = values[:count]
        if (count < 6 or abs(values[0]) < .72 or abs(np.diff(raw[:count])).max() > .85
                or abs(np.diff(values)).sum() > abs(values[0]) + 1.):
            return
        # 不改变通道弯音范围。连奏时先留出余响，避免把上一音也拉偏。
        values = values.clip(-1.94, 1.94)
        values[-1] = 0.
        times = time[lo + a:lo + a + count].copy()
        if legato or a:
            values[0] = 0.
            values[1:4] *= [.15, .45, .75]
        else:
            times[0] = note.start
        yield from _wheel_points(times, values)
        return


def performance_bends(notes, time, pitch, confidence, level):
    """滑入优先。长音只使用本通道独奏的部分，起止处先回零。"""
    bends = onset_bends(notes, time, pitch, confidence, level)
    heads = {when for when, _ in bends}
    notes = sorted(notes, key=lambda n: n.start)
    previous_end = 0.
    for i, note in enumerate(notes):
        before = len(bends)
        solo = previous_end <= note.start
        start = max(previous_end, note.start + (.24 if note.start in heads else .04))
        previous_end = max(previous_end, note.end)
        end = note.end
        if i + 1 < len(notes):
            end = min(end, notes[i + 1].start)
        lo, hi = np.searchsorted(time, [start, end - .03])
        if end - start >= .25:
            for offset, values in _contours(
                pitch[lo:hi] - note.pitch, confidence[lo:hi], level[lo:hi]
            ):
                bends.extend(_wheel_points(time[lo + offset:hi], values))
                start = bends[-1][0] + .012
        if i + 1 < len(notes) and notes[i + 1].start not in heads:
            bends.extend(_slide_to_next(
                note, notes[i + 1], start, time, pitch, confidence, level
            ))
        # 已确认的滑入、长音和连音都优先。短暂起伏必须由完整单音独占通道。
        if (not solo or end != note.end or end - note.start < .15
                or note.start in heads or len(bends) != before):
            continue
        margin = _HOP / _RATE
        lo, hi = np.searchsorted(time, [note.start + margin, end - margin])
        for offset, values in _contours(
            pitch[lo:hi] - note.pitch, confidence[lo:hi], level[lo:hi], include_edges=True
        ):
            bends.extend(_wheel_points(time[lo + offset:hi], values))
    # 先给已有滑入、连音和长音让位，只使用音头到第一个弯音事件之间的空档。
    occupied = np.sort([when for when, _ in bends])
    previous_end = -np.inf
    for i, note in enumerate(notes):
        gap = note.start - previous_end
        previous_end = max(previous_end, note.end)
        if gap < 0:
            continue
        stop = note.end
        if i + 1 < len(notes):
            stop = min(stop, notes[i + 1].start)
        j = np.searchsorted(occupied, note.start - .001)
        if j < len(occupied):
            stop = min(stop, occupied[j])
        bends.extend(_approach_pitch(note, stop, gap < .08, time, pitch, confidence, level))
    return sorted(bends)


def restore_vocal_glides(tracks: list[CanonicalTrack], stems: dict) -> list[CanonicalTrack]:
    voices = [t for t in tracks if t.role in ("vocals", "lead_vocals") and t.notes and not t.default_muted]
    if len(voices) != 1:
        return tracks
    voice = voices[0]
    path = stems.get(voice.role)
    if (not path or voice.is_drum or "GAME" not in voice.name or voice.pitch_bends or
            any(c.number in (64, 100, 101) for c in voice.control_changes)):
        return tracks
    try:
        import soundfile as sf
        import soxr

        data, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = data.mean(axis=1)
        if rate != _RATE:
            wave = soxr.resample(wave, rate, _RATE)
        if len(wave) < _RATE // 4 or not np.isfinite(wave).all():
            return tracks
        bends = performance_bends(voice.notes, *_pitch(wave))
    except Exception as exc:
        # 模型加载与推理是附加步骤，失败时仍交付已经完成的转谱。
        logging.getLogger(__name__).warning("主唱滑音复核失败，保留原谱 %s：%s", path, exc)
        return tracks
    if not bends:
        return tracks
    return [replace(t, pitch_bends=bends) if t is voice else t for t in tracks]
