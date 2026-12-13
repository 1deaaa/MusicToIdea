"""与独立参考谱比较起音及发声时值。对齐只接收原声与参考谱，不访问预测结果。"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from math import isfinite

from core.midi.schema import CanonicalTrack


def _groups(tracks, warp, percussion, collapse, start, end):
    groups = defaultdict(list)
    for tr in tracks:
        if tr.default_muted:
            continue
        if percussion and not (tr.is_drum or tr.program == 47):
            continue
        if not percussion and tr.is_drum:
            continue
        for n in tr.notes:
            time = warp(n.start)
            if start <= time < end:
                groups[0 if percussion else n.pitch].append(time)
    for pitch, times in groups.items():
        times.sort()
        if collapse:
            kept = []
            for t in times:
                if not kept or t - kept[-1] > 0.035:
                    kept.append(t)
            groups[pitch] = kept
    return groups


def match_onsets(reference, estimate, tolerance):
    """同音高排序后做最大基数的一对一匹配，密集重复音不会共享命中。"""
    hits = 0
    for pitch, times in reference.items():
        predicted = estimate.get(pitch, ())
        i = 0
        for t in times:
            while i < len(predicted) and predicted[i] < t - tolerance:
                i += 1
            if i < len(predicted) and predicted[i] <= t + tolerance:
                hits += 1
                i += 1
    nr = sum(map(len, reference.values()))
    ne = sum(map(len, estimate.values()))
    return _metrics(nr, ne, hits)


def _metrics(nr, ne, hits):
    return {
        "reference": nr,
        "estimate": ne,
        "matched": hits,
        "precision": round(100 * hits / ne, 2) if ne else None,
        "recall": round(100 * hits / nr, 2) if nr else None,
        "f1": round(200 * hits / (nr + ne), 2) if nr + ne else None,
    }


def _activity(tracks, warp, start, end):
    """将同度齐奏合并为互斥的 50 毫秒帧区间。跨入片段的长音仍计入发声时长。"""
    intervals = defaultdict(list)
    for tr in tracks:
        if tr.default_muted or tr.is_drum:
            continue
        for n in tr.notes:
            left = round(max(start, warp(n.start)) * 20)
            right = round(min(end, warp(n.end)) * 20)
            if right > left:
                intervals[n.pitch].append((left, right))
    for pitch, rows in intervals.items():
        merged = []
        for left, right in sorted(rows):
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        intervals[pitch] = merged
    return intervals


def _compare_activity(a, b):
    def length(rows):
        return sum(right - left for seq in rows.values() for left, right in seq)

    hits = 0
    for pitch in a.keys() & b.keys():
        left, right = a[pitch], b[pitch]
        i = j = 0
        while i < len(left) and j < len(right):
            x, y = left[i], right[j]
            hits += max(0, min(x[1], y[1]) - max(x[0], y[0]))
            if x[1] <= y[1]:
                i += 1
            else:
                j += 1
    return dict(frame_ms=50, **_metrics(length(a), length(b), hits))


def compare_scores(
    reference: Sequence[CanonicalTrack],
    estimate: Sequence[CanonicalTrack],
    warp: Callable[[float], float] = float,
    *,
    start=0.0,
    end=None,
    program=None,
) -> dict:
    if (
        not isfinite(start)
        or start < 0
        or (end is not None and (not isfinite(end) or end <= start))
    ):
        raise ValueError("请使用有效秒数，结束时刻须大于非负的开始时刻。")
    if program is not None:
        if not 0 <= program <= 127:
            raise ValueError("GM 音色编号应为 0 到 127。")
        reference = [t for t in reference if not t.is_drum and t.program == program]
        estimate = [t for t in estimate if not t.is_drum and t.program == program]
    report = {"scope": dict(start=start, end=end, program=program)}
    end = float("inf") if end is None else end
    for label, percussion, collapse in (
        ("pitched", False, False),
        ("unique_pitch", False, True),
        ("percussion", True, True),
    ):
        a = _groups(reference, warp, percussion, collapse, start, end)
        b = _groups(estimate, float, percussion, collapse, start, end)
        report[label] = {
            str(ms): match_onsets(a, b, ms / 1000) for ms in (50, 100, 200)
        }
    report["pitch_activity"] = _compare_activity(
        _activity(reference, warp, start, end), _activity(estimate, float, start, end)
    )
    return report


def _alignment_path(score, spectrum):
    """允许音频首尾留白。仅保存回溯方向和两行累计分，限制长录音内存使用。"""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    h, w = score.shape[1], spectrum.shape[1]
    if h > 2 * w:
        raise ValueError("原声过短，无法覆盖参考谱。")
    steps = np.zeros((h, w), dtype=np.uint8)
    prev2 = np.full(w + 2, -1e6, dtype=np.float32)
    prev = np.zeros_like(prev2)
    old = np.zeros(w, dtype=np.float32)
    for k in range(h):
        similarity = np.einsum("i,ij->j", score[:, k], spectrum)
        paths = np.stack([prev[1:-1], prev2[1:-1] + old - 0.14, prev[:-2] - 0.14])
        steps[k] = paths.argmax(axis=0)
        current = np.full_like(prev, -1e6)
        current[2:] = paths.max(axis=0) + similarity
        prev2, prev, old = prev, current, similarity

    k, j = h - 1, int(prev.argmax()) - 2
    path = []
    while k >= 0:
        if j < 0:
            raise ValueError("原声过短，无法覆盖参考谱。")
        path.append((k, j))
        step = steps[k, j]
        k -= 2 if step == 1 else 1
        j -= 2 if step == 2 else 1
    x, y = np.array(path[::-1]).T
    ticks = np.arange(h)
    mapped = np.interp(ticks, x, y)
    return ticks + gaussian_filter1d(mapped - ticks, 10)


def align_reference(reference: Sequence[CanonicalTrack], audio_path):
    """用半音频谱和参考谱音高活动计算时间映射，返回秒数函数与诊断。"""
    import librosa
    import numpy as np
    import soundfile as sf
    import soxr
    from scipy.ndimage import uniform_filter1d

    notes = [
        n
        for tr in reference
        if not tr.is_drum and not tr.default_muted
        for n in tr.notes
        if 24 <= n.pitch < 108
    ]
    if not notes:
        raise ValueError("对齐需要可用的有调声部，纯鼓谱请直接使用同时间轴参考。")
    frames = round(max(n.end for n in notes) * 20) + 1
    info = sf.info(audio_path)
    if frames * info.duration * 20 > 150_000_000:
        raise ValueError("对齐矩阵过大，请分段评测。")
    wave, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    mono = soxr.resample(wave.mean(axis=1), sr, 12800)
    if len(mono) < 12800 or np.max(np.abs(mono)) < 1e-5:
        raise ValueError("原声音频太短或静音，无法对齐。")
    z = np.abs(
        librosa.cqt(
            mono, sr=12800, hop_length=640, fmin=librosa.midi_to_hz(24), n_bins=84
        )
    )
    z = np.sqrt(z / np.maximum(z.mean(axis=1, keepdims=True), 1e-5))
    z = np.maximum(z - uniform_filter1d(z, 9, axis=0) * 0.8, 0)
    score = np.zeros((84, frames), np.float32)
    for note in notes:
        first = round(note.start * 20)
        score[note.pitch - 24, first : max(round(note.end * 20), first + 1)] = 1
    for values in (score, z):
        values /= np.maximum(np.linalg.norm(values, axis=0), 1e-6)
    path = _alignment_path(score, z)
    ticks = np.arange(frames)
    delay = (path - ticks) / 20

    def warp(t):
        # 尾声如只剩打击乐，沿用最后的时差，避免把多个尾音挤到同一时刻。
        return float(t + np.interp(t * 20, ticks, delay))

    offsets = [round(float(path[i] - i) / 20, 3) for i in range(0, frames, 200)]
    return warp, offsets
