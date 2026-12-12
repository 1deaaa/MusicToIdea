"""比较立体声和、差通道，仅在两者共同支持时提出独立试听轨。"""

from bisect import bisect_left, bisect_right
from statistics import median

import numpy as np

from .recovery import PitchTimeline, index_onsets, has_onset
from .schema import CanonicalNote, CanonicalTrack


def mid_side(audio):
    """输入为名义幅度对齐的双通道音频。拒绝双单声道、单边和近似反相信号。"""
    if audio.ndim != 2 or audio.shape[1] != 2 or not len(audio):
        raise ValueError("请提供双声道原曲。")
    left, right = audio.T
    energy = np.linalg.norm(audio, axis=0)
    if not np.isfinite(energy).all() or min(energy) < 1e-5:
        raise ValueError("双声道原曲中有无效或静音通道。")
    correlation = float(np.dot(left, right) / energy[0] / energy[1])
    if abs(correlation) > 0.998:
        raise ValueError("左右声道几乎相同或反相，缺少可供独立核对的立体声信息。")
    return (left + right) * 0.5, (left - right) * 0.5


def stereo_candidates(
    tracks, mid, side, *, start=0, end=float("inf"), observations=None
):
    """按同音高和起音差一对一匹配，优先保留时间差小的配对。"""
    source = [
        n for tr in tracks if not tr.is_drum and not tr.default_muted for n in tr.notes
    ]
    if not source:
        raise ValueError("目标工程内缺少开启的有调声部。")
    timeline = PitchTimeline(source)
    upper_octaves = index_onsets((n.pitch + 12, n.start) for n in source)
    levels = sorted((n.start, n.velocity) for n in source)
    by_pitch = {}
    for n in sorted(side, key=lambda x: x.start):
        by_pitch.setdefault(n.pitch, []).append(n)
    pairs = []
    for i, n in enumerate(mid):
        if not start <= n.start < end:
            continue
        limit = min(end, n.end, timeline.gap_end(n))
        if limit - n.start < 0.065:
            continue
        seq = by_pitch.get(n.pitch, [])
        lo = bisect_left(seq, n.start - 0.06, key=lambda x: x.start)
        hi = bisect_right(seq, n.start + 0.06, key=lambda x: x.start)
        for j in range(lo, hi):
            peer = seq[j]
            stop = min(limit, peer.end)
            confidence = (n.confidence + peer.confidence) * 0.5
            if stop - n.start >= 0.065 and confidence >= 0.4:
                pairs.append((abs(n.start - peer.start), -confidence, i, j, stop))

    used_mid, used_side = set(), set()
    accepted = []
    for _, _, i, j, stop in sorted(pairs):
        key = (mid[i].pitch, j)
        if i not in used_mid and key not in used_side:
            used_mid.add(i)
            used_side.add(key)
            accepted.append((mid[i], stop))
    draft = CanonicalTrack(
        "Stereo support", program=0, role="recovered", source_engine="mid_side"
    )
    previous = {}
    octaves = 0
    for n, stop in sorted(accepted, key=lambda x: x[0].start):
        last = previous.get(n.pitch)
        if last and n.start - last.start < 0.08:
            continue
        if last:
            last.end = min(last.end, n.start - 0.005)
        # 同时存在低八度时，高音可能来自倍频。降低试听力度，不判定其乐器身份。
        high = has_onset(upper_octaves, n, 0.08)
        octaves += int(high)
        left = bisect_left(levels, (n.start - 1.5,))
        right = bisect_left(levels, (n.start + 1.5,))
        local = median(v for _, v in levels[left:right]) if right > left else 65
        velocity = round(local * (0.50 if high else 0.68))
        new = CanonicalNote(n.pitch, n.start, stop, max(1, min(80, velocity)))
        draft.notes.append(new)
        previous[n.pitch] = new
    if observations is not None:
        for note in draft.notes:
            observations.append(
                dict(
                    pitch=note.pitch,
                    start=round(note.start, 4),
                    end=round(note.end, 4),
                    velocity=note.velocity,
                    octave=has_onset(upper_octaves, note, 0.08),
                )
            )
    return draft, octaves
