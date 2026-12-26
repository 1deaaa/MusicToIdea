"""联合转谱中复核钢琴专轨里异常提前的松键。"""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from itertools import accumulate

import numpy as np

from .accompaniment import pair_onsets
from .postprocess import _extract_pedal_intervals
from .recovery import PitchTimeline


def _abrupt_releases(notes, mix, guide):
    raw = pair_onsets(notes, mix, .06)
    sketch = pair_onsets(notes, guide, .06)
    confirmed = sorted(raw.keys() & sketch.keys(), key=lambda i: notes[i].start)
    if len(confirmed) < 12:
        return
    # 混音和速写共享检测器。只拿它们定位候选，另用上下文和钢琴分轨判断断奏。
    times = [notes[i].start for i in confirmed]
    short = [notes[i].end - notes[i].start < .1 for i in confirmed]
    counts = list(accumulate(short, initial=0))
    rare = counts[-1] < .25 * len(times)
    consistent = len(times) > .7 * len(notes)
    if not rare and not consistent:
        return
    # 同段短音较多时，要求至少七成钢琴起音在混音和速写中都能配对。
    occupied = PitchTimeline(notes)
    for i, brief in zip(confirmed, short):
        if not brief:
            continue
        n = notes[i]
        end = sketch[i].end
        if min(end, raw[i].end) <= n.end + .065 or end - n.start >= .5:
            continue
        if occupied.overlaps(n.pitch, n.end, end + .01):
            continue
        lo, hi = bisect_left(times, n.start - 4), bisect_right(times, n.start + 4)
        fraction = (counts[hi] - counts[lo]) / (hi - lo)
        if (rare and fraction < .35) or (consistent and fraction < .75):
            yield i, end


def _resonates(wave, note, end):
    # 16 kHz 单声道。仅计算起音后及候选松键前的短窗，内存与全曲长度无关。
    start = round(note.start * 16000)
    stop = round(end * 16000)
    centers = np.r_[start + np.arange(13) * 160, stop + np.arange(-6, 0) * 160]
    if centers[0] < 640 or centers[-1] + 640 > len(wave):
        return False
    frames = wave[centers[:, None] + np.arange(-640, 640)]
    spectrum = abs(np.fft.rfft(frames * np.hanning(1280), n=2048))
    f0 = 440 * 2 ** ((note.pitch - 69) / 12)
    bins = np.rint(f0 * np.arange(1, 7) * 2048 / 16000).astype(int)
    bins = bins[bins < 1024]
    peaks = spectrum[:, bins[:, None] + np.arange(-1, 2)].max(axis=2)
    power = (peaks ** 2).sum(axis=1)
    attack = power[:7].max()
    # 80–120 毫秒内衰减不超过 4 dB，接近候选音尾时不超过 7 dB。
    return (attack > 1e-4 and np.median(power[8:13]) > attack * 10 ** (-4 / 10)
            and np.median(power[13:]) > attack * 10 ** (-7 / 10))


def repair_piano_releases(tracks, mix, sketch, palette, load_piano):
    """只延长有持续谐波的极短音，保持连击间隙、踏板和已有表情。"""
    if palette.mode != "auto" or not mix:
        return tracks
    sources = [t for t in tracks if not t.is_drum and t.role == "piano" and t.notes]
    if len(sources) != 1:
        return tracks
    source = sources[0]
    if (source.default_muted or source.pitch_bends or source.program != 0
            or any(c.number != 67 for c in source.control_changes)):
        return tracks
    guide = [n for t in sketch if not t.is_drum and not t.default_muted and 0 <= t.program < 8 for n in t.notes]
    if not guide:
        return tracks
    notes = source.notes
    pedals = _extract_pedal_intervals(source.control_changes, cc_number=67, threshold=1,
                                      fallback_end=max(n.end for n in notes) + .5)
    candidates = [(i, end) for i, end in _abrupt_releases(notes, mix, guide)
                  if not any(notes[i].start < b and end > a for a, b in pedals)]
    if not candidates:
        return tracks
    wave = load_piano()
    if wave is None:
        return tracks
    changed = {i: end for i, end in candidates if _resonates(wave, notes[i], end)}
    if not changed:
        return tracks
    revised = list(notes)
    for i, end in changed.items():
        revised[i] = replace(notes[i], end=end)
    return [replace(t, notes=revised) if t is source else t for t in tracks]
