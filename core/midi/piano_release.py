"""联合转谱中复核钢琴专轨的提前松键与短奏拖尾。"""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from itertools import accumulate

import numpy as np

from .accompaniment import pair_onsets
from .postprocess import _extract_pedal_intervals
from .recovery import PitchTimeline
from .review import PianoSustains


def _abrupt_releases(notes, raw, sketch, confirmed, occupied):
    # 混音和速写共享检测器。只拿它们定位候选，另用上下文和钢琴分轨判断断奏。
    times = [notes[i].start for i in confirmed]
    short = [notes[i].end - notes[i].start < .1 for i in confirmed]
    counts = list(accumulate(short, initial=0))
    rare = counts[-1] < .25 * len(times)
    consistent = len(times) > .7 * len(notes)
    if not rare and not consistent:
        return
    # 同段短音较多时，要求至少七成钢琴起音在混音和速写中都能配对。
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
            yield i


def _release_candidates(notes, mix, guide):
    raw = pair_onsets(notes, mix, .06)
    sketch = pair_onsets(notes, guide, .06)
    confirmed = sorted(raw.keys() & sketch.keys(), key=lambda i: notes[i].start)
    if len(confirmed) < 12:
        return
    occupied = PitchTimeline(notes)
    abrupt = set(_abrupt_releases(notes, raw, sketch, confirmed, occupied))
    # 全曲以断奏为主时，邻近和弦的共鸣不能证明琴键仍按着。
    detached = sum(notes[i].end - notes[i].start < .1 for i in confirmed) >= .75 * len(confirmed)
    for i in confirmed:
        n = notes[i]
        end = sketch[i].end
        if i in abrupt:
            yield i, end, False
        if (not detached and .045 <= n.end - n.start < .25 and end - n.start <= .8
                and min(end, raw[i].end) >= n.end + .08 and abs(raw[i].end - end) <= .14
                and not occupied.overlaps(n.pitch, n.end, end + .01)):
            yield i, end, True
        # 长和弦的自然衰减也能很大，只复核两路都指向短奏的中短音。
        if (.075 <= end - n.start < .35 and n.end - n.start < .8
                and n.end - end >= .10 and abs(raw[i].end - end) < .08):
            yield i, end, False


def _partial_peaks(wave, pitch, centers):
    """在 16 kHz 钢琴分轨上只取候选区间的短窗。"""
    if centers.min() < 640 or centers.max() + 640 > len(wave):
        return None
    frames = wave[centers[:, None] + np.arange(-640, 640)]
    spectrum = abs(np.fft.rfft(frames * np.hanning(1280), 2048))
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    bins = np.rint(f0 * np.arange(1, 7) * 2048 / 16000).astype(int)
    bins = bins[bins < 1024]
    return spectrum[:, bins[:, None] + np.arange(-1, 2)].max(axis=2)


def _sustained_partials(wave, note, end):
    """跨过原松键点后，至少两条起音时突出的分音仍持续发声。"""
    times = note.start + .045 + np.arange(16) * .05
    held = times[(times >= note.end + .035) & (times <= end + .01)]
    if not len(held):
        return False
    after = end + .025 * np.arange(1, 7)
    centers = np.rint(np.r_[times[:2], held, after] * 16000).astype(int)
    peaks = _partial_peaks(wave, note.pitch, centers)
    if peaks is None:
        return False
    power = (peaks ** 2).sum(axis=1)
    attack = power[:2].max()
    body = np.median(power[2:-len(after)])
    # 预计松键后反而增强 3 dB 以上时，先前窗口可能已经混入下一击。
    if attack <= 1e-4 or body < attack * 10 ** (-8 / 10) or np.median(power[-len(after):]) > 2 * body:
        return False
    initial = peaks[:2].max(axis=0)
    strong = initial > initial.max() * 10 ** (-18 / 20)
    stable = np.median(peaks[2:-len(after)], axis=0) > initial * 10 ** (-9 / 20)
    return np.count_nonzero(strong & stable) >= 2


def supported_release(wave, note, end, *, staccato=False):
    # 16 kHz 单声道。只取起音与音尾的短窗，内存与全曲长度无关。
    shorten = end < note.end
    if shorten:
        attack_times = np.linspace(note.start + .03, min(end, note.start + .2), 6)
        tail_times = np.linspace(end + .04, note.end - .035, 8)
        centers = np.rint(np.r_[attack_times, tail_times] * 16000).astype(int)
    else:
        start = round(note.start * 16000)
        stop = round(end * 16000)
        centers = np.r_[start + np.arange(13) * 160, stop + np.arange(-6, 0) * 160]
    peaks = _partial_peaks(wave, note.pitch, centers)
    if peaks is None:
        return False
    power = (peaks ** 2).sum(axis=1)
    if shorten:
        attack = power[:6].max()
        # 密集短奏的邻音会抬高谐波底噪。两次检查都要衰减，普通松键仍要求 12 dB。
        quiet = attack * 10 ** ((-8 if staccato else -12) / 10)
        return attack > 1e-4 and np.median(power[7:10]) < quiet and power[-3:].max() < quiet
    attack = power[:7].max()
    # 80–120 毫秒内衰减不超过 4 dB，接近候选音尾时不超过 7 dB。
    return (attack > 1e-4 and np.median(power[8:13]) > attack * 10 ** (-4 / 10)
            and np.median(power[13:]) > attack * 10 ** (-7 / 10))


def reviewable_piano(tracks):
    """只复核唯一的普通钢琴专轨，返回轨号和需要避开的弱音踏板区间。"""
    sources = [i for i, t in enumerate(tracks) if not t.is_drum and t.role == "piano" and t.notes]
    if len(sources) != 1:
        return None
    index = sources[0]
    source = tracks[index]
    if (source.default_muted or source.pitch_bends or source.program != 0
            or any(c.number != 67 for c in source.control_changes)):
        return None
    pedals = _extract_pedal_intervals(source.control_changes, cc_number=67, threshold=1,
                                      fallback_end=max(n.end for n in source.notes) + .5)
    return index, pedals


def _identity(note):
    # 声部模型按分窗的相对秒数重建音符，避开浮点往返误差。
    return note.pitch, round(note.start, 6), round(note.end, 6)


def apply_sustains(tracks, sustains: PianoSustains | None):
    """只延长复核后仍在原轨且起止未变的音，保护后来补进的同键重击。"""
    if not sustains:
        return tracks
    sources = [t for t in tracks if t.role == "piano" and t.name == sustains.track_name]
    if len(sources) != 1:
        return tracks
    source = sources[0]
    # 终混可能在零秒写入静态声像。只在复核时略过它，输出保留原控制器。
    controls = [c for c in source.control_changes if not (c.number == 10 and c.time == 0)]
    piano = reviewable_piano([replace(source, control_changes=controls)])
    if piano is None:
        return tracks
    _, pedals = piano
    occupied = PitchTimeline(n for t in tracks if t.role == "piano" and not t.default_muted for n in t.notes)
    notes = []
    for n in source.notes:
        end = sustains.ends.get(_identity(n))
        if (end is not None and not occupied.overlaps(n.pitch, n.end, end + .01)
                and not any(n.start < b and end > a for a, b in pedals)):
            n = replace(n, end=end)
        notes.append(n)
    return [replace(t, notes=notes) if t is source else t for t in tracks]


def prepare_piano_releases(tracks, mix, sketch, palette, load_piano):
    """先校正断奏。持续共鸣留到终混后写入，避免改变补音判断和其他音符的力度。"""
    if palette.mode != "auto" or not mix:
        return tracks, None
    piano = reviewable_piano(tracks)
    if piano is None:
        return tracks, None
    index, pedals = piano
    source = tracks[index]
    guide = [n for t in sketch if not t.is_drum and not t.default_muted and 0 <= t.program < 8 for n in t.notes]
    if not guide:
        return tracks, None
    notes = source.notes
    candidates = [(i, end, partials) for i, end, partials in _release_candidates(notes, mix, guide)
                  if not any(notes[i].start < b and max(end, notes[i].end) > a for a, b in pedals)]
    if not candidates:
        return tracks, None
    wave = load_piano()
    if wave is None:
        return tracks, None
    # 只在收短候选以断奏为主时放宽短音的衰减要求。孤立短音常是长和弦里的一键。
    short = [end - notes[i].start for i, end, _ in candidates if end < notes[i].end]
    brief = .15
    staccato = len(short) >= 3 and np.median(short) < brief
    changed = {}
    sustains = {}
    for i, end, partials in candidates:
        if i in changed:
            continue
        note = notes[i]
        if partials:
            if _sustained_partials(wave, note, end):
                sustains[_identity(note)] = end
        elif supported_release(wave, note, end, staccato=staccato and end - note.start < brief):
            changed[i] = end
    # 单次渐弱也会满足衰减条件。收短前确认本轨至少三次出现同类短奏，和弦只算一次。
    attacks = sorted(notes[i].start for i, end in changed.items() if end < notes[i].end)
    if sum(t - s > .06 for s, t in zip(attacks, attacks[1:])) < 2:
        changed = {i: end for i, end in changed.items() if end > notes[i].end}
    pending = PianoSustains(source.name, sustains) if sustains else None
    if not changed:
        return tracks, pending
    revised = list(notes)
    for i, end in changed.items():
        revised[i] = replace(notes[i], end=end)
    return [replace(t, notes=revised) if t is source else t for t in tracks], pending


def repair_piano_releases(tracks, mix, sketch, palette, load_piano):
    """单独复核时没有后续的整曲均衡，可以立即写入持续音。"""
    return apply_sustains(*prepare_piano_releases(tracks, mix, sketch, palette, load_piano))
