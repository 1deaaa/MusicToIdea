"""MuScriptor 吉他专轨的音色跟踪与收弦判断。"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from statistics import median

import numpy as np

from .schema import CanonicalNote, CanonicalTrack

_RATE = 16000
_WINDOW_SECONDS = 5
_WINDOW_SAMPLES = _RATE * _WINDOW_SECONDS
_Parts = dict[int, list[CanonicalNote]]


def limit_chord_extension(wave: np.ndarray, sr: int, note: CanonicalNote, proposed: float) -> float:
    """几根弦同时收住时，用短窗区分制音和下一和弦留下的共振。"""
    if proposed - note.end < .05 or note.end - note.start < .08:
        return proposed

    # 通用延音跟踪的长窗会跨过换和弦的位置。这里分别测收弦前和拟延长区间。
    half = round(.030 * sr)
    before = np.linspace(max(note.start + .02, note.end - .10), note.end - .02, 4)
    after = np.linspace(note.end + .025, min(note.end + .20, proposed - .02), 6)
    centers = np.rint(np.concatenate((before, after)) * sr).astype(int)
    if half < 1 or centers[0] < half or centers[-1] + half > len(wave):
        return proposed
    frames = wave[centers[:, None] + np.arange(-half, half)]
    size = 1 << (2 * half - 1).bit_length()
    spectrum = np.fft.rfft(frames * np.hanning(2 * half), n=size, axis=1)
    harmonics = 440 * 2 ** ((note.pitch - 69) / 12) * np.arange(1, 7)
    bins = np.rint(harmonics * size / sr).astype(int)
    bands = bins[(bins > 0) & (bins < size // 2), None] + np.arange(-1, 2)
    power = np.square(np.abs(spectrum[:, bands])).sum(axis=(1, 2))
    # 谐波已衰减至少 4 dB，只留很短的余音。后面的独立音尾检测仍可校正。
    if power[:len(before)].mean() > 10 ** .4 * (power[len(before):].mean() + 1e-10):
        return note.end + .025
    return proposed


def boundary_attacks(wave_16k: np.ndarray) -> set[int]:
    """只在窗缝处检测突出的重拨。返回应保留起音的窗口编号。"""
    attacks = set()
    for i in range(1, len(wave_16k) // _WINDOW_SAMPLES + 1):
        center = i * _WINDOW_SAMPLES
        before = wave_16k[center - 800:center]
        after = wave_16k[center:center + 800]
        if after.size and np.mean(after ** 2) > 4 * max(1e-9, np.mean(before ** 2)):
            attacks.add(i)
    return attacks


def _audible_notes(notes: list[CanonicalNote], wave: np.ndarray) -> Iterator[CanonicalNote]:
    """排除整音处于数字静音内的预测，收短衰减后伸入长静音的尾音。"""
    for note in notes:
        start = int(note.start * _RATE)
        end = int(note.end * _RATE)
        audio = wave[start:end]
        if not audio.size or np.max(np.abs(audio)) < 1e-5:
            continue
        if audio.size >= _RATE:
            active = np.flatnonzero(np.abs(audio) > 0.001)
            if active.size and active[-1] < audio.size - _RATE // 2:
                note = replace(note, end=note.start + (int(active[-1]) + 800) / _RATE)
        yield note


def _spectrum(block: np.ndarray) -> np.ndarray | None:
    """用宽频带振幅分布比较相邻窗口，降低增益和单个和弦的影响。"""
    frames = block[:block.size // 1024 * 1024].reshape(-1, 1024)
    if not len(frames):
        return None
    mag = np.abs(np.fft.rfft(frames * np.hanning(1024))).mean(axis=0)
    bands = np.add.reduceat(mag, [0, 10, 20, 40, 80, 160, 240, 360])
    total = bands.sum()
    return bands / total if total > 1e-6 else None


def _path(windows: list[tuple[int, _Parts]], wave: np.ndarray) -> Iterator[tuple[int, int]]:
    """每窗最多投一票。换色代价随频谱距离降低，休止处允许自由换奏。"""
    owners = [max(parts, key=lambda p: len(parts[p])) for _, parts in windows]
    costs = {p: 0.0 for p in owners}
    history = []
    previous = None
    stop = 0.0
    for pos, (index, parts) in enumerate(windows):
        notes = [n for group in parts.values() for n in group]
        current = _spectrum(wave[index * _WINDOW_SAMPLES:(index + 1) * _WINDOW_SAMPLES])
        penalty = 0.0
        electric = 0.0
        if previous is not None and current is not None and min(n.start for n in notes) - stop <= 1.4:
            distance = .5 * np.abs(previous - current).sum()
            penalty = 1.6 * float(np.clip((.22 - distance) / .14, 0, 1))
            # 两侧都保留明显的高次泛音且频谱近似时，避免净音和过载来回切换。
            if (index == windows[pos - 1][0] + 1 and len(parts) == len(windows[pos - 1][1]) == 1
                    and distance < .1 and min(previous[5:].sum(), current[5:].sum()) > .16):
                electric = .5 * penalty
        stop = max(stop, max(n.end for n in notes))
        previous = current

        owner = owners[pos]
        # 多声部窗口中，禁止把主奏并入正在演奏的副轨，势均力敌时保持原配器。
        choices = [owner]
        if len(parts[owner]) >= .75 * len(notes):
            # 只允许相邻两窗内确实担任过主奏的音色，避免选中远处的另一把吉他。
            nearby = owners[max(0, pos - 2):pos + 3]
            choices.extend(p for p in dict.fromkeys(nearby) if p not in parts)
        parents = {}
        updated = {}
        confidence = min(1.0, len({round(n.start, 1) for n in parts[owner]}) / 6)
        for p in choices:
            cost, parent = min(
                (v + penalty * (q != p) + electric * ({p, q} == {26, 29}), q)
                for q, v in costs.items()
            )
            # 同时扫响六根弦仍是一次起音，不能给孤立和弦六倍票数。
            updated[p] = cost + (p != owner) * confidence
            parents[p] = parent
        history.append((owner, parents))
        costs = updated
    state = min(costs, key=costs.get)
    path = []
    for owner, parents in reversed(history):
        path.append((owner, state))
        state = parents[state]
    return reversed(path)


def _electric_changes(windows, path, wave):
    """在相邻的单音色窗口中定位净音与过载的实际交接点。"""
    changes = {}
    for j in range(1, len(windows)):
        left, a = windows[j - 1]
        right, b = windows[j]
        before, after = path[j - 1][1], path[j][1]
        if right != left + 1 or len(a) != 1 or len(b) != 1 or {before, after} != {26, 29}:
            continue
        section = wave[left * _WINDOW_SAMPLES:(right + 1) * _WINDOW_SAMPLES]
        if len(section) != 2 * _WINDOW_SAMPLES:
            continue
        # 每帧 50 毫秒，忽略比强奏低 18 dB 以上的停顿。
        frames = section.reshape(-1, _RATE // 20)
        center = len(frames) // 2
        flank = center // 2
        level = frames.std(axis=1)
        active = level > max(1e-5, np.quantile(level, .9) * .126)
        if active[:flank].sum() < 16 or active[-flank:].sum() < 16:
            continue
        # 比较 2.5–7 kHz 和 0.1–2.5 kHz 两个频带。过载通常有更强的高次泛音。
        spectrum = np.abs(np.fft.rfft(frames * np.hanning(frames.shape[1])))
        tone = np.log((spectrum[:, 125:350].sum(1) + 1e-6) / (spectrum[:, 5:125].sum(1) + 1e-6))
        if before == 29:
            tone = -tone
        low = np.median(tone[:flank][active[:flank]])
        high = np.median(tone[-flank:][active[-flank:]])
        if high - low < .8:
            continue
        # 比较各分割点两侧的累计偏差，限制在原边界前后半窗，避免单次强拨左右归属。
        vote = np.clip((tone - low) / (high - low), 0., 1.) - .5
        cost = np.cumsum(np.r_[0., vote * active])
        split = int(np.argmin(cost))
        if abs(split - center) > flank or cost[center] - cost[split] < 1.5:
            continue
        cut = left * _WINDOW_SECONDS + split * .05
        # 留一帧起音误差，和弦的首音随其余声部一起换色。
        if split < center:
            changes.update((id(n), after) for n in a[path[j - 1][0]] if n.start >= cut - .05)
        else:
            changes.update((id(n), before) for n in b[path[j][0]] if n.start < cut - .05)
    return changes


def _doubled_line(chords: list[CanonicalNote], line: list[CanonicalNote]) -> bool:
    """稠密扫弦上方的稀疏副声部，有多次同音同起的加倍证据。"""
    if len(line) < 5 or len(chords) < 3 * len(line):
        return False
    if median(n.pitch for n in line) < median(n.pitch for n in chords) + 4:
        return False
    attacks = defaultdict(list)
    for n in chords:
        attacks[n.pitch].append(n.start)
    doubled = sum(any(abs(t - n.start) < .05 for t in attacks[n.pitch]) for n in line)
    return doubled >= max(3, len(line) * .25)


def _upper_line(notes: list[CanonicalNote], register: float) -> list[CanonicalNote]:
    """从折回扫弦的窗口中找出活动上声部，同一和弦只取一个音。"""
    floor = max(register - 3, median(n.pitch for n in notes) + 6)
    groups = []
    for n in sorted(notes, key=lambda n: n.start):
        if not groups or n.start - groups[-1][0].start > .04:
            groups.append([])
        groups[-1].append(n)
    line = []
    for group in groups:
        top = max(group, key=lambda n: n.pitch)
        if top.pitch < floor or (line and top.start < line[-1].end - .04):
            continue
        if len(group) == 1 and top.pitch < register:
            continue
        line.append(top)
    # 排除普通的固定把位和弦与孤立高音。
    if len({n.pitch for n in line}) < 4 or len(line) < 5:
        return []
    return line


def _parallel_line(
    windows: list[tuple[int, _Parts]], path: list[tuple[int, int]]
) -> dict[int, list[CanonicalNote]]:
    """识别反复切出又折回原声扫弦的副线，连续的过载独奏保持原配器。"""
    layers = {}
    rhythm = set()
    driven = set()
    for (index, parts), (owner, target) in zip(windows, path):
        if target != 24:
            continue
        if 29 not in parts or owner == 29:
            rhythm.add(index)
        if len(parts) != 2 or owner != 24:
            continue
        other = next(p for p in parts if p != owner)
        if _doubled_line(parts[owner], parts[other]):
            layers[index] = parts[other]
            if other == 29:
                driven.add(index)

    # 同一伴奏内紧接另一种音色，或相隔一窗后重现。避免远处的独奏影响当前归属。
    isolated = {i for i in driven if {i - 1, i + 1} <= rhythm}
    clean = layers.keys() - driven
    islands = {i for i in isolated if {i - 1, i + 1} & clean or {i - 2, i + 2} & isolated}
    result = {
        i: line for i, line in layers.items()
        if i in islands or (i in clean and {i - 1, i + 1} & islands)
    }
    for (i, parts), (owner, target) in zip(windows, path):
        if len(parts) != 1 or owner != 29 or target != 24 or i - 1 not in islands:
            continue
        previous = result[i - 1]
        line = _upper_line(parts[owner], median(n.pitch for n in previous))
        if line and -.04 <= line[0].start - max(n.end for n in previous) <= 1.4:
            result[i] = line
    return result


def stabilize_guitar_tracks(tracks: list[CanonicalTrack], wave_16k: np.ndarray) -> list[CanonicalTrack]:
    """按五秒解码窗平滑主音色，保留原音符、力度及独立伴奏。仅接收专轨。"""
    if not tracks or not wave_16k.size or any(
        t.program not in (24, 26, 29) or t.is_drum or t.default_muted or t.pitch_bends or t.control_changes
        for t in tracks
    ):
        return tracks
    if len({t.program for t in tracks}) != len(tracks):
        return tracks
    tracks = [replace(t, notes=list(_audible_notes(t.notes, wave_16k))) for t in tracks]
    tracks = [t for t in tracks if t.notes]
    if len(tracks) < 2:
        return tracks
    groups: dict[int, _Parts] = defaultdict(lambda: defaultdict(list))
    for track in tracks:
        for note in track.notes:
            groups[int(note.start // _WINDOW_SECONDS)][track.program].append(note)
    windows = sorted(groups.items())
    if len(windows) < 3:
        return tracks
    output: _Parts = {t.program: [] for t in tracks}
    path = list(_path(windows, wave_16k))
    parallel = _parallel_line(windows, path)
    changes = _electric_changes(windows, path, wave_16k)
    for (i, parts), (owner, target) in zip(windows, path):
        moved = {id(n) for n in parallel.get(i, ())}
        for p, notes in parts.items():
            program = target if p == owner else p
            for n in notes:
                if id(n) not in moved:
                    output[changes.get(id(n), program)].append(n)

    for notes in output.values():
        notes.sort(key=lambda n: (n.start, n.pitch))
    result = [replace(t, notes=output[t.program]) for t in tracks if output[t.program]]
    if parallel:
        # 用同家族的钢弦拨弦承接不稳定的加倍声部，保留独立轨道与原始起音。
        layer = sorted((n for ns in parallel.values() for n in ns), key=lambda n: (n.start, n.pitch))
        result.append(replace(tracks[0], name="吉他副声部 · 钢弦", program=25, notes=layer))
    return result
