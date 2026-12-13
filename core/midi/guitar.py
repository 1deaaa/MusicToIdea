"""MuScriptor 吉他专轨的跨窗主音色跟踪。"""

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
        if previous is not None and current is not None and min(n.start for n in notes) - stop <= 1.4:
            distance = .5 * np.abs(previous - current).sum()
            penalty = 1.6 * float(np.clip((.22 - distance) / .14, 0, 1))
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
            cost, parent = min((v + penalty * (q != p), q) for q, v in costs.items())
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
    for (i, parts), (owner, target) in zip(windows, path):
        moved = {id(n) for n in parallel.get(i, ())}
        for p, notes in parts.items():
            output[target if p == owner else p].extend(n for n in notes if id(n) not in moved)

    for notes in output.values():
        notes.sort(key=lambda n: (n.start, n.pitch))
    result = [replace(t, notes=output[t.program]) for t in tracks if output[t.program]]
    if parallel:
        # 用同家族的钢弦拨弦承接不稳定的加倍声部，保留独立轨道与原始起音。
        layer = sorted((n for ns in parallel.values() for n in ns), key=lambda n: (n.start, n.pitch))
        result.append(replace(tracks[0], name="吉他副声部 · 钢弦", program=25, notes=layer))
    return result
