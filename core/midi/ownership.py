"""管弦声部归属复核，仅用同一录音的分轨和可靠起音做局部判断。"""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace
from statistics import median

import numpy as np

from .ensemble import section
from .harmonics import partials
from .postprocess import in_instrument_range
from .recovery import PitchTimeline, index_onsets, has_onset

BRASS = frozenset((56, 57, 58, 60, 61))


def _features(wave, notes):
    """慢起音取两次分析中较强的一次。幅值按相同物理电平比较。"""
    onset = partials(wave, notes, 0.055)
    sustain = partials(wave, notes, 0.145)
    use = np.array([n.end - n.start > 0.15 for n in notes])
    z = np.where(
        (use & (sustain[:, :3].sum(axis=1) > onset[:, :3].sum(axis=1)))[:, None],
        sustain,
        onset,
    )
    energy = z[:, :3].sum(axis=1)
    return np.column_stack(
        [energy, energy / (z[:, 6] + 1e-6), energy / (z[:, 3:6].sum(axis=1) + 1e-6)]
    )


def _song_margin(w, s, w_hits, s_hits):
    """由两路互斥起音拟合带正则的线性判别器，正值偏弦。证据不足不作强归属。"""

    def db(v):
        return np.clip(20 * np.log10(v + 1e-6), -55, 30)

    x = np.clip((db(s) - db(w)) / 12, -3, 3)
    wind = x[w_hits & ~s_hits]
    strings = x[s_hits & ~w_hits]
    if min(len(wind), len(strings)) < 24:
        return np.zeros(len(x))
    a, b = wind.mean(axis=0), strings.mean(axis=0)
    if b[0] - a[0] < 0.5:
        return np.zeros(len(x))
    pooled = (np.cov(wind.T) + np.cov(strings.T)) * 0.5
    direction = np.linalg.solve(pooled + np.eye(3) * 0.4, b - a)
    return (x - (a + b) / 2) @ direction / ((b - a) @ direction)


def _neighbours(index, n, radius=0.90, steps=5):
    result = []
    for pitch in range(n.pitch - steps, n.pitch + steps + 1):
        rows = index.get(pitch, ())
        a = bisect_left(rows, (n.start - radius,))
        b = bisect_left(rows, (n.start + radius,))
        result.extend(row for row in rows[a:b] if abs(row[0] - n.start) > 0.08)
    return result


def _bridges(rows, t):
    return any(row[0] < t for row in rows) and any(row[0] > t for row in rows)


def _local_power(wave, notes):
    """以约 220 毫秒的局部响度比较乐句，不由全曲峰值支配弱起。"""
    power = np.r_[0.0, np.cumsum(wave * wave, dtype=np.float64)]
    start = np.array([round(n.start * 16000) for n in notes])
    left = np.clip(start - 480, 0, len(wave))
    right = np.clip(start + 3040, 0, len(wave))
    return (power[right] - power[left]) / np.maximum(right - left, 1)


def _upper_doubles(tracks, entries, wind):
    """寻找高音铜管与其他声部长段同度或八度重合、独立起音稀少的段落。"""
    others = PitchTimeline(
        n
        for tr in tracks
        if not tr.default_muted and not tr.is_drum and tr.program not in BRASS
        for n in tr.notes
    )
    groups = defaultdict(list)
    for j, (i, n) in enumerate(entries):
        # 只检查小号、圆号的高音区，独奏和孤立高音不受影响。
        if n.pitch >= {56: 75, 60: 71}.get(tracks[i].program, 128):
            groups[i].append(j)
    gains = {}
    for indices in groups.values():
        indices.sort(key=lambda j: entries[j][1].start)
        doubled = set()
        for j in indices:
            n = entries[j][1]
            pad = min(0.05, (n.end - n.start) * 0.25)
            if any(
                others.overlaps(p, n.start + pad, n.end - pad)
                for p in (n.pitch, n.pitch - 12)
            ):
                doubled.add(j)
        # 以整句决定是否退让，避免逐音越过阈值造成强弱抖动。
        for phrase in _phrases(indices, entries):
            ratio = sum(wind[k] for k in phrase) / len(phrase)
            if (
                len(phrase) < 4
                or ratio >= 0.5
                or len(doubled.intersection(phrase)) < 0.55 * len(phrase)
            ):
                continue
            for j in phrase:
                gains[j] = 0.46 + 0.17 * int(wind[j]) + 0.08 * int(j not in doubled)
    return gains


def _phrases(indices, entries):
    phrase = []
    end = 0.0
    for j in indices:
        note = entries[j][1]
        if phrase and note.start > end + 1.4:
            yield phrase
            phrase = []
        phrase.append(j)
        end = max(end, note.end)
    if phrase:
        yield phrase


def resolve_brass(
    tracks, wind_wave, strings_wave, stems, mix, *, baseline=None, observe_double=None
):
    """保留真实齐奏；只有弦乐句前后相接、同键无碰撞且分轨支持时才换轨。"""
    if not stems.get("wind") or not stems.get("strings"):
        return tracks, []
    # 弱谐波复核与声部复核使用同一初始力度，取更保守的目标值，避免连乘。
    initial = {
        (i, n.start, n.pitch): n.velocity
        for i, tr in enumerate(baseline or ())
        if section(tr) == "wind"
        for n in tr.notes
    }
    entries = [(i, n) for i, tr in enumerate(tracks) if section(tr) for n in tr.notes]
    if not entries:
        return tracks, []
    notes = [n for _, n in entries]
    w, s = (_features(wave, notes) for wave in (wind_wave, strings_wave))

    def support(events):
        ix = index_onsets((n.pitch, n.start) for n in events)
        return np.array([has_onset(ix, n, 0.085) for n in notes])

    wind, string = support(stems["wind"]), support(stems["strings"])
    heard = support(mix)
    margin = _song_margin(w, s, wind, string)
    local_db = 10 * np.log10(
        (_local_power(strings_wave, notes) + 1e-10)
        / (_local_power(wind_wave, notes) + 1e-10)
    )
    balances = 20 * np.log10((s[:, 0] + 1e-6) / (w[:, 0] + 1e-6))
    strings, brass = defaultdict(list), defaultdict(list)
    occupied = defaultdict(list)
    for j, (i, n) in enumerate(entries):
        tr = tracks[i]
        if section(tr) == "strings":
            occupied[n.pitch].append((n.start, n.end))
            if not tr.pitch_bends and not tr.control_changes:
                strings[n.pitch].append((n.start, i, n.velocity, n.pitch))
        elif tr.program in BRASS and (wind[j] or balances[j] < 3):
            brass[n.pitch].append((n.start, i, n.velocity, n.pitch))
    for rows in [*strings.values(), *brass.values()]:
        rows.sort()
    doubles = _upper_doubles(tracks, entries, wind)
    if observe_double is not None:
        for j in doubles:
            if not wind[j]:
                index, note = entries[j]
                observe_double(tracks[index], note)
    # 只退让三路都无起音且与稳定长音相差半音的弱证据铜管，保留可确认的倚音和离调音。
    stable = PitchTimeline(
        n for n in mix if getattr(n, "confidence", 0) >= 0.55 and n.end - n.start >= 0.9
    )
    for j, (i, n) in enumerate(entries):
        if (
            tracks[i].program not in BRASS
            or wind[j]
            or heard[j]
            or string[j]
            or n.end - n.start < 0.25
        ):
            continue
        if w[j, 1] > 0.28 or stable.overlaps(n.pitch, n.start + 0.10, n.end - 0.10):
            continue
        if any(
            stable.overlaps(p, n.start + 0.10, n.end - 0.10)
            for p in (n.pitch - 1, n.pitch + 1)
        ):
            doubles[j] = min(doubles.get(j, 1.0), 0.45)
    replacements = {}
    additions = defaultdict(list)
    changes = []
    for j, (i, n) in enumerate(entries):
        tr = tracks[i]
        if (
            section(tr) != "wind"
            or tr.program not in BRASS
            or tr.pitch_bends
            or tr.control_changes
        ):
            continue
        advantage = float(balances[j])
        neighbours = _neighbours(strings, n)
        if j not in doubles and not _bridges(neighbours, n.start):
            continue
        connects = _bridges(_neighbours(brass, n, 0.6, 4), n.start)
        # 同一录音校准失效时仍可检查异常响度，但不推断音符归属。
        suspect = not wind[j] and margin[j] >= 0.05 and advantage >= 6 and not connects
        level_gap = float(local_db[j])
        velocity = initial.get((i, n.start, n.pitch), n.velocity)
        spike = level_gap > 7 and advantage > 3 and velocity > 55 and not connects
        if j not in doubles and not suspect and not spike:
            continue
        collision = any(
            a < n.end + 0.01 and b > n.start - 0.01 for a, b in occupied[n.pitch]
        )
        eligible = defaultdict(list)
        for row in neighbours:
            if in_instrument_range(tracks[row[1]].program, n.pitch):
                eligible[row[1]].append(row)
        # 两侧均有同一弦乐声部的级进或同音连接。密集和弦中的远音不提供归属依据。
        dests = [
            k
            for k, rows in eligible.items()
            if _bridges([r for r in rows if abs(r[3] - n.pitch) <= 2], n.start)
        ]
        dest = None
        if (
            suspect
            and not collision
            and dests
            and string[j]
            and heard[j]
            and s[j, 1] > 0.12
            and s[j, 2] > 1.5
            and advantage >= 9
            and margin[j] > 0.4
        ):
            dest = max(
                dests,
                key=lambda k: sum(
                    1 / (1 + abs(row[3] - n.pitch)) for row in eligible[k]
                ),
            )
            level = median(row[2] for row in eligible[dest])
            new_velocity = min(n.velocity, round(level))
            additions[dest].append(replace(n, velocity=new_velocity))
            occupied[n.pitch].append((n.start, n.end))
            replacements[i, id(n)] = None
        elif j in doubles:
            new_velocity = max(1, round(velocity * doubles[j]))
            if new_velocity >= n.velocity:
                continue
            replacements[i, id(n)] = replace(n, velocity=new_velocity)
        else:
            # 两者可能齐奏。降低突出的假号声，保留所有起音与弱奏。
            if collision and heard[j] and string[j] and not spike:
                continue
            floor = min(46, round(median(row[2] for row in neighbours) * 0.65))
            if n.velocity <= floor:
                continue
            amount = (
                min(0.80, 0.35 + (advantage - 6) / 24)
                if suspect
                else min(0.65, (level_gap - 4) / 20)
            )
            new_velocity = round(velocity + (floor - velocity) * amount)
            if new_velocity >= n.velocity:
                continue
            replacements[i, id(n)] = replace(n, velocity=new_velocity)
        changes.append(
            dict(
                source=tr.name,
                target=tracks[dest].name if dest is not None else None,
                pitch=n.pitch,
                start=round(n.start, 4),
                end=round(n.end, 4),
                velocity=velocity,
                after=new_velocity,
                strings_db=round(advantage, 1),
                strings_onset=bool(string[j]),
                wind_onset=bool(wind[j]),
                mix_onset=bool(heard[j]),
                overlap=collision,
                level_db=round(level_gap, 1),
                margin=round(float(margin[j]), 2),
            )
        )
    result = []
    for i, tr in enumerate(tracks):
        rows = [replacements.get((i, id(n)), n) for n in tr.notes]
        revised = [n for n in rows if n is not None] + additions[i]
        if additions[i]:
            revised.sort(key=lambda n: (n.start, n.pitch))
        result.append(replace(tr, notes=revised))
    return result, changes
