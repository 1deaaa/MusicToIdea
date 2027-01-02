"""以键盘事件描述奏法线索。保留可追溯的音符、时间和控制器，不给奏法定性。"""

from collections import Counter, defaultdict
from itertools import groupby, pairwise
from statistics import median

from .chord_layers import chord_groups
from .theory import bar_beat_to_time, pitch_to_name, time_to_bar_beat, time_to_beats


def _position(t, grid):
    bar, beat = time_to_bar_beat(t, grid)
    return [bar, round(beat, 4)]


def _curves(track, grid, start, stop):
    lanes = defaultdict(list)
    for c in track.control_changes:
        lanes[f"CC{c.number}"].append((c.time, c.value))
    lanes["bend"].extend(track.pitch_bends)
    summary = {}
    for name, points in lanes.items():
        prior = None
        inside = []
        for t, value in sorted(points, key=lambda p: p[0]):
            if t >= stop-1e-7:
                break
            if t < start-1e-7:
                prior = value
            else:
                inside.append((t, value))
        if not inside and prior is None:
            continue
        row = dict(incoming=prior, events=len(inside))
        if inside:
            values = [v for _, v in inside]
            row.update(first=values[0], last=values[-1], minimum=min(values), maximum=max(values),
                       at=_position(inside[0][0], grid), until=_position(inside[-1][0], grid))
        summary[name] = row
    return summary


def _attack_patterns(groups, grid, drum):
    for group in groups:
        first, last = group[0], group[-1]
        if len(group) < 3 or last.start-first.start < .008 or drum:
            continue
        keys = [n.pitch for n in group]
        if not all(a.start < b.start for a, b in pairwise(group)):
            continue
        if keys != sorted(keys) and keys != sorted(keys, reverse=True):
            continue
        yield dict(kind="spread", at=_position(first.start, grid), pitches=keys,
                   offsets_ms=[round((n.start-first.start)*1000, 1) for n in group])


def _repetitions(notes, grid, drum):
    # 鼓轨按鼓件分别查找。旋律轨不跨越穿插的其他音高推断连续同键。
    streams = defaultdict(list)
    for n in notes:
        streams[n.pitch if drum else None].append(n)
    for stream in streams.values():
        for pitch, group in groupby(stream, key=lambda n: n.pitch):
            run = []
            for n in group:
                if run and time_to_beats(n.start, grid)-time_to_beats(run[-1].start, grid) > 1.0001:
                    if len(run) >= 3:
                        yield _run(run, pitch, grid)
                    run = []
                run.append(n)
            if len(run) >= 3:
                yield _run(run, pitch, grid)


def _run(notes, pitch, grid):
    return dict(kind="repeated_key", at=_position(notes[0].start, grid), pitch=pitch,
                count=len(notes), intervals_ms=[round((b.start-a.start)*1000, 1)
                                                for a, b in list(pairwise(notes))[:8]],
                velocities=[n.velocity for n in notes[:9]])


def _gaps(notes, stop, grid):
    # 只计算相邻发声区之间的真实松键空档。一个长音下面的短音不能制造假空档。
    end = None
    for n in notes:
        if end is not None and n.start > end:
            quarters = time_to_beats(n.start, grid)-time_to_beats(end, grid)
            if quarters >= .25-1e-6:
                yield dict(kind="key_gap", at=_position(end, grid), until=_position(n.start, grid),
                           quarters=round(quarters, 4), seconds=round(n.start-end, 4))
        end = max(end or 0, n.end)
        if end >= stop:
            break


def performance(track, grid, first, last, chord_ms=80):
    """松键时值与踏板发声分开解释。短列表按类型限量，计数来自全部事件。"""
    left, right = (bar_beat_to_time(b, 1, grid) for b in (first, last+1))
    sounding = sorted((n for n in track.notes if n.end > left+1e-7 and n.start < right-1e-7),
                      key=lambda n: (n.start, n.pitch))
    notes = [n for n in sounding if n.start >= left-1e-7]
    groups = list(chord_groups(notes, chord_ms))
    counts = Counter()
    examples = defaultdict(list)
    for stream in (_attack_patterns(groups, grid, track.is_drum), _repetitions(notes, grid, track.is_drum),
                   _gaps(sounding, right, grid)):
        for item in stream:
            key = item["kind"]
            counts[key] += 1
            if len(examples[key]) < 6:
                examples[key].append(item)
    releases = []
    peak = 0
    for n in sounding:
        releases = [end for end in releases if end > n.start+1e-7]
        releases.append(n.end)
        peak = max(peak, len(releases))
    data = dict(program=track.program, drum=track.is_drum, attacks=len(notes), peak_keys=peak,
                counts=dict(counts), examples=dict(examples), curves=_curves(track, grid, left, right))
    if notes:
        velocities = [n.velocity for n in notes]
        data.update(velocity=[min(velocities), median(velocities), max(velocities)],
                    median_key_ms=round(1000*median(n.end-n.start for n in notes), 1))
    if track.is_drum:
        data["hits"] = dict(Counter(n.pitch for n in notes))
    elif notes:
        # 直接给出首次位置，避免从分段范围猜测整轨极值及其落点。
        for label, pick in (("lowest", min), ("highest", max)):
            note = pick(notes, key=lambda n: n.pitch)
            data[label] = dict(pitch=note.pitch, name=pitch_to_name(note.pitch), at=_position(note.start, grid))
        # 键长 / 相邻起音距离只在连续的单音起音组上有意义。
        gates = [(a[0].end-a[0].start)/(b[0].start-a[0].start) for a, b in pairwise(groups)
                 if len(a) == len(b) == 1 and b[0].start > a[0].start]
        if gates:
            data.update(median_gate=round(median(gates), 3), gate_pairs=len(gates))
    return data
