"""按参考谱逐声部核对长音、漏音与短暂换轨。结论不参与转谱。"""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import groupby

from .reference import _metrics


def resolve_staves(tracks):
    """按参考谱同名谱表补全音色，返回副本及调整列表，保留原谱轨号。"""
    # 多谱表导出时附属谱表的音色可能为零。仅在同名轨唯一给出非零音色时沿用。
    aliases = defaultdict(set)
    for tr in tracks:
        if tr.name and not tr.is_drum and not tr.default_muted and tr.program:
            aliases[tr.name].add(tr.program)
    changes = []
    result = list(tracks)
    for i, tr in enumerate(tracks):
        if tr.is_drum or tr.default_muted or tr.program or len(aliases[tr.name]) != 1:
            continue
        gm = next(iter(aliases[tr.name]))
        changes.append({"part": i, "name": tr.name, "program": gm})
        result[i] = replace(tr, program=gm)
    return result, changes


def _index(tracks, warp, start, end):
    by_pitch = defaultdict(lambda: defaultdict(set))
    by_program = defaultdict(set)
    parts = []
    for i, tr in enumerate(tracks):
        if tr.default_muted or tr.is_drum:
            continue
        program = tr.program
        rows = []
        for n in tr.notes:
            a = round(20 * max(start, warp(n.start)))
            b = round(20 * min(end, warp(n.end)))
            if b <= a:
                continue
            rows.append((a, b, n.pitch))
            for tick in range(a, b):
                by_pitch[n.pitch][tick].add(program)
                by_program[program].add((n.pitch, tick))
        parts.append((i, tr.name, program, sorted(rows)))
    return by_pitch, by_program, parts


def _runs(start, end, condition):
    for active, ticks in groupby(range(start, end), key=condition):
        if active:
            first = next(ticks)
            yield first, first + 1 + sum(1 for _ in ticks)


def _details(track, name, gm, rows, ref, est):
    previous = None
    for i, (a, b, p) in enumerate(rows):

        def correct(t, pitch=p):
            return gm in est[pitch].get(t, ())

        if b - a >= 20:
            gaps = []
            for u, v in _runs(a, b, lambda t: not correct(t)):
                if v - u < 3:
                    continue
                other = sorted(
                    {
                        instrument
                        for t in range(u, v)
                        for instrument in est[p].get(t, ())
                    }
                )
                kind = (
                    "整音缺失"
                    if (u, v) == (a, b)
                    else "迟入"
                    if u == a
                    else "早断"
                    if v == b
                    else "内部断裂"
                )
                gaps.append(
                    {
                        "start": u / 20,
                        "end": v / 20,
                        "type": kind,
                        "other_programs": other,
                    }
                )
            yield {
                "part": track,
                "name": name,
                "program": gm,
                "pitch": p,
                "start": a / 20,
                "end": b / 20,
                "covered_frames": sum(map(correct, range(a, b))),
                "frames": b - a,
                "gaps": gaps,
            }
        # 单旋律短音前后同属原声部，中间同音高持续落在另一音色。排除总谱原有齐奏。
        if previous and i + 1 < len(rows) and 3 <= b - a <= 20:
            left, stop, lp = previous
            right, final, rp = rows[i + 1]
            if (
                (
                    0 <= a - stop <= 6
                    and 0 <= right - b <= 6
                    and not any(map(correct, range(a, b)))
                )
                and sum(gm in est[lp].get(t, ()) for t in range(left, stop))
                >= 0.6 * (stop - left)
                and sum(gm in est[rp].get(t, ()) for t in range(right, final))
                >= 0.6 * (final - right)
            ):
                counts = defaultdict(int)
                for t in range(a, b):
                    if ref[p].get(t) == {gm}:
                        for alt in est[p].get(t, ()):
                            counts[alt] += 1
                for alt, n in counts.items():
                    if n >= 0.7 * (b - a):
                        yield {
                            "part": track,
                            "name": name,
                            "program": gm,
                            "pitch": p,
                            "start": a / 20,
                            "end": b / 20,
                            "other_program": alt,
                        }
        previous = (a, b, p)


def compare_parts(
    reference, estimate, warp=float, *, start=0.0, end=None, program=None
):
    """对每个 GM 音色按 50 ms 帧折叠同度。另保留每个参考声部的长音及疑似跳轨。"""
    end = float("inf") if end is None else end
    ref, expected, parts = _index(reference, warp, start, end)
    est, actual, _ = _index(estimate, float, start, end)
    summary = []
    long_notes = []
    jumps = []
    for gm in sorted(expected.keys() | actual.keys()):
        if program is not None and gm != program:
            continue
        a, b = expected[gm], actual[gm]
        extra = b - a
        wrong = sum(bool(ref[p].get(t)) for p, t in extra)
        missing = a - b
        elsewhere = ambiguous = 0
        destinations = Counter()
        for pitch, tick in missing:
            observed = est[pitch].get(tick)
            if not observed:
                continue
            elsewhere += 1
            if observed & ref[pitch][tick]:
                # 原谱中该音同时还有别的乐器在奏，现有轨可能完全正确，只是没有保留加倍。
                ambiguous += 1
            else:
                destinations.update(observed)
        summary.append(
            dict(
                program=gm,
                **_metrics(len(a), len(b), len(a & b)),
                other_only=elsewhere,
                shared=ambiguous,
                other_programs=dict(destinations.most_common()),
                missing=len(missing) - elsewhere,
                extra_other=wrong,
                extra_absent=len(extra) - wrong,
            )
        )
    for i, name, gm, rows in parts:
        if program is not None and gm != program:
            continue
        for row in _details(i, name, gm, rows, ref, est):
            (long_notes if "gaps" in row else jumps).append(row)
    return {"summary": summary, "long_notes": long_notes, "possible_jumps": jumps}
