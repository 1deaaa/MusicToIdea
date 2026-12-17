"""在相同参考谱表、相同音符对上比较音色跳变。运行 python -m scripts.palette_metrics。"""
import csv
from collections import Counter
from itertools import pairwise

import numpy as np

from core.m2i.parts import _index, compare_parts
from core.m2i.reference import align_reference, compare_scores
from scripts.palette_check import inputs, root, songs, read_midi_score


def aligned(song, audio, ref):
    path = root / (song + ".npy")
    if not path.exists():
        warp, _ = align_reference(ref, audio)
        np.save(path, [warp(t / 20) for t in range(6501)])
    times = np.load(path)
    ticks = np.arange(len(times))
    return lambda t: float(np.interp(t * 20, ticks, times))


def links(ref, warp, expanded=False):
    """仅取同一谱表的单音连接，排除同度加倍及近邻重叠。"""
    active, _, parts = _index(ref, warp, 0, float("inf"))
    count = Counter((p, t) for _, _, _, rows in parts for a, b, p in rows for t in range(a, b))
    pairs = []
    seen = set()
    for part, name, gm, rows in parts:
        valid = []
        for i, (a, b, p) in enumerate(rows):
            if expanded:
                # 宽口径允许同音色加倍及至多 50 毫秒连奏，按音色和音符区间去重。
                valid.append(b-a >= 3 and (not i or rows[i-1][1] <= a+1)
                             and (i+1 == len(rows) or rows[i+1][0] >= b-1)
                             and sum(active[p][t] == {gm} for t in range(a, b)) >= 0.8*(b-a))
                continue
            valid.append(b-a >= 3 and (not i or rows[i-1][1] <= a)
                         and (i+1 == len(rows) or rows[i+1][0] >= b)
                         and all(count[p, t] == 1 for t in range(a, b)))
        for i, (left, right) in enumerate(pairwise(rows)):
            if valid[i] and valid[i+1] and (-1 if expanded else 0) <= right[0]-left[1] <= 6:
                if (gm, left, right) in seen:
                    continue
                seen.add((gm, left, right))
                pairs.append((part, name, gm, left, right))
    return pairs


def labels(pairs, tracks, threshold=0.6):
    by_pitch = _index(tracks, float, 0, float("inf"))[0]

    def leader(note):
        a, b, p = note
        counts = Counter()
        for t in range(a, b):
            active = by_pitch[p].get(t, ())
            if len(active) == 1:
                counts.update(active)
        for gm, n in counts.most_common(1):
            if n >= (b-a)*threshold:
                return gm

    return {i: (x, y) for i, (*_, l, r) in enumerate(pairs)
            if (x := leader(l)) is not None and (y := leader(r)) is not None}


def measures(ref, warp, tracks):
    detail = compare_parts(ref, tracks, warp)
    scores = compare_scores(ref, tracks, warp)
    totals = Counter()
    for row in detail["summary"]:
        totals.update({k: row[k] for k in ("matched", "reference", "estimate")})
    pitch = scores["pitch_activity"]
    return dict(同音色帧F1=round(200*totals["matched"]/(totals["reference"]+totals["estimate"]), 2),
                音高帧F1=pitch["f1"], 音高召回=pitch["recall"],
                同音高起音F1=scores["pitched"]["100"]["f1"],
                长音内部断裂=sum(gap["type"] == "内部断裂" for n in detail["long_notes"] for gap in n["gaps"]),
                短音错轨候选=len(detail["possible_jumps"]))


def compare(pairs, first, second):
    common = first.keys() & second.keys()
    jumps = [{i for i in common if rows[i][0] != rows[i][1]} for rows in (first, second)]
    fixed = jumps[0] - jumps[1]
    new = jumps[1] - jumps[0]
    return dict(参考连接=len(pairs), 自动可判=len(first), 锁定可判=len(second), 共同可判=len(common),
                自动跳变=len(jumps[0]), 锁定跳变=len(jumps[1]), 消除=len(fixed),
                消除且正确=sum(second[i][0] == pairs[i][2] for i in fixed), 新增=len(new),
                自动双音正确=sum(first[i] == (pairs[i][2],)*2 for i in common),
                锁定双音正确=sum(second[i] == (pairs[i][2],)*2 for i in common),
                自动跳变变不可判=sum(x != y and i not in second for i, (x, y) in first.items()))


def held_changes(ref, warp, tracks):
    """参考谱持续音内部的直接交接。只统计两版均连续独奏同音高的区间。"""
    active, _, parts = _index(ref, warp, 0, float("inf"))
    views = [_index(ts, float, 0, float("inf"))[0] for ts in tracks]
    seen = set()
    counts = [0, 0]
    comparable = set()
    examples = []
    for _, name, gm, rows in parts:
        for a, b, p in rows:
            if b - a < 20:
                continue
            for mid in range(a+3, b-2):
                if (p, mid) in seen:
                    continue
                span = range(mid-3, mid+3)
                if any(active[p][t] != {gm} for t in span):
                    continue
                if not all(len(v[p].get(t, ())) == 1 for v in views for t in span):
                    continue
                seen.add((p, mid))
                comparable.add((a, b, p))
                for i, view in enumerate(views):
                    seq = [next(iter(view[p][t])) for t in span]
                    if len(set(seq[:3])) == len(set(seq[3:])) == 1 and seq[0] != seq[-1]:
                        counts[i] += 1
                        examples.append(dict(模式=("自动", "锁定")[i], 乐器=name, 参考GM=gm,
                                             音高=p, 时刻=mid/20, 前GM=seq[0], 后GM=seq[-1]))
    return dict(可判长音=len(comparable), 共有窗口=len(seen), 自动内部跳变=counts[0], 锁定内部跳变=counts[1]), examples


def save(name, rows):
    if rows:
        with (root / (name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run():
    summary, evidence, quality = [], [], []
    sustained, events = [], []
    for song in songs:
        audio, ref = inputs(song)
        warp = aligned(song, audio, ref)
        strict = links(ref, warp)
        relaxed = links(ref, warp, True)
        for route in ("速写", "分轨"):
            dirs = [root / route / song / m for m in ("自动", "锁定")]
            if not all((d / "完成.txt").exists() for d in dirs):
                continue
            tracks = [read_midi_score(d / (d / "完成.txt").read_text(encoding="utf8"))[0] for d in dirs]
            counts, examples = held_changes(ref, warp, tracks)
            sustained.append(dict(曲目=song, 路线=route, **counts))
            events.extend(dict(曲目=song, 路线=route, **e) for e in examples)
            for d, ts in zip(dirs, tracks):
                row = dict(曲目=song, 路线=route, 模式=d.name, **measures(ref, warp, ts))
                quality.append(row)
                print(row)
            for pairs, threshold in ((strict, 0.6), (strict, 0.7), (strict, 0.8), (relaxed, 0.6)):
                a, b = [labels(pairs, ts, threshold) for ts in tracks]
                row = dict(曲目=song, 路线=route, 口径="严格" if pairs is strict else "宽", 门槛=threshold, **compare(pairs, a, b))
                summary.append(row)
                if threshold != 0.6 or pairs is relaxed:
                    continue
                print(row)
                for i, (part, name, gm, left, right) in enumerate(pairs):
                    old, new = a.get(i, (None,None)), b.get(i, (None,None))
                    evidence.append(dict(曲目=song, 路线=route, 谱表=part, 乐器=name, 参考GM=gm,
                                         起点=left[0]/20, 连接=right[0]/20, 结束=right[1]/20,
                                         前音=left[2], 后音=right[2], 自动前=old[0], 自动后=old[1],
                                         锁定前=new[0], 锁定后=new[1]))
    save("跳变对照", summary)
    save("逐音证据", evidence)
    save("音符质量", quality)
    save("长音跳变", sustained)
    save("长音案例", events)


if __name__ == "__main__":
    run()
