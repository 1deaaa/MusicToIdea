"""按物理时间做一对一最大匹配。保留同度齐奏的各个声部。"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pretty_midi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

root = Path("output/bench1215")


def notes(path, start=0, length=np.inf):
    score = pretty_midi.PrettyMIDI(str(path))
    return sorted(
        (
            n.start - start,
            min(n.end - start, length),
            int(n.pitch),
            -1 if i.is_drum else int(i.program) // 8,
            n.velocity,
        )
        for i in score.instruments
        for n in i.notes
        if start <= n.start < start + length
    )


def measure(ref, hyp, family=True, offset=False):
    by_key = defaultdict(list)

    def key(n):
        return (n[2], n[3] if family else 0)

    for j, n in enumerate(hyp):
        by_key[key(n)].append(j)
    edges = []
    for i, n in enumerate(ref):
        for j in by_key[key(n)]:
            m = hyp[j]
            if abs(n[0] - m[0]) <= 0.05 and (
                not offset or abs(n[1] - m[1]) <= max(0.05, 0.2 * (n[1] - n[0]))
            ):
                edges.append((i, j))
    if not edges:
        return 0, 0, None
    rows, cols = zip(*edges)
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ref), len(hyp)))
    matched = maximum_bipartite_matching(graph, perm_type="column")
    pairs = [(ref[i], hyp[j]) for i, j in enumerate(matched) if j >= 0]
    return (
        round(200 * len(pairs) / (len(ref) + len(hyp)), 2),
        len(pairs),
        round(np.mean([abs(a[4] - b[4]) for a, b in pairs]), 1),
    )


def report(song, mode, path):
    clip = song.startswith("clip")
    truth = notes(
        root / "test" / song.replace("clip", "Track") / "all_src.mid",
        45 if clip else 0,
        30 if clip else np.inf,
    )
    pred = notes(path)

    def only(f):
        return [[n for n in ns if f(n[3])] for ns in (truth, pred)]

    ref, hyp = only(lambda g: g >= 0)
    family, hits, vel = measure(ref, hyp)
    return [
        song,
        mode,
        len(ref),
        len(hyp),
        measure(ref, hyp, False)[0],
        family,
        measure(ref, hyp, True, True)[0],
        len(ref) - hits,
        len(hyp) - hits,
        vel,
        *(
            measure(*only(lambda g, groups=groups: g in groups))[0]
            for groups in ((0,), (3,), (4,), (5, 6), (7, 8, 9), (-1,))
        ),
    ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "曲目",
            "路线",
            "真值",
            "预测",
            "音高",
            "乐器族",
            "时值",
            "漏",
            "多",
            "力度误差",
            "钢琴",
            "吉他",
            "贝斯",
            "弦与合奏",
            "管",
            "鼓",
        ]
    )
    for mode in sorted(root.glob("*/*")):
        if not mode.parent.name.startswith(("Track", "clip")):
            continue
        if mode.name not in ("auto", "det", "mu", "eight", "fast"):
            continue
        for path in mode.rglob("*.mid"):
            if mode.name in ("auto", "eight") and "Full_Score" not in path.name:
                continue
            w.writerow(report(mode.parent.name, mode.name, path))
