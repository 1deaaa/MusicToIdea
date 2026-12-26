"""为分轨与速写有分歧的音提取音符上下文、分轨谐波与监督标签。"""

import math
from collections import defaultdict

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

# proposals 的元数据列，供候选筛选复用。
HAS_MIX, OVERLAP, HAS_BASE = 3, 5, 11


def align(left, right, tol=0.05):
    """按音高及时间一对一配对，先最大化对数再最小化时差。"""

    def group(seq):
        d = defaultdict(list)
        for j, n in enumerate(seq):
            d[n[1]].append(j)
        return d

    pool = group(right)
    out = {}
    for key, a in group(left).items():
        b = pool[key]
        if not b:
            continue
        cost = np.abs(
            np.subtract.outer([left[i][0] for i in a], [right[i][0] for i in b])
        )
        cost[cost > tol + 1e-10] = len(a) + len(b) + 1
        ii, jj = linear_sum_assignment(cost)
        out.update((a[i], b[j]) for i, j in zip(ii, jj) if cost[i, j] <= tol + 1e-10)
    return out


def family(n):
    return int(n[3]) // 8


def proposals(base, guide, mix):
    """只由模型输出取候选。保留跨族同音，排除已有的同族起音。"""
    selected, meta = [], []
    for f in sorted({family(n) for n in guide}):
        idx = [i for i, n in enumerate(guide) if family(n) == f]
        a = [guide[i] for i in idx]
        b = [n for n in base if family(n) == f]
        other = [n for n in base if family(n) != f]
        raw = align(a, mix, 0.07)
        linked = align(a, b, 0.07)
        same = np.array([n[0] for i, n in enumerate(a) if i in linked])
        times = np.array([n[0] for n in a])
        for i, n in enumerate(a):
            start, pitch, end, _, _ = n
            near = [v for v in b if v[1] == pitch]
            if any(abs(v[0] - start) <= 0.07 for v in near):
                continue
            overlap = any(v[0] < end and v[2] > start for v in near)
            alt = [v for v in other if v[1] == pitch and abs(v[0] - start) <= 0.06]
            cross = [v for v in b if abs(v[0] - start) <= 0.055]
            local = np.sum(abs(times - start) <= 2.0)
            context = np.sum(abs(same - start) <= 2.0)
            dt = min([abs(v[0] - start) for v in near] + [6.0])
            conf = mix[raw[i]][3] if i in raw else 0.0
            vec = [
                pitch / 127,
                np.log1p(end - start),
                conf,
                int(i in raw),
                abs(mix[raw[i]][0] - start) if i in raw else 0.1,
                int(overlap),
                len(alt),
                len(cross),
                np.sum(abs(times - start) < 0.055),
                dt,
                np.log1p(len(a)),
                np.log1p(len(b)),
                np.log1p(len(near)),
                np.log1p(local),
                context / local,
                len(linked) / len(a),
                len(linked) / max(1, len(b)),
                min([abs(v[0] - start) for v in b] + [4.0]),
                *(int(f == g) for g in range(16)),
                *(int(any(family(v) == g for v in alt)) for g in range(16)),
            ]
            selected.append(idx[i])
            meta.append(vec)
    return np.asarray(selected, dtype=int), np.asarray(meta, dtype=np.float32).reshape(
        -1, 50
    )


def targets(base, candidate, ref):
    """先分配已发声的同族音，候选只能匹配剩余的参考音。"""
    labels = np.zeros(len(candidate), np.float32)
    for f in sorted(set(map(family, candidate))):
        a = [n for n in ref if family(n) == f]
        used = align(a, [n for n in base if family(n) == f])
        rest = [n for i, n in enumerate(a) if i not in used]
        ids = [i for i, n in enumerate(candidate) if family(n) == f]
        for j in align(rest, [candidate[i] for i in ids]).values():
            labels[ids[j]] = 1
    return labels


def acoustics(path, notes):
    """同一音高的基频、泛音、两侧邻频和宽频，在起音前后各取短窗。"""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g)
    scale = max(1.0e-5, float(np.sqrt(np.mean(x * x))))
    x = np.pad(x, (4000, 8000))
    win = np.hanning(1280).astype(np.float32)
    rows = []
    for i in range(0, len(notes), 64):
        sel = notes[i : i + 64]
        centers = (
            np.rint(np.array([n[0] for n in sel])[:, None] * 16000).astype(int) + 4000
        )
        centers = centers + np.array([-1120, -320, 320, 960, 1920, 3520])
        frames = x[(centers[:, :, None] + np.arange(-640, 640)).clip(0, len(x) - 1)]
        fft = abs(np.fft.rfft(frames * win, n=2048))
        hz = 440 * 2 ** ((np.array([n[1] for n in sel]) - 69) / 12)
        peaks = hz[:, None] * np.arange(1, 7) * 2048 / 16000
        bins = (np.rint(peaks).astype(int)[:, :, None] + np.arange(-1, 2)).clip(0, 1024)
        spec = fft[
            np.arange(len(sel))[:, None, None, None],
            np.arange(6)[None, :, None, None],
            bins[:, None],
        ].max(-1)
        adj = (bins[:, :, [1]] + np.array([-6, -5, 5, 6])).clip(0, 1024)
        side = fft[
            np.arange(len(sel))[:, None, None, None],
            np.arange(6)[None, :, None, None],
            adj[:, None],
        ].mean(-1)
        spec *= peaks[:, None] < 1024
        side *= peaks[:, None] < 1024
        power = np.sqrt(np.mean(frames**2, axis=-1, keepdims=True))
        z = np.concatenate([spec / 320, side / 320, power], axis=2)
        rows.append(np.log1p(z * 100 / scale))
    return (
        np.concatenate(rows).astype(np.float32)
        if rows
        else np.zeros((0, 6, 13), np.float32)
    )


def build_example(base, guide, mix, ref, sources):
    """前三路和参考谱均是秒制事件。特征生成结束后才用参考谱标记漏音。"""
    idx, meta = proposals(base, guide, mix)
    candidate = [guide[i] for i in idx]
    paths = [sources[role] for role in ("mix", "piano", "guitar", "bass", "other")]
    audio = np.stack([acoustics(p, candidate) for p in paths], axis=1)
    return {
        "x": meta,
        "a": audio,
        "c": np.asarray(candidate, dtype=float).reshape(-1, 5),
        "y": targets(base, candidate, ref),
        "b": np.asarray(base, dtype=float).reshape(-1, 5),
        "r": np.asarray(ref, dtype=float).reshape(-1, 5),
    }
