"""以 30 秒为单位为联合转谱提取声学与乐句特征。全程只读模型输出。"""

import math
from collections import defaultdict

import numpy as np
import soundfile as sf
from scipy.fft import rfft
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

WINDOW_SECONDS = 30


# 事件矩阵的列依次为起音秒、音高、结束秒、GM 编号、轨道索引、力度。
# 先排主谱，再排速写独有音，末尾是仅用于上下文的原声起音（编号 128）。
def candidates(b, guide, raw):
    ix = []
    for family in np.unique(guide[:, 3] // 8):
        base = b[b[:, 3] // 8 == family]
        for i in np.flatnonzero(guide[:, 3] // 8 == family):
            start, pitch = guide[i, :2]
            if not np.any((base[:, 1] == pitch) & (abs(base[:, 0] - start) <= 0.07)):
                ix.append(i)
    c = guide[ix]
    new = []
    for start, pitch, end, conf in raw:
        if np.any((b[:, 1] == pitch) & (abs(b[:, 0] - start) < 0.07)) or np.any(
            (guide[:, 1] == pitch) & (abs(guide[:, 0] - start) < 0.07)
        ):
            continue
        new.append((start, pitch, end, 128, -1, conf * 100))
    cand = np.vstack([b, c, np.array(new).reshape(-1, 6)])
    return {"b": b, "c": c, "raw": raw, "g": guide, "u": cand}


def align(a, b, tol=0.07):
    """在容差内按同音高一一匹配，先最大化对数再最小化时差。"""
    pairs = {}
    for pitch in np.intersect1d(a[:, 1], b[:, 1]):
        ia = np.flatnonzero(a[:, 1] == pitch)
        ib = np.flatnonzero(b[:, 1] == pitch)
        cost = abs(a[ia, 0, None] - b[ib, 0])
        cost[cost > tol + 1e-10] = len(ia) + len(ib) + 1
        ii, jj = linear_sum_assignment(cost)
        pairs.update(
            (ia[i], ib[j]) for i, j in zip(ii, jj) if cost[i, j] <= tol + 1e-10
        )
    return pairs


def _mono_16k(x, s):
    if s == 16000 and x.shape[1] == 1:
        return x[:, 0]
    g = math.gcd(s, 16000)
    return resample_poly(x.mean(1), 16000 // g, s // g)


def spectrum(x, s):
    x = _mono_16k(x, s)
    x = np.pad(x, (640, 640))
    frames = np.lib.stride_tricks.sliding_window_view(x, 1280)[::160]
    freq = (
        np.abs(rfft(frames * np.hanning(1280).astype(np.float32), n=2048, axis=1)) / 320
    )
    return freq


def sound(x, s, c):
    spec = spectrum(x, s)
    power = np.sqrt(np.sum(spec**2, axis=1))
    # 谐波、邻频、分频段和全局能量，起音与释放各自取样。
    times = np.hstack(
        [
            c[:, 0, None]
            + np.array([-0.12, -0.06, -0.02, 0.02, 0.05, 0.09, 0.15, 0.24, 0.38, 0.60]),
            c[:, 2, None] + np.array([-0.08, -0.03, 0.02, 0.07, 0.16]),
        ]
    )
    idx = np.rint(times * 100).astype(int).clip(0, len(spec) - 1)
    f0 = 440 * 2 ** ((c[:, 1] - 69) / 12) * 2048 / 16000
    center = f0[:, None] * np.array([0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12])
    k = np.rint(center).astype(int)

    def vals(neighbors):
        bins = k[:, :, None] + np.array(neighbors)
        q = spec[idx[:, :, None, None], bins[:, None].clip(0, 1024)]
        return q * (bins[:, None] < 1024) * (bins[:, None] >= 0)

    peak = vals([-1, 0, 1]).max(3)
    side = vals([-4, -3, 3, 4]).mean(3)
    broad = np.stack(
        [
            np.sqrt(np.sum(spec[:, i:j] ** 2, axis=1))
            for i, j in [
                (2, 16),
                (16, 32),
                (32, 64),
                (64, 128),
                (128, 256),
                (256, 512),
                (512, 1025),
            ]
        ],
        axis=1,
    )
    return np.log1p(
        np.concatenate([peak, side, broad[idx], power[idx, None]], axis=2) * 1e5
    ).astype(np.float16)


def stereo_view(x, s, c):
    g = math.gcd(s, 16000)
    mono = resample_poly(x.mean(1), 16000 // g, s // g)
    stereo = resample_poly((x[:, 0] - x[:, -1]) * 0.5, 16000 // g, s // g)
    wave = np.pad(np.stack((mono, stereo)), ((0, 0), (960, 960)))
    t = np.rint(c[:, 0, None] * 100).astype(int) + np.array(
        [-10, -4, 0, 3, 6, 10, 14, 20, 28, 40, 56, 75]
    )
    frames = np.lib.stride_tricks.sliding_window_view(wave, 1920, axis=-1)[:, ::160]
    sp = abs(rfft(frames * np.hanning(1920).astype(np.float32), n=2048, axis=-1)) / 480
    times = t.clip(0, sp.shape[1] - 1)
    fundamental = 440 * 2 ** ((c[:, 1] - 69) / 12) * 2048 / 16000
    hz = fundamental[:, None] * np.array(
        [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    )
    idx = np.rint(hz).astype(int)

    def near(ch, band):
        bins = idx[:, :, None] + np.array(band)
        q = sp[ch][times[:, :, None, None], bins[:, None].clip(0, 1024)]
        return q * (bins[:, None] <= 1024) * (bins[:, None] >= 0)

    main = near(0, [-1, 0, 1]).max(-1)
    side = near(1, [-1, 0, 1]).max(-1)
    back = near(0, [-4, -3, 3, 4]).mean(-1)
    env = np.sqrt((sp[0] ** 2).sum(1))[times, None]
    return np.log1p(np.concatenate([main, side, back, env], axis=2) * 1e5).astype(
        np.float16
    )


def flux(x, s, u):
    rate = 16000
    x = _mono_16k(x, s)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (400, 400)), 800)[::64]
    spec = abs(rfft(frames * np.hanning(800).astype(np.float32), n=1024))
    bands = np.stack(
        [
            np.sqrt((spec[:, a:b] ** 2).sum(1))
            for a, b in [(1, 8), (8, 32), (32, 96), (96, 200), (200, 400)]
        ],
        axis=1,
    )
    # 短窗内原声与目标声部的谐波增量。
    idx = np.rint(u[:, 0:1] * 250).astype(int) + np.arange(-24, 19)
    idx = idx.clip(0, len(spec) - 1)
    f0 = 440 * 2 ** ((u[:, 1] - 69) / 12) * 1024 / rate
    centers = np.rint(f0[:, None] * np.arange(1, 9)).astype(int)
    harm = spec[
        idx[:, :, None, None],
        (centers[:, None, :, None] + np.array([-1, 0, 1])).clip(0, 512),
    ].max(-1)
    vals = np.concatenate(
        [
            bands[idx],
            harm[:, :, :3],
            np.linalg.norm(harm[:, :, 3:], axis=2, keepdims=True),
        ],
        2,
    )
    return np.log(1e-5 + vals).astype(np.float16)


def acoustic(v, paths, offset):
    u = v["u"]
    idx = np.select([u[:, 3] // 8 == i for i in [0, 3, 4]], [1, 2, 3], default=4)
    out = np.zeros((len(u), 2, 43, 9), np.float16)

    lanes = []
    for j, f in enumerate(paths):
        s = sf.info(f).samplerate
        x, s = sf.read(
            f, start=s * offset, frames=s * WINDOW_SECONDS, dtype="float32", always_2d=True
        )
        if not len(x):
            raise ValueError(f"第 {offset} 秒没有音频数据 {f}")
        if not j:
            v["tone"] = stereo_view(x, s, u)
        # 频谱、起音和钢琴松键判断共用同一段单声道采样。
        mono = _mono_16k(x, s)
        if j == 1:
            v["piano_wave"] = mono
        lanes.append(sound(mono[:, None], 16000, u))
        subset = idx == j if j else idx >= 0
        if subset.any():
            out[subset, int(j > 0)] = flux(mono[:, None], 16000, u[subset])
    v["a"] = np.stack(lanes, 1)
    v["attack"] = out
    v["x"] = meta(v)


def meta(v):
    u = v["u"]
    b = v["b"]
    g = v["g"]
    raw = v["raw"]
    f = u[:, 3].astype(int) // 8
    x = [
        u[:, 1] / 127,
        np.log1p(u[:, 2] - u[:, 0]),
        u[:, 5] / 100,
        np.arange(len(u)) < len(b),
        np.arange(len(u)) >= len(b) + len(v["c"]),
    ]
    x.extend((f == j) for j in range(16))

    def same(z):
        near = (z[:, 1, None] == u[:, 1]) & (abs(z[:, 0, None] - u[:, 0]) <= 0.07)
        return near

    mat = same(raw)
    x.extend([mat.any(0), (mat * raw[:, 3, None]).max(0, initial=0)])
    for z in (b, g):
        dt = abs(z[:, 0, None] - u[:, 0])
        dp = z[:, 1, None] - u[:, 1]
        equal = z[:, 3, None] // 8 == f
        near = (dp == 0) & (dt <= 0.07)
        for i in range(16):
            x.append(near[z[:, 3] // 8 == i].any(0))
        x.extend(
            [
                np.log1p(equal.sum(0)),
                np.log1p((equal & (dp == 0)).sum(0)),
                np.log1p((equal & (dt <= 0.05)).sum(0)),
                np.log1p((equal & (dt <= 1.5)).sum(0)),
                np.log1p((dt <= 0.05).sum(0)),
                np.log1p((dt <= 0.02).sum(0)),
                ((dt <= 0.07) & (dp == 12)).any(0),
                ((dt <= 0.07) & (dp == -12)).any(0),
            ]
        )
        cross = (np.abs(z[:, 0, None] - u[:, 0]) < 0.075) & (
            np.abs(z[:, 2, None] - u[:, 2]) < 0.075
        )
        x.extend(
            [
                (near & cross).any(0),
                np.log1p((cross & equal).sum(0)),
                (near * z[:, 5, None]).max(0, initial=0) / 100,
            ]
        )
    return np.array(x, dtype=np.float32).T


def context(v, x):
    u = v["u"]
    times = u[:, 0]
    N = len(u)
    family = u[:, 3].astype(int) // 8
    y = np.stack(
        [
            np.arange(N) < len(v["b"]),
            x[:, 3],
            x[:, 2],
            x[:, 12],
            x[:, 15],
            x[:, 17],
            x[:, 21],
            x[:, 22],
            x[:, 23],
            x[:, 7],
            x[:, 8],
            x[:, 11],
            x[:, 27],
            x[:, 30],
            x[:, 31],
            x[:, 55],
            x[:, 56],
            x[:, 57],
            x[:, 58],
            x[:, 64],
            x[:, 65],
            x[:, 66],
            x[:, 67],
        ],
        1,
    )
    # 同一预测轨的局部统计
    features = []
    for typ in (0, 1):
        z = np.zeros((len(u), y.shape[1]), np.float32)
        for b in (True, False):
            for f in np.unique(family):
                ids = np.where((family == f) & ((np.arange(N) < len(v["b"])) == b))[0]
                if not len(ids):
                    continue
                ids = ids[np.argsort(times[ids])]
                t = times[ids]
                s = np.vstack([np.zeros(y.shape[1]), np.cumsum(y[ids], 0)])
                distance = 1.5 if typ == 0 else 30.0
                lo = np.searchsorted(t, t - distance)
                hi = np.searchsorted(t, t + distance, "right")
                z[ids] = (s[hi] - s[lo]) / (hi - lo)[:, None]
        features.append(z)
    return np.column_stack([x, *features])


def windows(v):

    lines = defaultdict(list)
    u = v["u"]
    for i, n in enumerate(u):
        lines[i < len(v["b"]), n[4]].append(i)
    ctx = np.zeros((len(u), 8), np.float32)
    out = []
    for seq in lines.values():
        for j, ix in enumerate(seq):
            n = u[ix]
            for pos, step in enumerate([-1, 1]):
                if 0 <= j + step < len(seq):
                    q = u[seq[j + step]]
                    ctx[ix, pos * 4 : pos * 4 + 4] = [
                        min(2, abs(q[0] - n[0])),
                        abs(q[0] - n[0]) < 0.04,
                        (q[1] - n[1]) / 12,
                        (q[1] == n[1]),
                    ]
        for k in range(0, len(seq), 24):
            chunk = seq[k : k + 24]
            out.append(chunk + [-1] * (24 - len(chunk)))
    return np.array(out), ctx


def release(v):
    b, m, g = v["b"], v["raw"], v["g"]
    n = len(b)
    a = v["a"][:n].astype(np.float32)
    alt = np.stack([b[:, 2]] * 3, 1)
    gm = align(b, g, 0.07)
    raw = align(b, m, 0.07)

    family = b[:, 3] // 8
    same = np.zeros(n)
    for h, jt, z in [(1, gm, g), (2, raw, m)]:
        for i, j in jt.items():
            alt[i, h] = z[j, 2]
            if h == 1:
                same[i] = family[i] == z[j, 3] // 8
    # 不跨越同轨同音的下一次触键。
    future = defaultdict(lambda: 100000.0)
    for i in reversed(range(n)):
        key = b[i, 4], b[i, 1]
        alt[i, 1:] = np.minimum(alt[i, 1:], future[key] - 0.01)
        future[key] = b[i, 0]
    d = alt - b[:, 0, None]
    for h in [1, 2]:
        invalid = (d[:, h] < 0.055) | (d[:, h] > 3)
        alt[invalid, h] = alt[invalid, 0]
    role = np.select([family == 0, family == 3, family == 4], [1, 2, 3], default=4)
    feat = [
        b[:, 1, None] / 100,
        b[:, 3, None],
        d,
        d[:, [1, 2]] - d[:, 0:1],
        abs(d[:, 1:2] - d[:, 2:]),
        same[:, None],
        v["x"][:n, [2, 3, 4, 55, 56, 57, 64, 65, 66]],
    ]
    # 释放前后的目标声部基频与谐波。
    for s in [a[np.arange(n), role], a[:, 0]]:
        for z in [
            s[:, :, 1],
            s[:, :, 1:7].max(2),
            s[:, :, 1:7].mean(2),
            s[:, :, 1:7].mean(2) - s[:, :, 13:19].mean(2),
            s[:, :, -1],
        ]:
            feat.extend(
                [
                    z[:, [3, 5, 6, 10, 11, 12, 13, 14]],
                    z[:, 10:] - z[:, 3:6].max(1, keepdims=True),
                    z[:, 10:13] - z[:, 12:15],
                ]
            )
    return np.column_stack(feat), alt
