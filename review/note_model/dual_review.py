"""比较管弦工程与独立解码候选，按冻结的双来源判据制作力度试听。"""

import argparse
from pathlib import Path

import numpy as np

from core.midi.note_support import MIX_LIMIT, STEM_LIMIT, weak_pair, weak_sources


def sources(notes, timing):
    mix = timing[:, 0]
    section = notes[:, 3]
    if timing.shape[1] == 2:
        if not np.all(np.isin(section, [1, 2])):
            raise ValueError("只有管乐分轨，不能复核弦乐")
        stem = timing[:, 1]
    else:
        stem = timing[np.arange(len(notes)), np.where(section == 0, 2, 1)]
    return mix, stem


def select(notes, timing):
    mix, stem = sources(notes, timing)
    return np.isin(notes[:, 3], [0, 1, 2]) & weak_pair(
        notes[:, 0], notes[:, 1], mix, stem
    )


def read(path):
    with np.load(path) as z:
        if "y" not in z:
            raise ValueError(f"缺少参考谱标签 {path}")
        n = z["notes"]
        t = z["timing"]
        t = np.stack(sources(n, t), axis=1)
        valid = np.isin(n[:, 3], [0, 1, 2])
        return (
            n[valid],
            t[valid],
            (z["y"][valid] + z["held"][valid]) > 0,
            bool(z["synthetic"]),
        )


def observations(path):
    files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"没有缓存 {path}")
    samples = [read(f) for f in files]
    return (
        *[np.concatenate(v) for v in list(zip(*samples))[:3]],
        all(s[-1] for s in samples),
    )


def learn(train):
    from sklearn.linear_model import LogisticRegression

    n, t, y, synthetic = observations(train)
    if not synthetic:
        raise ValueError("不得用实录或工程训练")
    wind = n[:, 3] > 0
    print("管乐训练候选", wind.sum(), "无音高支持", (~y[wind, 0]).sum())
    result = {}
    for name, idx in (("原曲模型", [0]), ("分轨模型", [1]), ("双路模型", [0, 1])):
        x = t[wind][:, idx].reshape(wind.sum(), -1)
        clf = LogisticRegression(C=0.5, max_iter=300).fit(x, ~y[wind, 0])
        result[name] = np.r_[clf.intercept_, clf.coef_[0]]
    return result


def summarize(path, w=None):
    from sklearn.metrics import average_precision_score

    n, t, y, _ = observations(path)
    string = y[:, 1]
    wind = y[:, 2] | y[:, 3]
    owner = np.where(n[:, 3] == 0, string, wind)
    a, b = weak_sources(n[:, 0], n[:, 1], t[:, 0], t[:, 1])
    mix, stem = t[:, :, :8].max(2).T
    take = a & b
    print(path.stem, len(n), "无音高支持", (~y[:, 0]).sum())
    for name, k in (
        ("原曲", a),
        ("分轨", b),
        ("联合", take),
    ):
        print(
            name,
            k.sum(),
            "缺音高支持",
            (k & ~y[:, 0]).sum(),
            "来源族有支持",
            (k & owner).sum(),
            "齐奏",
            (k & wind & string).sum(),
        )
    if w is None:
        return
    # 和训练对象一致，仅对管乐候选比较学习排序与简单基线。
    ix = n[:, 3] > 0
    if not ix.any():
        return
    values = {
        "原曲峰值": -mix[ix],
        "分轨峰值": -stem[ix],
        "原曲持续": -t[ix, 0, 1],
        "原曲起音加持续": -t[ix, 0, :2].sum(1),
        "联合阈值排序": -np.maximum(mix[ix] / MIX_LIMIT, stem[ix] / STEM_LIMIT),
    }
    for name, coef in w.items():
        cols = t[ix].reshape(ix.sum(), -1)
        if name == "原曲模型":
            cols = t[ix, 0]
        if name == "分轨模型":
            cols = t[ix, 1]
        values[name] = cols @ coef[1:] + coef[0]
    print("管乐候选", ix.sum(), "其中无音高支持", (~y[ix, 0]).sum())
    for label, v in values.items():
        top = np.argsort(-v, kind="stable")[: take[ix].sum()]
        print(
            label,
            "AP",
            round(100 * average_precision_score(~y[ix, 0], v), 2),
            "等量命中",
            (~y[ix, 0][top]).sum(),
            "来源族有支持",
            owner[ix][top].sum(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    w = learn(args.train) if args.train else None
    if args.save:
        if not w:
            parser.error("--save 需要 --train")
        with args.save.open("xb") as f:
            np.savez_compressed(f, **w)
    for path in args.inputs:
        summarize(path, w)
