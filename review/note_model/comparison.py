"""分轨候选的对照实验。训练只用模拟曲，实录与工程按文件评估。"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


def neighborhood(notes, signal):
    """仅使用前后两秒内错开起奏、音程在七个半音内的样本。"""
    t, p = notes[:, 0], notes[:, 2]
    result = np.zeros_like(signal)
    for i, time in enumerate(t):
        left, right = np.searchsorted(t, [time - 2, time + 2])
        dt = np.abs(t[left:right] - time)
        dp = np.abs(p[left:right] - p[i])
        weights = np.exp(-dt - dp / 4) * (dt > 0.10) * (dp <= 7)
        result[i] = (weights @ signal[left:right] + 0.5) / (1 + weights.sum())
    return result


def design(data):
    n = data["notes"]
    s = data["timing"]
    wind = n[:, 3] > 0
    idx = np.arange(len(n))
    own = s[idx, 2 - wind.astype(int)]
    other = s[idx, 1 + wind.astype(int)]
    mix = s[:, 0]
    # 记录管乐、弦乐及原曲逐音音色，不让模型用样本标识推断标签。
    g = data["g"][:, :3]
    family = np.column_stack((g[:, 0], g[:, 1] + g[:, 2]))
    target = wind.astype(int)
    context = neighborhood(n, family)

    def pair(a):
        return np.column_stack((a[idx, target], a[idx, 1 - target]))

    return {
        "分轨": own,
        "原曲": mix,
        "对侧": other,
        "音色": pair(family),
        "乐句": pair(context),
    }


def read(path):
    with np.load(path) as z:
        n = z["notes"]
        take = np.isin(n[:, 3], [0, 1, 2])
        data = {k: z[k][take] for k in ("notes", "g", "timing")}
        if "y" not in z:
            raise ValueError(f"排序对照需要参考谱标签 {path}")
        supported = (z["y"][take] + z["held"][take]) > 0
        strings = supported[:, 1]
        wind = supported[:, 2] | supported[:, 3]
        expected = np.where(n[take, 3] == 0, strings, wind)
        data.update(
            absent=~supported[:, 0],
            wrong=~expected,
            unison=strings & wind,
        )
        return data, design(data), bool(z["synthetic"])


def load(path):
    files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    rows = [read(f) for f in files]
    if not rows:
        raise ValueError(f"目录为空 {path}")

    def merge(i):
        return {k: np.concatenate([r[i][k] for r in rows]) for k in rows[0][i]}

    return (
        merge(0),
        merge(1),
        all(r[2] for r in rows),
        np.concatenate([np.full(len(r[0]["notes"]), i) for i, r in enumerate(rows)]),
    )


def methods(x):
    m = x["原曲"]
    return {
        "分轨峰值": -x["分轨"][:, :6].max(1),
        "原曲峰值": -m[:, :6].max(1),
        "原曲持续": -m[:, 6],
        "分轨差值": x["对侧"][:, 6] - x["分轨"][:, 6],
        "单音音色": -x["音色"][:, 0],
        "邻近音色": -x["乐句"][:, 0],
    }


VARIANTS = {
    "仅分轨": ("分轨",),
    "仅原曲": ("原曲",),
    "双源": ("原曲", "分轨"),
    "三源": ("原曲", "分轨", "对侧"),
    "加音色": ("原曲", "分轨", "对侧", "音色"),
    "加乐句": ("原曲", "分轨", "对侧", "乐句"),
    "全部": ("原曲", "分轨", "对侧", "音色", "乐句"),
}


def matrix(x, keys):
    return np.column_stack([x[k] for k in keys])


def fit(train):
    d, x, synthetic, _ = load(train)
    if not synthetic:
        raise ValueError("禁止使用实录标注训练")
    models = {}
    for task in ("absent", "wrong"):
        select = ~d["absent"] if task == "wrong" else np.ones(len(d[task]), bool)
        for name, keys in VARIANTS.items():
            clf = LogisticRegression(C=0.5, max_iter=300).fit(
                matrix(x, keys)[select], d[task][select]
            )
            models[task + name] = np.r_[clf.intercept_, clf.coef_[0]]
    return models


def scores(task, x, models):
    out = methods(x)
    for name, keys in VARIANTS.items():
        if task + name in models:
            w = models[task + name]
            out[name] = matrix(x, keys) @ w[1:] + w[0]
    return out


def evaluate(path, models):
    data, x, _, pieces = load(path)
    for task in ("absent", "wrong"):
        mask = ~data["absent"] if task == "wrong" else np.ones(len(pieces), bool)
        label = data[task][mask]
        unison = data["unison"][mask]
        groups = pieces[mask]
        k = max(1, round(len(label) * 0.05))
        print(
            path.stem,
            "音高缺失" if task == "absent" else "来源族错配",
            len(label),
            label.sum(),
            "前",
            k,
            "齐奏",
            unison.sum(),
        )
        if not np.any(label) or np.all(label):
            print("缺少正例或负例，跳过排序比较")
            continue
        for name, values in scores(task, x, models).items():
            v = values[mask]
            top = np.argsort(-v, kind="stable")[:k]
            aps = []
            for piece in np.unique(groups):
                use = groups == piece
                if np.any(label[use]) and not np.all(label[use]):
                    aps.append(average_precision_score(label[use], v[use]))
            print(
                name,
                round(100 * average_precision_score(label, v), 2),
                round(100 * np.mean(aps), 2) if aps else None,
                int(label[top].sum()),
                int(unison[top].sum()),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, nargs="+")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    models = fit(args.train) if args.train else {}
    if args.save:
        if not models:
            parser.error("--save 需要 --train")
        with args.save.open("xb") as f:
            np.savez_compressed(f, **models)
    for path in args.test:
        evaluate(path, models)
