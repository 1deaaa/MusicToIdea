"""将模拟乐段或 BSED 实录缓存为按曲分开的训练和评测样本。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .evidence import FAMILIES, VERSION, audio16, extract, hypotheses, load_local


def targets(notes, labels, tolerance=0.1):
    """逐候选多标签，齐奏时一个音可同时属于多个族。"""
    y = np.zeros((len(notes), 3, len(FAMILIES) + 1), np.float32)
    candidates = hypotheses(notes)
    for t, _, p, family in labels:
        hit = (abs(candidates[:, :, 0] - t) <= tolerance) & (candidates[:, :, 2] == p)
        y[:, :, 0][hit] = 1
        if 0 <= family < len(FAMILIES):
            y[:, :, int(family) + 1][hit] = 1
    return y


def sounding(notes, labels):
    """同音高与候选前 300 ms 至少重叠一半。分离发声支持与重新起奏。"""
    y = np.zeros((len(notes), 3, len(FAMILIES) + 1), np.float32)
    rows = hypotheses(notes).reshape(-1, 3)
    flat = y.reshape(-1, y.shape[-1])
    labels = np.asarray(labels).reshape(-1, 4)
    for p in np.unique(rows[:, 2]):
        i = np.where(rows[:, 2] == p)[0]
        a = rows[i, 0, None]
        length = np.clip(rows[i, 1, None] - a, 0.02, 0.30)
        for t, e, _, family in labels[labels[:, 2] == p]:
            hit = i[
                (np.minimum(e, a + length) - np.maximum(a, t) >= length * 0.5).ravel()
            ]
            flat[hit, 0] = 1
            if 0 <= family < len(FAMILIES):
                flat[hit, int(family) + 1] = 1
    return y


def bsed(path):
    names = [
        ["Violin", "Viola", "Violoncello", "Contrabass"],
        ["Trumpet", "French Horn", "Alto Trombone", "Tenor Trombone", "Bass Trombone"],
        ["Oboe", "Bassoon", "Contrabassoon", "Flute", "Clarinet", "Piccolo"],
    ]
    ids = {name: i for i, row in enumerate(names) for name in row}
    with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
        return np.array(
            [
                (
                    float(r["start_sec"]),
                    float(r["end_sec"]),
                    int(r["pitch"]),
                    ids.get(r["instrument"], -1),
                )
                for r in csv.DictReader(f, delimiter=";")
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--bsed", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("输入和缓存目录必须分开")
    model = load_local(args.weights, args.device)
    args.destination.mkdir(parents=True, exist_ok=True)
    for f in sorted(args.source.glob("BSED-*.wav" if args.bsed else "*.npz")):
        if args.bsed and f.stem.endswith("_Synth"):
            continue
        out = args.destination / (f.stem + ".npz")
        if out.exists():
            with np.load(out) as cached:
                if (
                    cached["version"] != VERSION
                    or "active" not in cached
                    or "synthetic" not in cached
                ):
                    raise ValueError(f"请更换缓存输出目录，发现过期样本 {out}")
            continue
        if args.bsed:
            result = extract(model, audio16(f))
            labels = bsed(f)
        else:
            with np.load(f) as data:
                result = extract(model, data["audio"], stem=data["stem"])
                labels = data["labels"]
        if result is None:
            continue
        y = targets(result["notes"], labels)
        print(f.name, len(y), y[:, 0].sum(0), flush=True)
        np.savez_compressed(
            out,
            **result,
            y=y,
            active=sounding(result["notes"], labels),
            synthetic=not args.bsed,
        )


if __name__ == "__main__":
    main()
