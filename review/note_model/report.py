"""检验固定候选的排序，或导出无需参考谱的只读复核表。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .evidence import FAMILIES, SHIFTS
from .model import octave_flags, predict


def export(path, data, pitch, active, family, flags):
    notes = data["notes"]
    features = data["x"]
    with path.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "起音秒",
                "结束秒",
                "音高",
                "工程族别",
                "轨序",
                "音序",
                "力度",
                "原音起奏",
                "低八度起奏",
                "高八度起奏",
                "原音发声",
                "低八度发声",
                "高八度发声",
                "实验八度差",
                "弦乐",
                "铜管",
                "木管",
                "钢琴",
                "原曲起音",
                "原曲持续",
                "修复器命中",
            ]
        )
        for i in np.argsort(np.maximum(pitch[:, 0], active[:, 0])):
            t, end, p, f, tr, n, v = notes[i]
            writer.writerow(
                [
                    round(t, 4),
                    round(end, 4),
                    int(p),
                    FAMILIES[int(f)] if f >= 0 else "其他",
                    int(tr),
                    int(n),
                    int(v),
                    *pitch[i].round(4),
                    *active[i].round(4),
                    SHIFTS[flags[i]],
                    *family[i].round(4),
                    *features[i, 0, [0, 1, 9]].round(4),
                ]
            )


def evaluate(rows):
    from sklearn.metrics import average_precision_score as ap

    y, base, score, g, pred, changed, after, held, frame, active, peak = [
        np.concatenate(col) for col in zip(*rows)
    ]
    err = y[:, 0] == 0
    print("候选", len(y), "未匹配", err.sum(), "起音基线 / 小模型")

    def compare(mask, a, b):
        return [round(ap(mask, z) * 100, 2) for z in (a, b)]

    if err.any():
        print("未匹配 AP", compare(err, -base, -score))
        k = max(1, round(0.05 * len(y)))
        print(
            "最可疑",
            k,
            "音中未匹配数",
            *[err[np.argsort(z)[:k]].sum() for z in (base, score)],
        )
    absent = err & ~held
    if absent.any():
        print(
            "无起音且无持续支持",
            absent.sum(),
            "起音 / 持续 / 两者最大值 / 双输出网络 / 六项峰值 AP",
            [
                round(ap(absent, -v) * 100, 2)
                for v in (
                    base,
                    frame,
                    np.maximum(base, frame),
                    np.maximum(score, active),
                    peak,
                )
            ],
        )
    print(
        "八度提议",
        changed.sum(),
        "改对",
        (changed & absent & after).sum(),
        "误伤",
        (changed & ~absent).sum(),
    )
    for j, name in enumerate(FAMILIES):
        matched = ~err
        label = y[matched, j + 1]
        if label.any():
            print(
                name, int(label.sum()), compare(label, g[matched, j], pred[matched, j])
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = []
    if args.csv and args.source.is_dir():
        parser.error("仅支持单个工程导出")
    with np.load(args.checkpoint) as checkpoint:
        state = dict(checkpoint)
        for path in (
            sorted(args.source.glob("*.npz")) if args.source.is_dir() else [args.source]
        ):
            if path.stem.endswith("_Synth") and args.source.is_dir():
                continue
            with np.load(path) as data:
                data = dict(data)
                pitch, active, family = predict(data, state)
                flags = octave_flags(data["notes"], pitch, active)
                if args.csv:
                    if data["notes"].shape[1] != 7:
                        parser.error("仅支持导出 score 提取的工程音符")
                    export(args.csv, data, pitch, active, family, flags)
                if "y" in data:
                    y = data["y"]
                    held = data["active"][:, :, 0] > 0
                    supported = held | (y[:, :, 0] > 0)
                    rows.append(
                        (
                            y[:, 0],
                            data["x"][:, 0, 0],
                            pitch[:, 0],
                            data["g"][:, :4],
                            family,
                            flags != 0,
                            supported[np.arange(len(y)), flags],
                            held[:, 0],
                            data["x"][:, 0, 1],
                            active[:, 0],
                            data["x"][:, 0, :6].max(1),
                        )
                    )
    if rows:
        evaluate(rows)
    elif not args.csv:
        parser.error("无参考谱时请指定 --csv")


if __name__ == "__main__":
    main()
