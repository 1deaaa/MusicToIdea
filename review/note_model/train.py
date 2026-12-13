"""仅接受按种子生成的训练缓存。实录和成品谱通过独立的 report 命令检查。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .evidence import VERSION
from .model import inputs


def fit(matrix, y, prefix, epochs=14):
    mean = matrix.mean(0)
    std = matrix.std(0).clip(0.01)
    z = torch.from_numpy(np.clip((matrix - mean) / std, -5, 5))
    target = torch.from_numpy(y)
    net = nn.Sequential(
        nn.Linear(z.shape[1], 48),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(48, target.shape[1]),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    criterion = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for idx in torch.randperm(len(z)).split(256):
            loss = criterion(net(z[idx]), target[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    w, b, v, c = [p.detach().numpy() for p in net.parameters()]
    return {
        prefix + k: a
        for k, a in zip(
            ("mean", "std", "w", "b", "v", "c"), (mean, std, w.T, b, v.T, c)
        )
    }


def train(path):
    torch.set_num_threads(2)
    torch.manual_seed(20261213)
    samples = []
    for f in sorted(path.glob("*.npz")):
        if not f.stem.isdecimal():
            raise ValueError("训练目录应仅包含按种子生成的模拟样本")
        with np.load(f) as data:
            if (
                not data["synthetic"]
                or data["version"] != VERSION
                or data["notes"].shape[1] != 3
            ):
                raise ValueError(f)
            samples.append(
                (
                    data["x"],
                    data["g"],
                    np.concatenate((data["y"], data["active"][:, :, :1]), axis=2),
                )
            )
    if not samples:
        raise ValueError("训练缓存为空")
    x, g, y = [np.concatenate(z) for z in zip(*samples)]
    pitch, timbre = inputs(x, g)
    valid = pitch[:, :, 12] > 0
    matched = y[:, 0, 0] > 0
    print(
        "乐段",
        len(samples),
        "原音",
        len(y),
        "音高假设",
        valid.sum(),
        "音色样本",
        matched.sum(),
    )
    return dict(
        version=VERSION,
        **fit(pitch[valid], y[valid][:, [0, -1]], "pitch"),
        **fit(timbre[matched], y[matched, 0, 1:-1], "family"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if args.checkpoint.exists() or args.checkpoint.suffix.lower() != ".npz":
        parser.error("请指定新的 .npz 权重路径")
    weights = train(args.source)
    with args.checkpoint.open("xb") as dest:
        np.savez_compressed(dest, **weights)
