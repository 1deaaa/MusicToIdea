"""训练联合转谱的管弦音色网络和适用范围判别网络。输入为已授权的同版音色样本。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from core.midi.voice_review.model import PhraseTone, pitch_duration


def examples(folder):
    files = sorted(folder.glob("*.npz"))
    if not files:
        raise ValueError(f"缺少训练样本 {folder}")
    for file in files:
        with np.load(file, allow_pickle=False) as sample:
            yield sample["a"], pitch_duration(sample["c"]), sample["y"]


def fit(records):
    torch.manual_seed(448)
    audio, meta, labels = [
        torch.tensor(np.concatenate(parts), dtype=torch.float32)
        for parts in zip(*records)
    ]
    net = PhraseTone()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0035)
    for epoch in range(17):
        if epoch == 13:
            optimizer.param_groups[0]["lr"] = 0.001
        for ids in torch.randperm(len(audio)).split(512):
            if len(ids) < 2:
                continue
            # 电平和侧声道强度独立变化，避免只记住某个音源的混音。
            x = audio[ids]
            x += torch.randn(len(ids), 1, 1) * 0.65
            x[:, :, 17:34] += torch.randn(len(ids), 1, 1) * 0.35
            x += torch.randn_like(x) * 0.12
            logits = net.tag(net((x - 4) / 3, meta[ids]))
            y = labels[ids]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y, reduction="none"
            )
            optimizer.zero_grad()
            (loss * (1 + y)).mean().backward()
            optimizer.step()
    return {key: value.numpy() for key, value in net.state_dict().items()}


def train(orchestra, contrasts, output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(3)
    records = list(examples(orchestra))
    weights = {"version": np.array(1)}
    weights.update({"expert." + k: v for k, v in fit(records).items()})
    for directory in contrasts:
        records.extend(examples(directory))
    weights.update({"general." + k: v for k, v in fit(records).items()})
    with output.open("xb") as stream:
        np.savez_compressed(stream, **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orchestra", type=Path, help="管弦样本目录")
    parser.add_argument(
        "contrasts", type=Path, nargs="+", help="按顺序读入的跨曲风反例目录"
    )
    parser.add_argument("--output", type=Path, required=True, help="输出权重 NPZ")
    args = parser.parse_args()
    train(args.orchestra, args.contrasts, args.output)
