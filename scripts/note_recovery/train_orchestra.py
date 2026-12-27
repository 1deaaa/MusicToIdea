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


def _duet_loss(embedding, logits, labels):
    """同音齐奏可同时属于两族，仅单一标注的音参与音色间的对比。"""
    target = labels[:, [0, 5]]
    loss = nn.functional.binary_cross_entropy_with_logits(logits[:, [0, 5]], target)
    single = target.sum(1) == 1
    if single.sum() < 2:
        return loss
    vectors = nn.functional.normalize(embedding[single], dim=1)
    positive = target[single] @ target[single].T
    positive.fill_diagonal_(0)
    similarity = (vectors @ vectors.T) / 0.14
    similarity = similarity.masked_fill(
        torch.eye(len(similarity), dtype=torch.bool), -1e4
    )
    contrast = -(similarity.log_softmax(1) * positive).sum(1) / positive.sum(1).clamp(
        min=1
    )
    return loss + 0.25 * contrast.mean()


def fit(records, *, duet=False):
    torch.manual_seed(595 if duet else 448)
    audio, meta, labels = [
        torch.tensor(np.concatenate(parts), dtype=torch.float32)
        for parts in zip(*records)
    ]
    net = PhraseTone()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003 if duet else 0.0035)
    epochs, decay, batch, noise = (14, 11, 384, 0.10) if duet else (17, 13, 512, 0.12)
    for epoch in range(epochs):
        if epoch == decay:
            optimizer.param_groups[0]["lr"] = 0.001
        for ids in torch.randperm(len(audio)).split(batch):
            if len(ids) < 2:
                continue
            # 电平和侧声道强度独立变化，避免只记住某个音源的混音。
            x = audio[ids]
            x += torch.randn(len(ids), 1, 1) * 0.65
            x[:, :, 17:34] += torch.randn(len(ids), 1, 1) * 0.35
            x += torch.randn_like(x) * noise
            embedding = net((x - 4) / 3, meta[ids])
            logits = net.tag(embedding)
            y = labels[ids]
            if duet:
                loss = _duet_loss(embedding, logits, y)
            else:
                per_class = nn.functional.binary_cross_entropy_with_logits(
                    logits, y, reduction="none"
                )
                loss = (per_class * (1 + y)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {key: value.numpy() for key, value in net.state_dict().items()}


def train(orchestra, contrasts, output, *, duet=None):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(3)
    records = list(examples(orchestra))
    weights = {"version": np.array(1)}
    weights.update({"expert." + k: v for k, v in fit(records).items()})
    for directory in contrasts:
        records.extend(examples(directory))
    weights.update({"general." + k: v for k, v in fit(records).items()})
    if duet is not None:
        params = fit(list(examples(duet)), duet=True)
        weights.update({"duet." + k: v for k, v in params.items()})
    with output.open("xb") as stream:
        np.savez_compressed(stream, **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orchestra", type=Path, help="管弦样本目录")
    parser.add_argument(
        "contrasts", type=Path, nargs="+", help="按顺序读入的跨曲风反例目录"
    )
    parser.add_argument("--output", type=Path, required=True, help="输出权重 NPZ")
    parser.add_argument("--duet", type=Path, help="可选的键盘和弦乐重叠样本目录")
    args = parser.parse_args()
    train(args.orchestra, args.contrasts, args.output, duet=args.duet)
