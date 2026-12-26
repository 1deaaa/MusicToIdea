"""离线训练补音候选判别器。预测时只用候选信息和同录音的分轨特征。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from .features import HAS_BASE, HAS_MIX, OVERLAP, targets


class Net(nn.Module):
    def __init__(self, audio):
        super().__init__()
        self.audio = audio
        if audio:
            self.enc = nn.Sequential(
                nn.Linear(78, 32), nn.ReLU(), nn.Linear(32, 8), nn.ReLU()
            )
        self.out = nn.Sequential(
            nn.Linear(90 if audio else 50, 48),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(48, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )

    def forward(self, x, a):
        if self.audio:
            x = torch.cat([x, self.enc(a.flatten(2)).flatten(1)], 1)
        return self.out(x).squeeze(1)


def fit(x, a, y, train, audio, seed, epochs=16):
    torch.manual_seed(seed)
    model = Net(audio)
    avg = x[train].mean(0)
    scale = x[train].std(0).clamp_min(0.1)
    vals = ((x - avg) / scale).clamp(-6, 6)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for ids in train[torch.randperm(len(train))].split(128):
            opt.zero_grad()
            loss(model(vals[ids], a[ids]), y[ids]).backward()
            opt.step()
    return model.eval(), avg, scale


def predict(state, x, a):
    model, avg, scale = state
    with torch.no_grad():
        return torch.cat(
            [
                model(((t - avg) / scale).clamp(-6, 6), u).sigmoid()
                for t, u in zip(x.split(256), a.split(256))
            ]
        ).numpy()


def signals(a, c):
    # 指定目标声部、混音及其他声部之间的相对发声强度。
    family = c[:, 3].astype(int) // 8
    role = np.select([family == 0, family == 3, family == 4], [1, 2, 3], default=4)
    i = np.arange(len(role))
    t = a[i, role]
    peers = a.copy()
    peers[i, role] = 0
    peers[:, 0] = 0
    strongest = peers.max(axis=1)
    salient = t[:, :, :6] - t[:, :, 6:12]
    diff = t - t[:, 0:1]
    return np.stack(
        (
            a[:, 0],
            t,
            strongest,
            diff,
            np.concatenate(
                [salient, t[:, :, :6] - strongest[:, :, :6], t[:, :, 12:]], 2
            ),
        ),
        axis=1,
    )


def features(v, mode):
    a = v["a"]
    if mode == "relative":
        a = signals(a, v["c"])
    return torch.from_numpy(v["x"]), torch.from_numpy(a) / 4


def train(rows, folder):
    """冻结三组网络，音符对照不读分轨频谱。"""
    y = torch.from_numpy(np.concatenate([v["y"] for v in rows]))
    if len(torch.unique(y)) != 2:
        raise ValueError("训练集必须同时有正负例")
    folder.mkdir(parents=True, exist_ok=False)
    for mode in ("notes", "audio", "relative"):
        x, a = [torch.cat(parts) for parts in zip(*(features(v, mode) for v in rows))]
        for seed in range(3):
            net, avg, scale = fit(
                x,
                a,
                y,
                torch.arange(len(y)),
                mode != "notes",
                seed,
                epochs=10 if mode == "relative" else 16,
            )
            torch.save(
                {"model": net.state_dict(), "mean": avg, "scale": scale},
                folder / f"{mode}{seed}.pt",
            )


def scores(rows, folder):
    result = {}
    for mode in ("notes", "audio", "relative"):
        x, a = [torch.cat(parts) for parts in zip(*(features(v, mode) for v in rows))]
        outputs = []
        for seed in range(3):
            state = torch.load(
                folder / f"{mode}{seed}.pt", weights_only=True, map_location="cpu"
            )
            net = Net(mode != "notes")
            net.load_state_dict(state["model"])
            outputs.append(predict((net.eval(), state["mean"], state["scale"]), x, a))
        result[mode] = np.mean(outputs, axis=0)
    return {
        "notes": result["notes"],
        "joint": (result["audio"] + result["relative"]) / 2,
    }


def choose(v, p, bracket):
    """只补入已有吉他或铜管，保护同键重奏及其他轨道的同音起奏。"""
    b, c, x = v["b"], v["c"], v["x"]
    accept = (
        (x[:, OVERLAP] == 0)
        & (x[:, HAS_BASE] > 0)
        & (x[:, HAS_MIX] > 0)
        & np.isin(c[:, 3] // 8, [3, 7])
        & (p >= 0.8)
    )
    selected = []
    for j in np.argsort(-p):
        if not accept[j]:
            continue
        start, pitch, end, program, _ = c[j]
        existing = b[b[:, 3] // 8 == program // 8]
        same = existing[existing[:, 3] == program]
        if len(same) < 8 and (len(np.unique(existing[:, 3])) > 1 or len(existing) < 8):
            continue
        if np.any((b[:, 1] == pitch) & (abs(b[:, 0] - start) <= 0.10)):
            continue
        if any(
            c[i, 1] == pitch and c[i, 0] < end + 0.02 and start < c[i, 2] + 0.02
            for i in selected
        ):
            continue
        selected.append(j)
    if bracket:

        def between(n):
            dt = b[b[:, 3] // 8 == n[3] // 8, 0] - n[0]
            return np.any((dt >= -0.6) & (dt < -0.05)) and np.any(
                (dt <= 0.6) & (dt > 0.05)
            )

        selected = [i for i in selected if between(c[i])]
    return np.asarray(selected, dtype=int)


def report(rows, prob, bracket):
    """补入候选后按族重新匹配，不把候选标签简单相加。"""
    hits = extra = refs = pred = before = wins = losses = 0
    for v, p in zip(rows, prob):
        base, ref = v["b"], v["r"]
        additions = v["c"][choose(v, p, bracket)]
        n = len(additions)
        h = int(targets([], base, ref).sum())
        z = int(targets([], np.concatenate((base, additions)), ref).sum())
        count = len(ref) + len(base)
        wins += int(z * count > h * (count + n))
        losses += int(z * count < h * (count + n))
        extra += n
        pred += len(base)
        refs += len(ref)
        before += h
        hits += z
    if not refs + pred:
        raise ValueError("测试集没有基线或参考音符，无法计算基线 F1")
    return {
        "added": extra,
        "gain": hits - before,
        "wins": wins,
        "losses": losses,
        "base_f1": 200 * before / (refs + pred),
        "f1": 200 * hits / (refs + pred + extra),
    }


def examples(paths):
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            rows.append({k: z[k] for k in ("x", "a", "b", "c", "r", "y")})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="逐片段记录文件、作品组和划分的 JSON"
    )
    parser.add_argument("output", type=Path, help="新建权重目录")
    args = parser.parse_args()
    torch.set_num_threads(1)

    rows = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if {v["split"] for v in rows} != {"train", "test"}:
        parser.error("必须提供 train 和 test 两个划分")
    train_rows, test_rows = [
        [r for r in rows if r["split"] == part] for part in ("train", "test")
    ]
    if {r["group"] for r in train_rows} & {r["group"] for r in test_rows}:
        parser.error("两个划分不能出现同一作品")

    def paths(subset):
        return [(args.manifest.parent / v["file"]).resolve() for v in subset]

    if len(set(paths(rows))) != len(rows):
        parser.error("输入文件重复")
    held = examples(paths(test_rows))
    labels = np.concatenate([z["y"] for z in held])
    if len(np.unique(labels)) != 2:
        parser.error("测试集需同时有正负例才能比较候选排序")
    train(examples(paths(train_rows)), args.output)
    for mode, probs in scores(held, args.output).items():
        print(mode, "AP", average_precision_score(labels, probs))
        parts = np.split(probs, np.cumsum([len(v["y"]) for v in held])[:-1])
        for bracket in (False, True):
            print("双侧约束" if bracket else "原始方案", report(held, parts, bracket))


if __name__ == "__main__":
    main()
