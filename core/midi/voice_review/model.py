"""联合转谱的小型 CPU 集成模型。参数为纯数值数组，不加载可执行对象。"""

import numpy as np
import torch
from scipy.special import expit
from torch import nn

from .features import context, release, windows


class NoteNet(nn.Module):
    def __init__(self, dim=77):
        super().__init__()
        self.ac = nn.Sequential(
            nn.Linear(9 * 32, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 16),
        )
        self.head = nn.Sequential(
            nn.Linear(dim + 80, 112),
            nn.BatchNorm1d(112),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(112, 64),
            nn.SiLU(),
            nn.Linear(64, 16),
        )

    def forward(self, x, a):
        z = self.ac(a.flatten(0, 1).flatten(1)).view(len(x), 80)
        return self.head(torch.cat([x, z], 1))


class Line(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ac = nn.Sequential(nn.Linear(9 * 32, 48), nn.SiLU(), nn.Linear(48, 12))
        self.proj = nn.Sequential(
            nn.Linear(dim + 60, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.18)
        )
        self.rnn = nn.GRU(96, 48, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 16))

    def forward(self, x, a):
        z = self.ac(a.flatten(0, 2).flatten(1)).reshape(*x.shape[:2], 60)
        h = self.proj(torch.cat([x, z], 2))
        f, _ = self.rnn(h)
        return self.head(torch.cat([h, f], 2))


class Tone(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(52, 56), nn.SiLU(), nn.Linear(56, 32), nn.SiLU()
        )
        self.net = nn.Sequential(
            nn.Linear(12 * 32 + 12, 144),
            nn.BatchNorm1d(144),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(144, 96),
            nn.SiLU(),
            nn.Linear(96, 16),
        )

    def forward(self, a, c):
        x = self.enc(a.flatten(0, 1)).reshape(len(a), -1)
        return self.net(torch.cat([x, c], 1))


def pitches(c):
    p = c[:, 1, None].astype("float32")
    return np.maximum(1 - abs(p - np.arange(24, 96, 6, dtype=np.float32)) / 8, 0)


class Offset(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(18, 32, 5),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 24, 5),
            nn.SiLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(24, 12, 3),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(12 * 15 + 27, 96),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(96, 39),
        )

    def forward(self, w, x):
        return self.head(torch.cat((self.conv(w).flatten(1), x), 1))


def onset_inputs(v):
    a = v["attack"].astype(np.float32)
    u = v["u"]
    ctx = v["x"][:, [0, 1, 2, 3, 4, 55, 57, 58, 65, 66]]
    meta = np.column_stack(
        [ctx, np.eye(17, dtype=np.float32)[u[:, 3].astype(int) // 8]]
    )
    w = (a - a.mean(2, keepdims=True)).transpose(0, 1, 3, 2).reshape(len(u), 18, 43)
    return torch.from_numpy(w), torch.from_numpy(meta)


def _end_probability(x, trees, bias):
    """按层并行走完三组直方图提升树，各列对应主谱、速写、原声。"""
    result = np.broadcast_to(bias, (len(x), 3)).copy()
    for col, forest in enumerate(trees):
        # 每棵树至多 16 个叶节点。叶节点的左右子指针均指回自身。
        idx = np.zeros((len(forest), len(x)), dtype=np.int32)
        ids = np.arange(len(forest))[:, None]
        for _ in range(16):
            node = forest[ids, idx]
            go_left = x[np.arange(len(x)), node[:, :, 0].astype(int)] <= node[:, :, 1]
            nxt = np.where(go_left, node[:, :, 2], node[:, :, 3]).astype(np.int32)
            if np.array_equal(idx, nxt):
                break
            idx = nxt
        else:
            raise ValueError("音尾模型含无效路径")
        result[:, col] += node[:, :, 4].sum(0)
    return expit(result)


def pitch_duration(c):
    pitch = pitches(c)
    return np.column_stack([pitch, np.log1p(np.clip(c[:, 2] - c[:, 0], 0, 3))]).astype(
        np.float32
    )


class PhraseTone(nn.Module):
    def __init__(self):
        super().__init__()
        self.env = nn.Sequential(
            nn.Linear(52, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.encode = nn.Sequential(
            nn.Linear(12 * 24 + 13, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.tag = nn.Linear(64, 16)

    def forward(self, x, c):
        a = self.env(x).flatten(1)
        return self.encode(torch.cat([a, c], 1))


class Reviewer:
    def __init__(self, path):
        self.nets = {}
        self.stats = {}
        with np.load(path, allow_pickle=False) as weights:
            version = int(weights["version"])
            if version not in (1, 2):
                raise ValueError("声部模型版本不兼容")
            self.phrase = None
            if version == 2:
                with torch.device("meta"):
                    self.phrase = PhraseTone()
                self.phrase.load_state_dict(
                    {
                        key: torch.from_numpy(weights["phrase." + key])
                        for key in self.phrase.state_dict()
                    },
                    assign=True,
                )
                self.phrase.eval()
            self.trees = weights["trees"]
            self.bias = weights["bias"]
            for name, constructor in [
                ("voice", NoteNet),
                ("vnew", NoteNet),
                ("seq", Line),
                ("color", Tone),
                ("onset", Offset),
            ]:
                self.nets[name] = []
                for i in range(2):
                    key = f"{name}{i}."
                    dims = []
                    if name in ("voice", "vnew", "seq"):
                        mu, sd = [
                            torch.from_numpy(weights[key + p]) for p in ["mu", "sd"]
                        ]
                        self.stats[name, i] = mu, sd
                        dims.append(len(mu))
                    with torch.device("meta"):
                        net = constructor(*dims)
                    net.load_state_dict(
                        {
                            param: torch.from_numpy(weights[key + param])
                            for param in net.state_dict()
                        },
                        assign=True,
                    )
                    self.nets[name].append(net.eval())

    @torch.inference_mode()
    def predict(self, v):
        x = v["x"]
        local = context(v, x)
        blocks, ctx = windows(v)
        blocks = torch.from_numpy(blocks)
        acoustic = torch.tensor(v["a"][:, :, :9], dtype=torch.float32) / 5
        pred = []
        for name, features in [
            ("vnew", local),
            ("seq", np.column_stack([local, ctx])),
            ("voice", x),
        ]:
            for i, net in enumerate(self.nets[name]):
                mu, sd = self.stats[name, i]
                z = ((torch.from_numpy(features) - mu) / sd).clamp(-5, 5)
                if name == "seq":
                    q = torch.zeros((len(x), 16))
                    for j in blocks.split(64):
                        mask = j >= 0
                        out = net(
                            z[j] * mask[:, :, None],
                            acoustic[j] * mask[:, :, None, None, None],
                        )
                        q[j[mask]] = out[mask].sigmoid()
                else:
                    q = net(z, acoustic).sigmoid()
                pred.append(q.numpy())
        a = (torch.tensor(v["tone"], dtype=torch.float32) - 4) / 3
        c = torch.from_numpy(pitches(v["u"]))
        tone = sum(m(a, c).sigmoid().numpy() for m in self.nets["color"]) / 2
        phrase = None
        if self.phrase is not None:
            info = torch.from_numpy(pitch_duration(v["b"]))
            h = self.phrase(a[: len(info)], info)
            phrase = self.phrase.tag(h).sigmoid().numpy()
        w, meta = onset_inputs(v)
        timing = sum(m(w, meta).softmax(1).numpy() for m in self.nets["onset"]) / 2
        feats, alt = release(v)
        return (
            np.mean(pred, 0),
            tone,
            timing,
            (alt, _end_probability(feats, self.trees, self.bias)),
            phrase,
        )
