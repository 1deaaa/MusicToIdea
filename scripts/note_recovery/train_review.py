"""训练联合转谱声部复核器。输入仅含训练曲，模型永不读取验收曲或用户的参考谱。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from core.midi.voice_review.features import align, context, meta, release, windows
from core.midi.voice_review.model import (
    Line,
    NoteNet,
    Offset,
    PhraseTone,
    Tone,
    onset_inputs,
    pitch_duration,
    pitches,
)


def labels(v):
    b, u, r = v["b"], v["u"], v["r"]
    hit = np.zeros((len(u), 16), np.float32)

    for f in range(16):
        ids = np.flatnonzero(u[:, 3] // 8 == f)
        a = r[r[:, 3] // 8 == f]
        used = set()
        for group in (ids[ids < len(b)], ids[ids >= len(b)]):
            available = [i for i in range(len(a)) if i not in used]
            for i, j in align(u[group], a[available], 0.05).items():
                hit[group[i], f] = 1
                used.add(available[j])

        if not len(a):
            continue
        others = u[:, 3] // 8 != f
        hit[others, f] = (
            (a[:, 1, None] == u[others, 1])
            & (abs(a[:, 0, None] - u[others, 0]) <= 0.05)
        ).any(0)
    return hit


def targets(v):
    b, u, r = v["b"], v["u"], v["r"]
    n = len(u)
    y = np.full(n, -1.0)
    for f in sorted(set(u[:, 3] // 8)):
        if f == 16:
            continue
        ref = r[r[:, 3] // 8 == f]
        for src in (np.arange(n) < len(b), np.arange(n) >= len(b)):
            idx = np.flatnonzero((u[:, 3] // 8 == f) & src)
            for i, j in align(u[idx], ref, 0.075).items():
                y[idx[i]] = np.rint((ref[j, 0] - u[idx[i], 0]) * 250) + 19
    x, alt = release(v)
    family = b[:, 3] // 8
    good = np.full((len(b), 3), -1.0)
    for f in set(family):
        ids = np.flatnonzero(family == f)
        ref = r[r[:, 3] // 8 == f]
        for i, j in align(b[ids], ref, 0.05).items():
            good[ids[i]] = abs(alt[ids[i]] - ref[j, 2]) <= max(
                0.05, 0.2 * (ref[j, 2] - ref[j, 0])
            )
    return y, x, good


def train_note(x, y, a, idx, seed=0, epochs=12):
    torch.manual_seed(seed)
    net = NoteNet(x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    mu = x[idx].mean(0)
    sd = x[idx].std(0).clamp_min(0.25)
    sx = ((x - mu) / sd).clamp(-5, 5)
    loss = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        for i in idx[torch.randperm(len(idx))].split(384):
            if len(i) < 2:
                continue
            # 只扰动整体电平，保留各声部的相对响度。
            z = a[i]
            z = z + torch.randn(len(i), 1, 1, 1) * 0.45
            out = net(sx[i], z / 5)
            cost = loss(out, y[i])
            opt.zero_grad()
            cost.backward()
            opt.step()
    return net.eval(), mu, sd


def train_line(what, ids, seed, epochs=9):
    x, y, a, ww = what
    torch.manual_seed(seed)
    ok = torch.zeros(len(x), dtype=torch.bool)
    ok[ids] = True
    inds = ww[ok[ww[:, 0]]]
    model = Line(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025)
    loss = nn.BCEWithLogitsLoss()
    mu = x[ids].mean(0)
    sd = x[ids].std(0).clamp_min(0.25)
    sx = ((x - mu) / sd).clamp(-5, 5)
    for ep in range(epochs):
        for j in inds[torch.randperm(len(inds))].split(48):
            mask = j >= 0
            aa = a[j].clone() + torch.randn(len(j), 1, 1, 1, 1) * 0.4
            p = model(sx[j] * mask[:, :, None], (aa / 5) * mask[:, :, None, None, None])
            cost = loss(p[mask], y[j][mask])
            opt.zero_grad()
            cost.backward()
            opt.step()
    return model.eval(), mu, sd


def train_offset(data, idx, seed):
    w, x, y = data
    idx = idx[y[idx] >= 0]
    torch.manual_seed(seed)
    model = Offset()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    bins = torch.arange(39)
    t = torch.softmax(-0.5 * ((y[:, None] - bins) / 1.3) ** 2, 1)
    for ep in range(9):
        for ii in idx[torch.randperm(len(idx))].split(256):
            if len(ii) < 2:
                continue
            cost = nn.functional.cross_entropy(model(w[ii], x[ii]), t[ii])
            opt.zero_grad()
            cost.backward()
            opt.step()
    return model.eval()


def fit_tone(y, c, a, ids, seed=13, epochs=9):
    torch.manual_seed(seed)
    model = Tone()
    loss = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    for ep in range(epochs):
        model.train()
        for j in ids[torch.randperm(len(ids))].split(768):
            if len(j) < 2:
                continue
            # 小幅电平变化和整体声像扰动。
            z = a[j]
            z += torch.randn(len(j), 1, 1) * 0.5
            z[:, :, 17:34] += torch.randn(len(j), 1, 1) * 0.5
            yhat = model((z - 4) / 3, c[j])
            err = loss(yhat, y[j])
            opt.zero_grad()
            err.backward()
            opt.step()
        if ep == 6:
            opt.param_groups[0]["lr"] = 0.001

    return model.eval()


def train_duration(x, y):
    idx = y[:, 0] >= 0
    models = []
    for h in range(3):
        net = HistGradientBoostingClassifier(
            max_leaf_nodes=16,
            max_iter=70,
            l2_regularization=1.0,
            random_state=34,
            early_stopping=False,
        )
        net.fit(x[idx], y[idx, h])
        models.append(net)
    trees = np.zeros((3, 70, 31, 5))
    for i, net in enumerate(models):
        for j, (tree,) in enumerate(net._predictors):
            for k, r in enumerate(tree.nodes):
                trees[i, j, k] = (
                    [0, 0, k, k, r["value"]]
                    if r["is_leaf"]
                    else [
                        r[col]
                        for col in [
                            "feature_idx",
                            "num_threshold",
                            "left",
                            "right",
                            "value",
                        ]
                    ]
                )
    bias = np.array([net._baseline_prediction[0, 0] for net in models])
    return trees, bias


class ColorLink(PhraseTone):
    """仅训练阶段用近邻对约束音色编码，推理不对每个音对做分类。"""

    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(
            nn.Linear(64 * 2 + 13, 80),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(80, 40),
            nn.SiLU(),
            nn.Linear(40, 1),
        )

    def compare(self, a, b, c):
        return self.pair(torch.cat([abs(a - b), a * b, c], 1)).flatten()


def pair_examples(colors):

    offset = 0
    aa = []
    xx = []
    yy = []
    pairs = []
    for data in colors:
        c = data["c"]
        x = data["a"]
        y = data["y"]
        aa.append(x)
        xx.append(pitch_duration(c))
        yy.append(y)
        # 只配同曲近邻，打破同时间多个音的排列顺序。
        i = np.arange(len(c))
        for gap in range(1, 14):
            j = i[:-gap]
            k = j + gap
            near = abs(c[j, 0] - c[k, 0]) < 1.55
            pairs.append(np.column_stack((j[near] + offset, k[near] + offset)))
        offset += len(x)
    return [
        torch.tensor(np.concatenate(z), dtype=dt)
        for z, dt in zip([aa, xx, yy, pairs], [torch.float32] * 3 + [torch.long])
    ]


def fit_phrase(colors):
    torch.manual_seed(747)
    a, c, y, pairs = pair_examples(colors)
    net = ColorLink()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)

    for ep in range(11):
        if ep == 8:
            opt.param_groups[0]["lr"] = 0.001

        for ix in torch.randperm(len(pairs))[:240000].split(768):
            l, r = pairs[ix].T
            ids = torch.cat((l, r))
            x = a[ids]
            x += torch.randn(len(ids), 1, 1) * 0.6
            x[:, :, 17:34] += torch.randn(len(ids), 1, 1) * 0.45
            # 对音色做独立混合扰动。
            z = net((x - 4) / 3, c[ids])
            tag = net.tag(z)
            a1, b1 = z.chunk(2)
            same = net.compare(a1, b1, abs(c[l] - c[r]))
            target = ((y[l] * y[r]).sum(1) > 0).float()
            cost = nn.functional.binary_cross_entropy_with_logits(
                same, target
            ) + 3 * nn.functional.binary_cross_entropy_with_logits(tag, y[ids])
            opt.zero_grad()
            cost.backward()
            opt.step()

    return {
        key: value.numpy()
        for key, value in net.state_dict().items()
        if not key.startswith("pair.")
    }


def fit(rows, colors, out, legacy=False):
    entries = {"version": np.array(1 if legacy else 2)}
    if not legacy:
        entries.update(
            {"phrase." + key: value for key, value in fit_phrase(colors).items()}
        )

    def save(name, i, net, mu=None, sd=None):
        params = dict(net.state_dict())
        if mu is not None:
            params.update(mu=mu, sd=sd)
        entries.update(
            {f"{name}{i}.{k}": val.detach().cpu().numpy() for k, val in params.items()}
        )

    for v in rows:
        v["x"] = meta(v)
    offsets, x_end, y_end = [
        np.concatenate(z) for z in zip(*(targets(v) for v in rows))
    ]
    trees, bias = train_duration(x_end, y_end)
    base = torch.tensor(np.vstack([v["x"] for v in rows]))
    local = torch.tensor(np.vstack([context(v, v["x"]) for v in rows]))
    a = torch.tensor(np.vstack([v["a"][:, :, :9] for v in rows]), dtype=torch.float32)
    y = torch.tensor(np.vstack([labels(v) for v in rows]))
    indices = torch.arange(len(base))
    blocks = []
    ctx = []
    offset = 0
    for v in rows:
        chunk, aux = windows(v)
        blocks.append(np.where(chunk >= 0, chunk + offset, -1))
        offset += len(aux)
        ctx.append(aux)
    seq = torch.cat([local, torch.tensor(np.vstack(ctx))], 1)
    for seed in (0, 1):
        save("voice", seed, *train_note(base, y, a, indices, seed, epochs=12))
        save("vnew", seed, *train_note(local, y, a, indices, seed, epochs=10))
        save(
            "seq",
            seed,
            *train_line((seq, y, a, torch.tensor(np.vstack(blocks))), indices, seed),
        )
    w, x = [torch.cat(z) for z in zip(*(onset_inputs(v) for v in rows))]
    for i, seed in enumerate((11, 12)):
        save(
            "onset",
            i,
            train_offset(
                (w, x, torch.tensor(offsets, dtype=torch.long)), indices, seed
            ),
        )
    y, c, a = [
        torch.tensor(np.concatenate([v[k] for v in colors]), dtype=torch.float32)
        for k in ("y", "c", "a")
    ]
    for i, seed in enumerate((13, 23)):
        save(
            "color",
            i,
            fit_tone(
                y, torch.from_numpy(pitches(c.numpy())), a, torch.arange(len(y)), seed
            ),
        )
    np.savez_compressed(out, trees=trees, bias=bias, **entries)


def examples(path):
    for file in sorted(path.glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            yield dict(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("timbre", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--legacy", action="store_true", help="复现早期不含乐句音色编码器的权重"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请使用新的输出路径")
    torch.set_num_threads(4)
    fit(
        list(examples(args.clips)),
        list(examples(args.timbre)),
        args.output,
        args.legacy,
    )
