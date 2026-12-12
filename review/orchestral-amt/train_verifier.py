"""用程序合成乐段训练小型起音复核器。无需录音、参考谱或额外下载训练集。"""

import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.signal import fftconvolve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from core.midi.mix_evidence import detect_candidates, Candidate
from core.midi.harmonics import partials

SR = 16000


def synthesize(seed):
    """随机和弦、错峰齐奏、弱基频、颤音、混响及无调打击干扰。"""
    rng = np.random.default_rng(seed)
    audio = np.zeros(48 * SR)
    truth = []
    for b in range(96):
        root = rng.integers(34, 55)
        tones = root + np.array([0, 7, 12, 15, 19, 24, 27, 31, 36])
        for offset in np.arange(0, 0.5, rng.choice([0.125, 0.25, 0.5, 0.5])):
            onset = 0.5 * b + offset
            for p in rng.choice(tones, size=rng.integers(1, 7), replace=False):
                start = onset + rng.uniform(0, 0.045)
                truth.append((p, start))
                i = int(start * SR)
                d = rng.uniform(0.08, 0.7)
                t = np.arange(min(len(audio) - i, int((d + 0.25) * SR))) / SR
                env = np.minimum(t / rng.uniform(0.004, 0.08), 1) * np.exp(
                    -rng.uniform(0.2, 6) * t - 20 * np.maximum(0, t - d)
                )
                f = 440 * 2 ** ((p - 69 + rng.uniform(-0.16, 0.16)) / 12)
                phase = 2 * np.pi * f * t + rng.uniform(0, 1) * np.sin(
                    2 * np.pi * rng.uniform(4, 7) * t
                )
                h = np.arange(1, min(11, int(7600 / f) + 1))
                amp = rng.uniform(0.06, 1, len(h)) / h ** rng.uniform(0.4, 1.6)
                signal = sum(
                    a * np.sin(k * phase + rng.uniform(-3, 3)) for k, a in zip(h, amp)
                )
                audio[i : i + len(t)] += signal * env * rng.uniform(0.15, 1)
            if rng.random() < 0.45:
                i = int(onset * SR)
                t = np.arange(min(len(audio) - i, SR // 5)) / SR
                audio[i : i + len(t)] += rng.normal(size=len(t)) * np.exp(-t * 35) * 0.5
    impulse = (
        rng.normal(size=SR) * np.exp(-np.arange(SR) / SR * 6) * rng.uniform(0.003, 0.02)
    )
    audio += fftconvolve(audio, impulse)[: len(audio)]
    return (audio / np.max(np.abs(audio))).astype("float32"), truth


def features(wave, notes):
    """置信度、时值、谐波占比、起音增量、频谱对比及基频相对强度。"""
    current = partials(wave, notes)
    before = partials(wave, notes, -0.075)

    def ratio(a, b):
        return np.log((a + 1e-6) / (b + 1e-6)).clip(-5, 5)

    signal = current[:, :3].sum(axis=1)
    return np.column_stack(
        [
            [n.confidence for n in notes],
            np.log([min(2, max(0.025, n.end - n.start)) for n in notes]),
            ratio(signal, current[:, 6]),
            ratio(signal, before[:, :3].sum(axis=1)),
            ratio(signal, current[:, 3:6].sum(axis=1)),
            ratio(current[:, 0], signal),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/midi/dettato-notes/dettato-notes.safetensors"),
    )
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    samples = []
    for seed in range(10):
        path = args.cache / f"synthetic-{seed}.npz"
        if not path.exists():
            wave, truth = synthesize(seed)
            candidates = list(detect_candidates(wave, args.weights))
            np.savez(path, wave=wave, truth=truth, events=candidates)
            print(seed, len(candidates), flush=True)
        samples.append(path)
    rows = []
    for path in samples:
        with np.load(path) as data:
            notes = [Candidate(int(p), s, e, c) for p, s, e, c in data["events"]]
            used = set()
            labels = []
            truth = data["truth"]
            for note in notes:
                distances = [
                    (abs(t - note.start), i)
                    for i, (p, t) in enumerate(truth)
                    if p == note.pitch and i not in used
                ]
                d, i = min(distances, default=(1, -1))
                if d < 0.08:
                    used.add(i)
                labels.append(d < 0.08)
            rows.append((features(data["wave"], notes), labels))
    x, y = (np.concatenate(col) for col in zip(*rows[:8]))
    xt, yt = (np.concatenate(col) for col in zip(*rows[8:]))
    model = LogisticRegression(max_iter=500).fit(x, y)
    print("样本", len(x), len(xt), "截距", model.intercept_, "系数", model.coef_)
    for score in [xt[:, 0], model.decision_function(xt)]:
        print(
            "测试 AUROC / AP",
            roc_auc_score(yt, score),
            average_precision_score(yt, score),
        )


if __name__ == "__main__":
    main()
