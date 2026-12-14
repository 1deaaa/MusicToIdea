"""同一解码时轴对照四轨及人声融合，空目标单独排除。"""

from pathlib import Path

import numpy as np
import soundfile as sf

root = Path("output/bench1215")
base = root / "challenge"

for label in ["mus", "hold"]:
    old = root / "separation" if label == "mus" else base / label
    truth = np.load(old / "truth.npy", mmap_mode="r")

    def read(p, truth=truth):
        return sf.read(p, dtype="float32")[0].reshape(len(truth), -1, 2)[:, 44100 : 44100 + truth.shape[2]]

    for index, name in enumerate(["drums", "bass", "other", "vocals"], 1):
        a = truth[:, index]
        energy = np.sum(a * a, axis=(1, 2))

        def score(x, energy=energy, a=a):
            return 10 * np.log10(
                np.maximum(energy, 1e-12) / np.maximum(1e-12, np.sum((x - a) ** 2, axis=(1, 2)))
            )

        src = old / ("leap" if name == "vocals" else "direct")
        before = read(src / (name + ".wav"))
        if name == "other":
            before += read(src / "piano.wav") + read(src / "guitar.wav")
        after = read(base / "base" / label / (name + ".wav"))
        mask = energy > 1e-7 * a.shape[1] * 2
        ref = score(before)[mask]
        print(label, name, len(ref), round(ref.mean(), 3))
        for method, data in [("base", after), ("mean", (before + after) * 0.5)]:
            s = score(data)[mask]
            d = s - ref
            print(
                method,
                round(s.mean(), 3),
                round(d.mean(), 3),
                sum(d > 0),
                np.round(np.percentile(d, [5, 50, 95]), 2),
            )
