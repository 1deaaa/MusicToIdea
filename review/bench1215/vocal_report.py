"""逐段计算留出集人声与伴奏，输出同段试听和曲目级重采样区间。"""

import csv

import numpy as np
import soundfile as sf

from review.bench1215.score import root

base = root / "challenge"
hold = base / "hold"
sr = 44100
x = np.load(hold / "truth.npy", mmap_mode="r")


def read(path):
    return sf.read(path, dtype="float32")[0].reshape(len(x), -1, 2)[:, sr : sr + x.shape[2]]


mix = x[:, 0]
ref = x[:, 4]
a = read(hold / "leap/vocals.wav")
b = read(base / "base/hold/vocals.wav")


def score(truth, pred):
    return 10 * np.log10(np.sum(truth**2, axis=(1, 2)) / np.sum((pred - truth) ** 2, axis=(1, 2)))


data = []
for truth, old, new in [(ref, a, b), (x[:, 1:4].sum(1), read(hold / "leap/other.wav"), mix - b)]:
    u = score(truth, old)
    v = score(truth, new)
    diff = v - u
    rng = np.random.default_rng(1215)
    dist = rng.choice(diff, (10000, len(diff))).mean(1)
    print(u.mean(), v.mean(), diff.mean(), sum(diff > 0), np.percentile(dist, [2.5, 97.5]))
    data.extend([u, v])

    def matched(pred, truth=truth):
        scale = np.sum(truth * pred, axis=(1, 2), keepdims=True) / np.sum(pred**2, axis=(1, 2), keepdims=True)
        return score(truth, pred * scale)

    print("单段最佳增益", matched(old).mean(), matched(new).mean())
print("同一残差算法", score(x[:, 1:4].sum(1), mix - a).mean())
with (base / "voice.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["曲目", "人声Leap", "人声Sub", "伴奏Leap", "伴奏Sub"])
    w.writerows(zip((hold / "songs.txt").read_text(encoding="utf8").splitlines(), *data))
gain = data[1] - data[0]
for name, i in [("typical", np.argsort(gain)[len(x) // 2]), ("loss", np.argmin(gain))]:
    print(name, i, gain[i])
    clips = [mix[i], a[i], b[i], ref[i]]
    wave = np.concatenate([np.pad(c, ((0, sr // 2), (0, 0))) for c in clips])
    sf.write(base / (name + ".wav"), wave / max(1, np.max(abs(wave))), sr)
