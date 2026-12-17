"""用相同 MUSDB 短样检验四轨模型能否替代六轨中的某一轨。"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

root = Path("output/rank1215")
bench = Path("output/bench1215")
datasets = {"mus": bench / "separation", "hold": bench / "challenge/hold"}


def predict(src, dest):
    sys.path.insert(0, str(root / "Music-Source-Separation-Training-main/models"))
    from scnet import SCNet

    config = yaml.safe_load((root / "xl.yaml").read_text().split("training:")[0])
    start = time.monotonic()
    net = SCNet(**config["model"])
    net.load_state_dict(torch.load(root / "xl.ckpt", map_location="cpu", weights_only=True))
    net.eval().cuda()
    wav, sr = sf.read(src, dtype="float32")
    assert sr == 44100
    size = config["audio"]["chunk_size"]
    step = size // 4
    x = np.pad(wav.T, ((0, 0), (size - step, size)), mode="reflect")
    mix = np.zeros((4, 2, x.shape[1]), dtype=np.float32)
    window = np.minimum(1, np.minimum(np.arange(size), np.arange(size)[::-1]) / (size // 10))
    div = np.zeros(x.shape[1])
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for pos in range(0, x.shape[1] - size + 1, step):
            cut = slice(pos, pos + size)
            y = net(torch.tensor(x[:, cut][None], device="cuda"))[0].float().cpu().numpy()
            mix[:, :, cut] += y * window
            div[cut] += window
    part = slice(size - step, size - step + len(wav))
    result = mix[:, :, part] / div[part]
    assert np.isfinite(result).all()
    print(src, time.monotonic() - start, torch.cuda.max_memory_allocated() / 2**30, flush=True)
    dest.mkdir(parents=True)
    for name, data in zip(net.sources, result):
        sf.write(dest / (name + ".wav"), data.T, sr, subtype="FLOAT")


def score(label, folder, methods):
    truth = np.load(folder / "truth.npy", mmap_mode="r")

    def read(path, stem):
        wave = sf.read(path / (stem + ".wav"), dtype="float32")[0]
        return wave.reshape(len(truth), -1, 2)[:, 44100 : 44100 + truth.shape[2]]

    for idx, role in enumerate(["drums", "bass", "other", "vocals"], 1):
        ref = truth[:, idx]
        valid = np.mean(ref**2, axis=(1, 2)) > 1e-7
        for key, path in methods.items():
            pred = read(path, role)
            if role == "other" and key == "SW":
                pred += read(path, "guitar") + read(path, "piano")
            if key == "SW":
                original = pred
            if key.startswith("SW+"):
                pred = (original + pred) * 0.5
            val = 10 * np.log10(
                np.sum(ref[valid] ** 2, axis=(1, 2))
                / np.maximum(1e-12, np.sum((ref[valid] - pred[valid]) ** 2, axis=(1, 2)))
            )
            if key == "SW":
                base = val
            print(
                label, role, key, len(val), round(float(val.mean()), 3), int((val > base).sum()), flush=True
            )
            for i, v, b in zip(np.flatnonzero(valid), val, base):
                yield label, i, role, key, float(v), float(v - b)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        folder = datasets[label]
        dest = root / label
        if not dest.exists():
            predict(folder / "mix.wav", dest)
        methods = {"SW": folder / "direct", "XL": dest, "Base": bench / "challenge/base" / label}
        if label == "mus":
            methods["Perceptual"] = bench / "challenge/perceptual" / label
        methods.update({"SW+XL": dest, "SW+Base": bench / "challenge/base" / label})
        rows = list(score(label, folder, methods))
        with (root / (label + "-scores.csv")).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["set", "index", "stem", "model", "sdr", "delta"])
            writer.writerows(rows)
