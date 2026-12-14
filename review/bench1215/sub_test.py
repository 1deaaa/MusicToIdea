"""用官方四轨推理器复测，统一重采样回源文件时间轴。"""

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from subroformer.inference.engine import load_separator, separate_audio

root = Path("output/bench1215")
base = root / "challenge"


def predict(variant, sources):
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    suffix = "" if variant == "base" else "_silu"
    cfg = base / "SubRoformer-main/subroformer/configs" / f"sbroformer_base_4stem{suffix}.yaml"
    ckpt = base / (
        "base.safetensors" if variant == "base" else "base_perceptual_finetuned_200000.safetensors"
    )
    model, config = load_separator(cfg, ckpt, device="cuda", local_files_only=True)
    print(variant, "加载", time.monotonic() - t)
    for label in sources:
        src = root / "separation/mix.wav" if label == "mus" else base / label / "mix.wav"
        dest = base / variant / label
        dest.mkdir(parents=True, exist_ok=True)
        t = time.monotonic()
        x, sr = sf.read(src, dtype="float32", always_2d=True)
        audio = soxr.resample(x, sr, 48000).T
        with torch.inference_mode():
            stems = separate_audio(model, audio, config, hop_ratio=4, batch_size=1, amp_dtype=torch.bfloat16)
        for name, wave in stems.items():
            result = soxr.resample(wave.T, 48000, sr)[: len(x)]
            assert len(result) == len(x) and np.isfinite(result).all()
            sf.write(dest / (name + ".wav"), result, sr, subtype="FLOAT")
        print(variant, label, time.monotonic() - t, torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    for variant in ("base", "perceptual"):
        predict(variant, sys.argv[1:])
