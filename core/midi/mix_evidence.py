"""按原始录音时间轴提取独立的有调起音候选。"""

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .recovery import Onsets


def detect_mix_onsets(
    wave: np.ndarray, weights: Path, check_cancelled: Callable[[], None] | None = None,
) -> Onsets:
    """以重叠窗做局部复核，分段核心区互斥，不重复计入接缝音符。"""
    from dettato.transcriber import Transcriber
    from dettato.transcriber.model import LaneNet
    from safetensors.torch import load_file

    if not wave.size or np.max(np.abs(wave)) < 1e-5:
        return
    cfg = json.loads(weights.with_name("config.json").read_text(encoding="utf-8"))
    network = LaneNet(**cfg["model"])
    network.load_state_dict(load_file(str(weights)))
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    model = Transcriber(network, cfg["thresholds"], device)
    sr = 16000
    step = 60 * sr
    for start in range(0, len(wave), step):
        if check_cancelled:
            check_cancelled()
        end = min(start + step, len(wave))
        left = max(0, start - 8 * sr)
        maps, _ = model.run(wave[left:end + 8 * sr])
        notes = model.notes(maps)
        for pitch, t in zip(notes["pitch"], notes["onset"]):
            absolute = left / sr + float(t)
            if start / sr <= absolute < end / sr:
                yield int(pitch), absolute
