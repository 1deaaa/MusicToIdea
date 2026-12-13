"""按原始录音时间轴提取独立的有调起音候选。"""

import json
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import numpy as np
import torch

from .schema import CanonicalNote


class Candidate(NamedTuple):
    """检测器保留的起音、音尾与置信度，时间单位为秒。"""

    pitch: int
    start: float
    end: float
    confidence: float


def load_detector(weights: Path):
    """检测器由单次转谱任务持有，跨声道共享，任务结束后即可释放。"""
    from dettato.transcriber import Transcriber
    from dettato.transcriber.model import LaneNet
    from safetensors.torch import load_file

    cfg = json.loads(weights.with_name("config.json").read_text(encoding="utf-8"))
    network = LaneNet(**cfg["model"])
    network.load_state_dict(load_file(str(weights)))
    device = (
        "cuda"
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else "cpu"
    )
    return Transcriber(network, cfg["thresholds"], device)


def detect_candidates(
    wave: np.ndarray,
    weights: Path,
    check_cancelled: Callable[[], None] | None = None,
    *,
    detector=None,
    observe=None,
) -> Iterator[Candidate]:
    """以重叠窗做局部复核，分段核心区互斥，不重复计入接缝音符。"""
    if not wave.size or np.max(np.abs(wave)) < 1e-5:
        return
    model = detector() if detector is not None else load_detector(weights)
    sr = 16000
    step = 60 * sr
    for start in range(0, len(wave), step):
        if check_cancelled:
            check_cancelled()
        end = min(start + step, len(wave))
        left = max(0, start - 8 * sr)
        maps, _ = model.run(wave[left : end + 8 * sr])
        if observe is not None:
            observe(maps, model.hop, left / sr, start / sr, end / sr, len(wave) / sr)
        notes = model.notes(maps)
        for pitch, t, end_time, confidence in zip(
            notes["pitch"], notes["onset"], notes["offset"], notes["conf"]
        ):
            absolute = left / sr + float(t)
            if start / sr <= absolute < end / sr:
                stop = min(len(wave) / sr, left / sr + float(end_time))
                yield Candidate(
                    int(pitch), absolute, max(absolute + 0.025, stop), float(confidence)
                )


def detect_notes(
    wave: np.ndarray,
    weights: Path,
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[CanonicalNote]:
    """合唱复核沿用标准音符格式。"""
    for note in detect_candidates(wave, weights, check_cancelled):
        yield CanonicalNote(note.pitch, note.start, note.end)
