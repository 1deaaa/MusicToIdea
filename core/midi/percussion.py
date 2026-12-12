"""本地打击乐推理，按模型分支保留鼓件与有调定音鼓的语义。"""

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .schema import CanonicalNote, CanonicalTrack


def decode_hits(model, probabilities: dict, offset: float = 0.0):
    """先分开两种键空间，避免同键定音鼓被当作通鼓或镲片。"""
    from dettato.drums.infer import FPS, TIMPANI_KEYS, peaks

    orchestral = probabilities["router"] >= model.th_router
    drum_input = probabilities
    if orchestral:
        drum_input = dict(probabilities, timpani=np.zeros_like(probabilities["timpani"]))
    times, keys, velocities, _ = model.decode(drum_input)
    for t, key, vel in zip(times, keys, velocities):
        yield False, float(t) + offset, int(key), float(vel)
    if orchestral:
        scores = probabilities["timpani"]
        frames, lanes = peaks(scores, model.th_timpani)
        for frame, lane in zip(frames, lanes):
            yield True, offset + float(frame) / FPS, TIMPANI_KEYS[lane], float(scores[frame, lane])


def detect_percussion(wave: np.ndarray, weights: Path, log: Callable | None = None) -> list[CanonicalTrack]:
    """读取项目权重，不调用在线模型加载接口。长录音用重叠上下文限制注意力内存。"""
    from dettato.drums import DrumTranscriber
    from dettato.drums.features import SR, features
    from safetensors.torch import load_file

    kit = CanonicalTrack("Drums (Dettato)", is_drum=True, role="drums", source_engine="dettato")
    tuned = CanonicalTrack("Timpani", program=47, role="drums", source_engine="dettato")
    if len(wave) < SR // 10 or np.max(np.abs(wave)) < 1e-5:
        return [kit]
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    cfg = json.loads(weights.with_name("config.json").read_text(encoding="utf-8"))
    model = DrumTranscriber(cfg, load_file(str(weights)), device)
    step = SR * 300
    for start in range(0, len(wave), step):
        end = min(start + step, len(wave))
        left = max(0, start - SR * 4)
        segment = wave[left:end + SR * 4]
        if np.max(np.abs(segment)) < 1e-5:
            continue
        probs = model.probabilities(features(segment).astype(np.float32))
        if log:
            log(f"    [Dettato] {device} · {start / SR:.0f} 秒起，管弦路由分数 {probs['router']:.3f}")
        for pitched, t, key, strength in decode_hits(model, probs, left / SR):
            if not start / SR <= t < end / SR:
                continue
            track = tuned if pitched else kit
            velocity = max(1, min(127, round(127 * strength)))
            track.notes.append(CanonicalNote(key, t, t + 0.1, velocity))
    return [tr for tr in (kit, tuned) if tr.notes] or [kit]
