"""SubRoformer Base 人声分离，按官方窗口重叠相加，只保留需要的输出。"""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from scipy.signal import get_window

from core.cuda_policy import cuda_precision, cuda_ready, lower_precision_mode, precision_failure
from core.midi_pipeline import load_audio_resampled


class SubRoformerWriteError(OSError):
    """分离音轨写入失败（路径长度、磁盘空间或目录权限问题），不应触发模型回退重跑。"""


class _NonfinitePrediction(ValueError):
    """允许关闭混合精度后重新推理。"""


def _vocals(model, audio, overlap, device, dtype, check, log):
    size = 96000
    hop = size // overlap
    frames = len(audio)
    count = 1 + (max(0, frames - size) + hop - 1) // hop
    window = get_window("hamming", size).astype(np.float32)
    weights = np.zeros(frames, dtype=np.float32)
    result = np.zeros_like(audio)
    batch = np.zeros((1, 2, size), dtype=np.float32)
    with torch.inference_mode():
        for i in range(count):
            check()
            start = i * hop
            stop = min(frames, start + size)
            length = stop - start
            batch[0, :, :length] = audio[start:stop].T
            batch[0, :, length:] = 0
            with torch.autocast(device, dtype=dtype) if dtype else nullcontext():
                vocals = model(torch.as_tensor(batch, device=device))[0, 0]
            block = vocals.float().cpu().numpy()[:, :length].T
            if not np.isfinite(block).all():
                raise _NonfinitePrediction("人声预测出现非有限采样值")
            result[start:stop] += block * window[:length, None]
            weights[start:stop] += window[:length]
            if i % 20 == 0 or i + 1 == count:
                log(f"    [SubRoformer] {i + 1}/{count}")
    result /= weights[:, None]
    return result


def separate(input_file, base_dir, weights, directory, names, overlap, autocast, check, log):
    """输出 44.1 kHz 无损中间轨，伴奏在同一时间轴上由原曲减人声得到。"""
    from safetensors.torch import load_file

    from core.model_catalog import MODEL_SPECS
    from core.vendor.subroformer.model import SBRoformer

    check()
    spec = MODEL_SPECS["subroformer_base"]
    with Path(weights).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec.sha256:
            raise ValueError("SubRoformer 权重校验失败，请重新下载")
    config = json.loads(spec.companion_files[0][3])
    if not isinstance(overlap, int) or not 1 <= overlap <= 32:
        raise ValueError("重叠倍数超出范围")
    device = "cuda" if cuda_ready() else "cpu"
    precision = cuda_precision() if device == "cuda" and autocast else "FP32"
    model = SBRoformer(**config)
    model.load_state_dict(load_file(str(weights)), strict=True)
    model.to(device).eval()
    mix = load_audio_resampled(input_file, target_sr=44100, mono=False, base_dir=base_dir)
    if not len(mix) or mix.shape[1] not in (1, 2):
        raise ValueError("需要非空的单声道或立体声录音")
    if mix.shape[1] == 1:
        mix = np.repeat(mix, 2, axis=1)
    audio = soxr.resample(mix, 44100, 48000)
    while True:
        dtype = {"BF16": torch.bfloat16, "FP16": torch.float16}.get(precision)
        log(f"    启动模型：SubRoformer Base · {device} · {precision}")
        try:
            pred = _vocals(model, audio, overlap, device, dtype, check, log)
            break
        except (_NonfinitePrediction, RuntimeError) as exc:
            if dtype is None or (isinstance(exc, RuntimeError) and not precision_failure(exc)):
                raise
            precision = lower_precision_mode(precision)
            log(f"    [SubRoformer] {exc}，改用 CUDA {precision} 重试。")
    vocals = soxr.resample(pred, 48000, 44100)[: len(mix)]
    if len(vocals) != len(mix):
        raise ValueError("重采样后人声与原声长度不一致")
    directory.mkdir(exist_ok=True, parents=True)
    outputs = {}
    for role, samples in (("vocals", vocals), ("other", mix - vocals)):
        path = directory / (names[role] + ".wav")
        try:
            sf.write(path, samples, 44100, subtype="FLOAT")
        except Exception as exc:
            raise SubRoformerWriteError(
                f"写入人声分离音轨失败（可能为路径超过 Windows 长度限制、磁盘空间不足或目录无权限）：{path} ({exc})"
            ) from exc
        outputs[names[role]] = path
    return outputs
