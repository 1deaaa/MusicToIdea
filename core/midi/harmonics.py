"""基于局部频谱评估目标音高的声学支持。仅使用 16 kHz 单声道音频。"""

import numpy as np


def partials(wave, notes, delay=0.075):
    """测量音符的前三个谐波、邻近频带和宽带能量，按批限制内存。"""
    window = np.hanning(2048).astype(np.float32)
    offsets = np.arange(-1024, 1024)
    values = np.empty((len(notes), 7))
    for start in range(0, len(notes), 256):
        block = notes[start : start + 256]
        centers = np.array([round((n.start + delay) * 16000) for n in block])
        # 仅复制当前批次的分析窗。曲首、曲尾越界部分补零。
        indices = centers[:, None] + offsets
        valid = (indices >= 0) & (indices < len(wave))
        frames = np.zeros(indices.shape, dtype=wave.dtype)
        frames[valid] = wave[indices[valid]]
        spectrum = np.abs(np.fft.rfft(frames * window, axis=1))
        pitch = np.array([n.pitch for n in block])
        bins = 440 * 2 ** ((pitch - 69) / 12) * 2048 / 16000
        center = bins[:, None] * np.arange(1, 4)
        side = np.maximum(3, center * 0.06)

        def sample(freq):
            idx = np.rint(freq).astype(int).clip(0, 1024)
            return spectrum[np.arange(len(block))[:, None], idx]

        signal = np.maximum(
            sample(center), np.maximum(sample(center * 0.985), sample(center * 1.015))
        )
        background = 0.5 * (sample(center - side) + sample(center + side))
        values[start : start + len(block)] = np.column_stack(
            [signal, background, np.linalg.norm(spectrum, axis=1)]
        )
    return values
