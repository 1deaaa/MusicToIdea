"""小型双网络。部署侧评分仅需 NumPy，不反序列化 Python 对象。"""

import numpy as np

from .evidence import VERSION, hypotheses


def inputs(x, g):
    # 三种音高共用权重，未知八度由训练样本覆盖，避免模型直接背下候选来源。
    return x, np.column_stack((x[:, 0], g[:, :4], np.sqrt(g[:, 4:77]), g[:, 77:]))


def _forward(matrix, state, prefix):
    mean, std, w, b, v, c = [
        state[prefix + k] for k in ("mean", "std", "w", "b", "v", "c")
    ]
    z = np.clip((matrix - mean) / std, -5, 5)
    logits = np.maximum(0, z @ w + b) @ v + c
    return 1 / (1 + np.exp(-logits.clip(-30, 30)))


def predict(data, state):
    if data["version"] != VERSION or state["version"] != VERSION:
        raise ValueError("证据或权重版本不兼容")
    x, g = inputs(data["x"], data["g"])
    pitch = _forward(x, state, "pitch")
    if pitch.shape[-1] != 2:
        raise ValueError("请使用同时预测起奏与发声的模型")
    pitches = hypotheses(data["notes"])[:, :, 2]
    pitch[(pitches < 21) | (pitches > 108)] = 0
    return pitch[:, :, 0], pitch[:, :, 1], _forward(g, state, "family")


def octave_flags(notes, pitch, active):
    """仅标记原音证据弱、替代证据强且工程中没有同起音目标的候选。"""
    choices = np.argmax(pitch, axis=1)
    strong = (
        (pitch[:, 0] < 0.25)
        & (pitch.max(1) > 0.8)
        & (active[:, 0] < 0.25)
        & (active[np.arange(len(notes)), choices] > 0.8)
    )
    dest = hypotheses(notes)[np.arange(len(notes)), choices, 2]
    for i in np.where(strong)[0]:
        if np.any((abs(notes[:, 0] - notes[i, 0]) <= 0.1) & (notes[:, 2] == dest[i])):
            strong[i] = False
    return np.where(strong, choices, 0)
