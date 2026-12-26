"""用两个鼓件分支和局部音色对照，复核归类后剩余的重镲。"""

from dataclasses import replace

import numpy as np

from .cymbal_audio import _envelope, _profiles


_GROUPS = ((49, 52, 55, 57), (51, 53, 59), (42, 46), (44,), (54,), (35, 36), (38, 40))


def _weak_accent(x):
    crash, alt = x[:, :2].T
    return (crash < .03) & (alt < .14) & ((crash < .01) | (alt < .05))


def _possible_peer(x):
    return (x[:, 0] < .05) & (x[:, 1] < .15)


def eligible(x):
    """只复核无明显底鼓、衰减快、两路同意 Ride 且至少一路重镲证据很弱的击打。"""
    return (_weak_accent(x) & (x[:, 2] > .5) & (x[:, 3] > .7)
            & (x[:, 10:12].max(axis=1) < .5) & (x[:, 15] > 5))


def accepts_ride(scores):
    """类别顺序固定为重镲、Ride、踩镲、其他。训练评估和推理共用弃权条件。"""
    return (scores[:, 0] < .005) & (scores[:, 1] > .95)


def candidates(notes, wave, kit, drum, keys, fps, *, training=False):
    """按原始下标返回候选和 28 项特征。训练保留难例，推理先过滤再算频谱。"""
    for i, features, _, _ in _evidence(notes, wave, kit, drum, keys, fps, training=training):
        if training or eligible(features[None, :])[0]:
            yield i, features


def _evidence(notes, wave, kit, drum, keys, fps, *, training=False):
    indices = np.array([i for i, n in enumerate(notes) if n.pitch in (42, 44, 46, 49, 51)], dtype=int)
    lanes = {key: i for i, key in enumerate(keys)}
    length = min(len(kit), len(drum))
    if not length or not all(k in lanes for group in _GROUPS for k in group):
        return
    times = np.array([notes[i].start for i in indices])
    labels = np.array([notes[i].pitch for i in indices])
    frames = np.rint(times * fps).astype(int)
    pending = np.flatnonzero((labels == 49) & (frames >= 0) & (frames < length))
    if not len(pending):
        return
    windows = (frames[:, None] + np.arange(-2, 3)).clip(0, length - 1)
    scores = np.column_stack([
        head[windows[:, :, None], [lanes[k] for k in group]].max(axis=(1, 2))
        for group in _GROUPS for head in (kit, drum)
    ])
    before, peak, tail = np.array([_envelope(wave, t) for t in times[pending]]).T
    local = np.column_stack([scores[pending], peak - before, peak - tail])
    valid = np.isfinite(local).all(axis=1)
    if not training:
        valid &= _possible_peer(local)
    if not valid.any():
        return
    profiles = _profiles(wave, times)
    crash, alt, ride, other = scores[:, :4].T
    references = ((crash > .2) & (alt > .4), labels == 51, (ride > .65) & (other > .7))
    for row in np.flatnonzero(valid):
        i = pending[row]
        distance = abs(times - times[i])
        near = (distance < 6.) & (distance > .055)
        similarity = (profiles[near] * profiles[i]).sum(axis=2).min(axis=1)
        context = []
        for mask in references:
            values = similarity[mask[near]]
            # 三个最相似的起音与尾响取较低相似度，缺失的邻居用零补齐。
            top = np.sort(values)[-3:]
            context.extend([len(values) / max(1, len(similarity)), *([0.] * (3 - len(top))), *top])
        yield int(indices[i]), np.r_[local[row], context], profiles[i], tail[row]


def recurring_rides(x, probabilities, times, profiles, tails):
    """同曲音色互证。保留高频尾响突出的重击，不用改判结果递推。"""
    anchors = _possible_peer(x) & (probabilities[:, 0] < .04) & (probabilities[:, 1] > .7)
    maybe = _weak_accent(x) & (probabilities[:, 1] > .90) & (probabilities[:, 0] < .025) & (x[:, 15] > 4)
    result = np.zeros(len(x), dtype=bool)
    for i in np.flatnonzero(maybe):
        distance = abs(times - times[i])
        near = np.flatnonzero(anchors & (distance > .06) & (distance < 6.))
        if len(near) < 3:
            continue
        similarity = (profiles[near] * profiles[i]).sum(axis=2).min(axis=1)
        peers = near[similarity > .8]
        if len(peers) >= 3 and tails[i] <= np.median(tails[peers]):
            result[i] = True
    return result


def review(notes, wave, kit, drum, keys, fps):
    """多类逻辑回归只投票给 Ride，重镲分数仍高或证据不足时保留原判。"""
    rows = list(_evidence(notes, wave, kit, drum, keys, fps))
    if not rows:
        return notes
    from .ride_weights import WEIGHTS
    indices, x, profiles, tails = zip(*rows)
    x = np.asarray(x)
    weights = np.asarray(WEIGHTS)
    logits = x @ weights[:, :-1].T + weights[:, -1]
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    direct = eligible(x) & accepts_ride(probabilities)
    # 不让第一轮已转为 Ride 的音为邻击投票，避免同一串误判逐步扩散。
    pending = np.flatnonzero(~direct)
    times = np.array([notes[i].start for i in indices])
    selected = direct.copy()
    selected[pending] = recurring_rides(x[pending], probabilities[pending], times[pending],
                                        np.asarray(profiles)[pending], np.asarray(tails)[pending])
    result = list(notes)
    for row in np.flatnonzero(selected):
        i = indices[row]
        result[i] = replace(notes[i], pitch=51)
    return result
