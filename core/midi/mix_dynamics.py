"""自动合谱的整体力度与独唱长音收尾。"""

import logging
from dataclasses import replace
from pathlib import Path
from typing import Mapping

import numpy as np

from .schema import CanonicalCC, CanonicalTrack

_FPS = 50
_CONTEXT_SECONDS = .2
_MAIN_DRUMS = (35, 36, 38, 40)
# 三套音源回放中，等力度的低音和主鼓击通常比其他声部响。
# 这里只估计它们在合奏中占用的功率，不直接放大这些音符。
_FAMILY_POWER = {0: 1.5, 4: 4.0}


def _recording_power(path: Path, *, stereo=False) -> np.ndarray | None:
    """按声道分别平方，防止反相抵消。分块读取，不再保留一份整曲波形。"""
    import soundfile as sf

    try:
        with sf.SoundFile(path) as source:
            if stereo and source.channels != 2:
                return None
            if source.samplerate % _FPS or len(source) < source.samplerate * 10:
                return None
            hop = source.samplerate // _FPS
            blocks = []
            for block in source.blocks(
                blocksize=hop * 500, dtype="float32", always_2d=True
            ):
                size = len(block) // hop * hop
                if size:
                    frames = block[:size].reshape(-1, hop, source.channels)
                    blocks.append((frames * frames).mean(axis=1 if stereo else (1, 2)))
            return np.concatenate(blocks) if blocks else None
    except (OSError, sf.LibsndfileError) as exc:
        logging.getLogger(__name__).warning(
            "无法读取合奏参考 %s，跳过对应校准：%s", path, exc
        )
        return None


def _score_power(tracks, frames):
    """用发音密度与自然衰减估计合奏功率，不依赖用户当前选用的音源。"""
    power = np.zeros(frames)
    for track in tracks:
        family = track.program // 8
        weight = 1.0 if track.is_drum else _FAMILY_POWER.get(family, 1.0)
        # 合谱已用 CC7 平衡主唱和鼓组。通道音量对幅度近似平方，对功率是四次方。
        # 动态音量不能用一个常数代表，沿用原估计并保留演奏曲线。
        volume = [c for c in track.control_changes if c.number == 7]
        gain = (volume[0].value / 100) ** 4 if len(volume) == 1 and volume[0].time == 0 else 1.
        if track.is_drum:
            decay = 0.07
        else:
            decay = 0.5 if family in (0, 1, 3, 4) else 4.0
        for note in track.notes:
            start = int(note.start * _FPS)
            if not 0 <= start < frames:
                continue
            stop = max(start + 2, int(note.end * _FPS))
            span = power[start : stop + 15]
            age = np.arange(len(span))
            release = np.maximum(0, age - (stop - start)) / 4
            scale = 6.0 if track.is_drum and note.pitch in _MAIN_DRUMS else weight
            span += gain * scale * (note.velocity / 100) ** 4 * np.exp(-age / (_FPS * decay) - release)
    return power


def _relative_gains(audio, score):
    """分别给出长音和短音的力度倍率。录音与谱面不一致时放弃校准。"""
    from scipy.ndimage import gaussian_filter1d

    # 80 ms 平滑会覆盖快琶音和鼓的瞬态。只比较两侧都确实发声的位置。
    smooth = gaussian_filter1d(np.stack((audio, score)), 4, axis=1)
    reference, estimate = 10 * np.log10(1e-10 + np.maximum(0, smooth))
    active = (reference > reference.max() - 30) & (estimate > estimate.max() - 36)
    if active.sum() < 100:
        return None
    # 缺轨或原声与谱面错位时，相同时间点的响度差不能解释为力度问题。
    a, b = reference[active], estimate[active]
    if min(a.std(), b.std()) < 0.5 or np.corrcoef(a, b)[0, 1] < 0.35:
        return None
    diff = reference - estimate
    residual = np.where(active, diff - np.median(diff[active]), 0)
    # 短音额外参考邻近约 200 ms 的持续强弱，避免只看瞬时峰值。
    # 长音保留原力度估算，换音头的局部差异不应影响整段持续演奏。
    residual = residual.clip(-10, 10)
    local = .45 * gaussian_filter1d(residual, 1.5)
    context = .35 * gaussian_filter1d(residual, _CONTEXT_SECONDS * _FPS)
    correction = np.clip(np.stack((local, local + context)), -3.6, 3.6)
    correction[:, ~active] = 0
    return 10 ** (correction / 40)


def _quiet_phrase_gain(audio, score, gain):
    """用较长时间的平均功率核对弱奏，避免只因个别强拍降低整句力度。"""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    # 短时修正后仍高于原曲，才有必要处理。独立对齐整曲的主要响度区间。
    power = np.stack((audio, score * gain**4))
    levels = 10 * np.log10(gaussian_filter1d(power, 35, axis=1) + 1e-10)
    reference, estimate = levels - levels.max(axis=1, keepdims=True)
    body = (reference > -15) & (estimate > -22)
    if body.sum() < 6 * _FPS:
        return np.ones_like(gain)
    excess = estimate - reference
    excess -= np.median(excess[body])
    loss = np.clip(np.minimum(excess - 1, -reference - 5), 0, 6)
    loss[(reference < -30) | (estimate < -32)] = 0
    sustained = minimum_filter1d(loss, _FPS + 1)
    return 10 ** (-gaussian_filter1d(sustained, 10) / 40)


def _balance_bass_level(tracks, audio, stems):
    """仅在贝斯相对鼓组和整曲都持续偏弱时，补偿专轨的起始通道音量。"""
    if not stems or not {"bass", "drums"} <= stems.keys():
        return tracks
    active = [t for t in tracks if t.notes and not t.default_muted]
    parts = [t for t in active if t.role == "bass"]
    if len(parts) != 1:
        return tracks
    bass = parts[0]
    if (bass.is_drum or bass.program != 33 or bass.pitch_bends or bass.control_changes
            or sum(n.pitch < 45 for n in bass.notes) < 64):
        return tracks

    window = 2 * _FPS
    frames = len(audio) // window * window
    if frames < 16 * window:
        return tracks
    bass_audio = _recording_power(stems["bass"])
    drums_audio = _recording_power(stems["drums"])
    for power in (bass_audio, drums_audio):
        if (power is None or abs(len(power) - len(audio)) > _FPS
                or len(power) < frames or not np.isfinite(power).all() or power.max() < 1e-7):
            return tracks

    def levels(power):
        return 10 * np.log10(power[:frames].reshape(-1, window).mean(axis=1) + 1e-12)

    source = np.stack([levels(x) for x in (bass_audio, drums_audio, audio)])
    # 补音和其他轨上的低音也算入已发出的贝斯，避免给同度齐奏重复增益。
    low = _score_power([t for t in active if not t.is_drum and t.program // 8 == 4], frames)
    kit = _score_power([t for t in active if t.is_drum], frames)
    rest = _score_power([t for t in active if not t.is_drum and t.program // 8 != 4], frames)
    estimate = np.stack([levels(low), levels(kit), levels(low + kit + rest)])
    # 排除休止与漏轨。先逐窗比较两个相对电平，再要求至少四分之三的窗口同时成立。
    audible = np.all((source > source.max(axis=1, keepdims=True) - 20)
                     & (estimate > estimate.max(axis=1, keepdims=True) - 20), axis=0)
    if audible.sum() < 16:
        return tracks
    delta = source[:, audible] - estimate[:, audible]
    deficit = np.percentile(delta[0] - np.maximum(delta[1], delta[2]), 25)
    if deficit < 2:
        return tracks
    volume = round(100 * 10 ** (min(2.5, deficit) / 40))
    fixed = replace(bass, control_changes=[CanonicalCC(7, volume, 0.)])
    return [fixed if t is bass else t for t in tracks]


def balance_mix_dynamics(
    tracks: list[CanonicalTrack], path: Path, *, stems: Mapping[str, Path] | None = None
) -> list[CanonicalTrack]:
    """仅在新生成、有持续鼓组的多轨总谱上校正。保留分轨及原有表情事件。"""
    active = [t for t in tracks if t.notes and not t.default_muted]
    if sum(not t.is_drum for t in active) < 2 or not any(
        t.is_drum and len(t.notes) >= 64 for t in active
    ):
        return tracks
    audio = _recording_power(path)
    if audio is None or not np.isfinite(audio).all() or audio.max() < 1e-10:
        return tracks
    score = _score_power(active, len(audio))
    gains = _relative_gains(audio, score)
    if gains is None:
        return tracks
    sustained, brief = gains
    held_phrase = _quiet_phrase_gain(audio, score, sustained)
    brief_phrase = _quiet_phrase_gain(audio, score, brief)

    def adjusted_velocity(note, frame):
        stop = max(frame + 1, int(note.end * _FPS))

        def scaled(local, phrase):
            # 若后半段已偏弱，不能按起音整段压低。
            scale = local * phrase[frame:stop].max()
            return min(127, max(1, round(note.velocity * scale)))

        # 短音按实际发声区间取平均。长音沿用起音力度，避免受后续重拍牵动。
        # 中间按时值过渡，避免相邻音只差一个时间格就突然换力度。
        windows = (note.end - note.start) / (2 * _CONTEXT_SECONDS)
        if windows >= 2:
            return scaled(sustained[frame], held_phrase)
        brief_velocity = scaled(brief[frame:stop].mean(), brief_phrase)
        if windows <= 1:
            return brief_velocity
        held = scaled(sustained[frame], held_phrase)
        return round(held + (brief_velocity - held) * (2 - windows))

    def adjust(track):
        if (
            not track.notes
            or track.default_muted
            or track.pitch_bends
            or any(cc.number in (7, 11) and cc.time > 0 for cc in track.control_changes)
        ):
            return track
        if not track.is_drum and track.program // 8 == 4:
            return track
        notes = []
        for note in track.notes:
            frame = int(note.start * _FPS)
            velocity = note.velocity
            if 0 <= frame < len(audio) and (
                not track.is_drum or note.pitch in _MAIN_DRUMS
            ):
                velocity = adjusted_velocity(note, frame)
            notes.append(
                note if velocity == note.velocity else replace(note, velocity=velocity)
            )
        return replace(track, notes=notes)

    balanced = _balance_bass_level([adjust(t) for t in tracks], audio, stems)
    return _fade_ending(balanced, audio, score)


def _fade_ending(tracks, audio, score):
    """仅收束拖到曲尾的持续声部。保留原时值、自然衰减的键盘和用户表情。"""
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d

    ends = [
        max((n.end for n in t.notes), default=0) if not t.default_muted else 0
        for t in tracks
    ]
    last = max(ends, default=0)
    stop = int(last * _FPS)
    if stop > len(audio) or stop < 10 * _FPS:
        return tracks
    start = stop - 10 * _FPS
    reference, estimate = 10 * np.log10(
        uniform_filter1d(np.stack((audio, score)), _FPS // 5, axis=1) + 1e-10
    )
    reference -= reference.max()
    aligned = (reference > -15) & (estimate > -30)
    if aligned.sum() < 5 * _FPS:
        return tracks
    estimate -= np.median((estimate - reference)[aligned])
    # 按后续最响的位置判断是否真正收尾，避免把最后一拍之前的休止当成淡出。
    tail = np.maximum.accumulate(reference[start:][::-1])[::-1][:stop - start]
    excess = gaussian_filter1d(np.clip(estimate[start:stop] - tail - 3, 0, 20), 4)
    excess = np.minimum(excess, np.clip(-tail - 16, 0, 20))
    if np.count_nonzero(excess >= 6) < 18:
        return tracks
    # 录音仍有余响时只压低部分差额。若最后一个音结束前已接近静音，
    # 可在曲尾确认的衰减范围内跟完整个渐弱过程，避免持续音突然截断。
    silence = np.clip(-tail - 39, 0, 46)
    correction = np.maximum(0.65 * excess, np.minimum(excess, silence[-1]))
    loss = np.maximum(correction, silence)
    loss = gaussian_filter1d(np.maximum.accumulate(loss), 4)
    controls = [(0, 127)]
    for i in range(0, len(loss), 2):
        value = round(127 * 10 ** (-loss[i] / 40))
        if value < controls[-1][1]:
            controls.append(((start + i) / _FPS, value))

    def fade(track, end):
        if (
            end <= start / _FPS
            or track.is_drum
            or track.program < 24
            or track.role == "vocals"
            or track.pitch_bends
            or any(
                c.number == 11 or (c.number == 7 and c.time > 0)
                for c in track.control_changes
            )
        ):
            return track
        # 以每个声部和淡出曲线的实际交集为准，最后一个琴键可能比铺底晚松开数秒。
        curve = [CanonicalCC(11, v, t) for t, v in controls if t <= end]
        if len(curve) < 2:
            return track
        return replace(track, control_changes=sorted(
            [*track.control_changes, *curve], key=lambda c: c.time
        ))

    return [fade(t, end) for t, end in zip(tracks, ends)]


def _vocal_dip(power, left):
    """长音中间收轻又唱响。两侧都要有强声，松键前恢复表情。"""
    from scipy.ndimage import gaussian_filter1d

    # 在单音内部平滑，避免把紧接着的下一音误当成当前长音的回升。
    body = 10 * np.log10(gaussian_filter1d(power, .04 * _FPS) + 1e-10)
    depth = np.minimum(
        np.maximum.accumulate(body), np.maximum.accumulate(body[::-1])[::-1]
    ) - body
    # 跳过起音和尾部，至少连续 80 ms 低于两侧 5 dB，避免跟随短促颤动。
    quiet = depth[5:-4] >= 5
    if not np.any(quiet[:-3] & quiet[1:-2] & quiet[2:-1] & quiet[3:]):
        return []
    reduction = np.clip(.7 * (depth - 1), 0, 8)
    controls = []
    last = 127
    # 采样器会平滑通道表情，给它至少 80 ms 复位，保护无缝连唱的下一音。
    reset = len(body) - 5
    for i in range(3, reset + 1):
        target = round(127 * 10 ** (-reduction[i] / 40))
        # 每帧限制变化量，并留出足够的帧数回到 127，避免下一个音继承衰减。
        floor = 127 - 8 * (reset - i)
        value = max(floor, last - 8, min(last + 8, target))
        if abs(value - last) >= 2 or (value != last and value in (floor, 127)):
            controls.append(CanonicalCC(11, value, (left + i) / _FPS))
            last = value
    return controls


def shape_vocal_releases(
    tracks: list[CanonicalTrack], path: Path
) -> list[CanonicalTrack]:
    """按人声分轨为长音写入 CC11，先保留句尾渐弱，再复核音内强弱。"""
    from scipy.ndimage import gaussian_filter1d

    voices = [
        t for t in tracks
        if t.role == "vocals" and t.notes and not t.is_drum and not t.default_muted
    ]
    if len(voices) != 1:
        return tracks
    voice = voices[0]
    # 允许合谱阶段写入的起始通道音量，保护已有演奏控制。
    if voice.pitch_bends or any(
        c.number != 7 or c.time != 0 for c in voice.control_changes
    ):
        return tracks
    power = _recording_power(path)
    if power is None or not np.isfinite(power).all() or power.max() < 1e-10:
        return tracks
    level = 10 * np.log10(gaussian_filter1d(power, 0.04 * _FPS) + 1e-10)
    floor = level.max() - 25
    notes = sorted(voice.notes, key=lambda n: n.start)
    controls = []
    end = 0.0
    for i, note in enumerate(notes):
        previous_end, end = end, max(end, note.end)
        # CC11 作用于整个通道，重叠和声不能单独塑形。
        if note.start < previous_end or note.end - note.start < 0.45:
            continue
        gap = notes[i + 1].start - note.end if i + 1 < len(notes) else float("inf")
        if gap < 0:
            continue
        left, right = round(note.start * _FPS), round(note.end * _FPS)
        if right >= len(level):
            continue
        body = level[left:right]
        onset = np.percentile(body[2:9], 70)
        if onset < floor:
            continue
        if gap < .12 or onset - np.median(body[-6:]) < 5:
            controls.extend(_vocal_dip(power[left:right], left))
            continue
        # 后面还会回升的低谷不跟随，避免把颤音变成音量抖动。
        envelope = np.maximum.accumulate(body[::-1])[::-1]
        last = 127
        for frame in range(6, len(body), 2):
            db = np.clip(0.65 * (envelope[frame] - onset), -10, 0)
            value = max(last - 12, round(127 * 10 ** (db / 40)))
            if last - value >= 3:
                controls.append(CanonicalCC(11, value, (left + frame) / _FPS))
                last = value
        if last != 127:
            # 音源在松键后仍有余响。按分贝匀速复位，防止尾响突然变大。
            steps = min(127 - last, int(min(0.36, gap - 0.005) * _FPS))
            for step in range(1, steps + 1):
                value = round(last * (127 / last) ** (step / steps))
                controls.append(CanonicalCC(11, value, note.end + step / _FPS))
    if not controls:
        return tracks
    revised = replace(voice, control_changes=voice.control_changes + controls)
    return [revised if t is voice else t for t in tracks]
