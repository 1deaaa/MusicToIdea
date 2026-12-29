"""本地打击乐推理，按模型分支保留鼓件与有调定音鼓的语义。"""

import json
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .cymbals import balance_cymbals, balance_kit_dynamics, refine_cymbals
from .schema import CanonicalNote, CanonicalTrack
from .tom_fills import refine_tom_fills

_KIT_HIT_MS = 100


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


def combine_kit(primary: list[CanonicalNote], candidates: list[CanonicalNote]) -> list[CanonicalNote]:
    """保留五类原有叠击，仅用独立检测到的底鼓补缺，避免同一击被多种鼓件重复渲染。"""
    result = list(primary)
    starts = sorted(n.start for n in primary)
    for note in candidates:
        if note.pitch not in (35, 36):
            continue
        nearest = bisect_left(starts, note.start - 0.06)
        if nearest == len(starts) or starts[nearest] > note.start + 0.06:
            result.append(note)
    return sorted(result, key=lambda n: (n.start, n.pitch))


def _restore_snare_hits(
    notes: list[CanonicalNote], candidates: list[CanonicalNote],
    kit: np.ndarray, drum: np.ndarray, keys: Sequence[int], fps: float,
) -> list[CanonicalNote]:
    """只在已有军鼓乐句内部，接回两个检测头同时确认的漏击。"""
    anchors = sorted(round(n.start * 1000) for n in notes if n.pitch in (38, 40))
    if len(anchors) < 4:
        return notes
    occupied = sorted(round(n.start * 1000) for n in notes)
    lanes = {key: i for i, key in enumerate(keys) if key in (38, 40)}
    extra = []
    # 保持一个鼓音的长度，防止同一击的两个军鼓标签或相邻峰重复发声。
    last = -_KIT_HIT_MS
    # 候选按模型帧顺序解码。只在两次原有军鼓之间补击，避免沿新击打不断外推。
    for note in candidates:
        if note.pitch not in lanes:
            continue
        ms = round(note.start * 1000)
        j = bisect_left(anchors, ms)
        if not j or j == len(anchors) or ms - last < _KIT_HIT_MS:
            continue
        gaps = ms - anchors[j - 1], anchors[j] - ms
        if not _KIT_HIT_MS <= min(gaps) <= 250 or max(gaps) > 2000:
            continue
        # 避开已有的任何鼓件，尤其是通鼓过门和叠镲。
        i = bisect_left(occupied, ms - 60)
        if i < len(occupied) and occupied[i] <= ms + 60:
            continue
        frame, lane = round(note.start * fps), lanes[note.pitch]
        if kit[frame, lane] >= .75 and drum[frame, lane] >= .75:
            # 采用主轨的军鼓音色，稍收轻辅助模型的力度，避免抢掉相邻重音。
            extra.append(replace(note, pitch=38, velocity=max(1, round(.9 * note.velocity))))
            last = ms
    return sorted([*notes, *extra], key=lambda n: n.start) if extra else notes


def refine_hats(primary: list[CanonicalNote], candidates: list[CanonicalNote]) -> list[CanonicalNote]:
    """用细粒度鼓件恢复开镲、力度与漏击。同一击有多个踩镲标签时沿用原判。"""
    hats = (42, 44, 46)
    detected = sorted((n for n in candidates if n.pitch in hats), key=lambda n: n.start)
    if len(detected) < 8:
        return primary
    times = [n.start for n in detected]
    hat_times = sorted(n.start for n in primary if n.pitch in hats)
    existing = sorted(n.start for n in primary if n.pitch in (*hats, 49, 51, 53, 57, 59))
    result = list(primary)
    differences = {}
    for i, note in enumerate(primary):
        if note.pitch != 42:
            continue
        a = bisect_left(times, note.start - 0.035)
        b = bisect_left(times, note.start + 0.035)
        if b != a + 1 or detected[a].pitch == 44:
            continue
        hit = detected[a]
        if hit.pitch == 46:
            result[i] = CanonicalNote(46, note.start, note.end, note.velocity)
        # 底鼓、军鼓同击会污染整轨响度。仅在双向唯一匹配时偏重分鼓件力度。
        left = bisect_left(hat_times, hit.start - .035)
        right = bisect_left(hat_times, hit.start + .035)
        if right == left + 1 and hat_times[left] == note.start:
            differences[i] = hit.velocity - note.velocity
    # 两个模型的力度基准不同。只恢复强弱起伏，避免整组匹配音相对其余踩镲突然变轻。
    if len(differences) >= 8:
        bias = sum(differences.values()) / len(differences)
        for i, delta in differences.items():
            note = result[i]
            velocity = max(1, min(127, round(note.velocity + (delta - bias) * 2 / 3)))
            result[i] = CanonicalNote(note.pitch, note.start, note.end, velocity)
    for i, note in enumerate(detected):
        if (i and times[i]-times[i-1] < 0.06) or (i+1<len(times) and times[i+1]-times[i] < 0.06):
            continue
        j = bisect_left(existing, note.start - 0.06)
        if j == len(existing) or existing[j] > note.start + 0.06:
            result.append(note)
    return sorted(result, key=lambda n: (n.start, n.pitch))


def kit_coverage(primary: list[CanonicalNote], hits: list[tuple[bool, float, int, float]]) -> float:
    """按击打时刻衡量五类鼓组的覆盖程度，同一击的多个别名只投一票。"""
    starts = sorted(n.start for n in primary)
    total = matched = 0
    last = -1.0
    for t in sorted(t for _, t, _, _ in hits):
        if t - last <= 0.035:
            continue
        total += 1
        last = t
        i = bisect_left(starts, t - 0.05)
        if i < len(starts) and starts[i] <= t + 0.05:
            matched += 1
    return matched / total if total >= 8 else 0.0


def _soft_snare_velocity(times, velocity, band_db, total, probs, keys, fps):
    """只在录音与鼓组模型都支持轻击时，收回军鼓仍然偏重的力度。"""
    lanes = [i for i, key in enumerate(keys) if key in (38, 40)]
    scores, strengths = probs["kit"], probs["kit_vel"]
    if not lanes or not len(scores):
        return velocity
    # 在起音前后两帧取概率峰，必须用同一帧、同一鼓件的力度。
    frames = np.rint(np.asarray(times) * fps).astype(int)[:, None] + np.arange(-2, 3)
    frames = frames.clip(0, len(scores) - 1)
    peaks = scores[frames[:, :, None], lanes].reshape(len(times), -1)
    row, col = np.divmod(peaks.argmax(axis=1), len(lanes))
    model = strengths[frames[np.arange(len(times)), row], np.asarray(lanes)[col]] * 127
    if not np.isfinite(model).all():
        return velocity

    # 以本段偏强的击打为基准。军鼓频段和全频取较响的一项，保护叠击。
    levels = np.stack((band_db, 10 * np.log10(total + 1e-8), 40 * np.log10(velocity), model))
    band, full, midi, relative = levels - np.percentile(levels, 80, axis=1, keepdims=True)
    weak = (band < -6) & (peaks.max(axis=1) >= .25)
    gain = np.clip(np.maximum(band, full) - midi, -4, 0)
    # 模型的起伏比演奏窄。用它限制衰减幅度，避免仅凭频谱压轻正常重音。
    floor = np.percentile(velocity, 80) + 1.5 * relative
    target = np.maximum(floor, velocity * 10 ** (gain / 40))
    return np.where(weak, np.minimum(velocity, np.rint(target)), velocity).astype(int)


def _tame_bleed(notes: list[CanonicalNote], wave: np.ndarray, primary: list[CanonicalNote],
                *, kit_probs=None, keys=(), fps=0) -> list[CanonicalNote]:
    """联合识别的军鼓和闭镲按自身频段复核力度，保留独立模型补入的击打。"""
    # ADTOF 的力度取自全频 RMS，底鼓同击时会把轻击也推到重音。对齐原有
    # 44.1 kHz 的 -5 至 +45 ms 窗口，只比较同鼓件内部的相对变化。
    result = list(notes)
    sticks = {n.start for n in primary if n.pitch == 42}
    drums = sorted(n.start for n in notes if n.pitch in (35, 36, 38, 40, 47))
    window = np.hanning(2205)  # 50 毫秒，每个频点相隔 20 Hz
    for pitch, low, high in ((38, 700, 1500), (42, 8000, 16000)):
        indices = [i for i, n in enumerate(notes)
                   if n.pitch == pitch and (pitch != 42 or n.start in sticks)]
        if len(indices) < 8:
            continue
        levels = []
        for i in indices:
            start = round(notes[i].start * 44100) - 220
            samples = wave[max(0, start):start + len(window)]
            offset = max(0, -start)
            spectrum = np.fft.rfft(samples * window[offset:offset + len(samples)], n=len(window))
            power = np.abs(spectrum) ** 2
            levels.append((power[low // 20:high // 20].sum(), power.sum()))
        band, total = np.asarray(levels).T
        # 低带宽录音可能整个缺失镲片高频，不用底噪推测力度。
        if not np.isfinite(total).all() or np.median(band) <= max(1e-4, np.median(total) * 3e-5):
            continue
        db = 10 * np.log10(band + 1e-8)
        velocity = np.array([notes[i].velocity for i in indices])
        # 每 dB 对应 3.5 档相对力度。只回收超出部分的七成，每击最多减 14 档。
        excess = (velocity - velocity.mean()) - 3.5 * (db - db.mean())
        cuts = np.rint(.7 * np.clip(excess, 0, 20)).astype(int)
        adjusted = np.maximum(1, velocity - cuts)
        if pitch == 38 and kit_probs is not None:
            times = [notes[i].start for i in indices]
            adjusted = _soft_snare_velocity(times, adjusted, db, total, kit_probs, keys, fps)
        for i, value in zip(indices, adjusted):
            if value == notes[i].velocity:
                continue
            note = notes[i]
            if pitch == 42:
                j = bisect_left(drums, note.start - .04)
                if j == len(drums) or drums[j] > note.start + .04:
                    continue
            result[i] = replace(note, velocity=int(value))
    return result


def detect_percussion(
    wave: np.ndarray, weights: Path, log: Callable | None = None, *,
    kit_detector: Callable[[np.ndarray], CanonicalTrack] | None = None,
) -> list[CanonicalTrack]:
    """读取项目权重，不调用在线模型加载接口。长录音用重叠上下文限制注意力内存。"""
    from dettato.drums import DrumTranscriber
    from dettato.drums.features import SR, features
    from dettato.drums.infer import FPS, KEYS
    from safetensors.torch import load_file

    kit = CanonicalTrack("Drums (Dettato)", is_drum=True, role="drums", source_engine="dettato")
    tuned = CanonicalTrack("Timpani", program=47, role="drums", source_engine="dettato")
    if len(wave) < SR // 10 or np.max(np.abs(wave)) < 1e-5:
        return [kit]
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    cfg = json.loads(weights.with_name("config.json").read_text(encoding="utf-8"))
    model = DrumTranscriber(cfg, load_file(str(weights)), device)
    step = SR * 300
    kit_indices = []
    for start in range(0, len(wave), step):
        end = min(start + step, len(wave))
        left = max(0, start - SR * 4)
        segment = wave[left:end + SR * 4]
        if np.max(np.abs(segment)) < 1e-5:
            continue
        probs = model.probabilities(features(segment).astype(np.float32))
        hits = list(decode_hits(model, probs))
        primary = kit_detector(segment).notes if kit_detector is not None else []
        # 乐器路由会把轻打的鼓组误判为管弦乐。独立鼓组模型能解释多数起音时，
        # 采用其鼓件，避免踏板镲、闭镲、开镲等别名在同一击反复叠加。
        covered = kit_coverage(primary, hits) >= 0.65
        kit_route = probs["router"] < model.th_router
        use_kit = kit_detector is not None and (covered or kit_route)
        if log:
            route = "架子鼓联合识别" if use_kit else "Dettato"
            log(f"    [打击乐] {device} · {start / SR:.0f} 秒起，管弦分数 {probs['router']:.3f} · {route}")
        segment_kit = []
        for pitched, t, key, strength in hits:
            velocity = max(1, min(127, round(127 * strength)))
            if pitched:
                if use_kit:
                    continue
                absolute = t + left / SR
                if start / SR <= absolute < end / SR:
                    tuned.notes.append(CanonicalNote(key, absolute, absolute + 0.1, velocity))
            else:
                segment_kit.append(CanonicalNote(key, t, t + _KIT_HIT_MS / 1000, velocity))
        if use_kit:
            refined = refine_cymbals(primary, segment, probs["kit"], probs["drum"], KEYS, FPS)
            if log:
                moved = sum(a.pitch != b.pitch for a, b in zip(primary, refined))
                if moved:
                    log(f"    [打击乐] 将 {moved} 次连续击打细分为叮叮镲、踩镲或铃鼓")
            if kit_route:
                refined = balance_cymbals(refined, segment_kit)
                refined = refine_hats(refined, segment_kit)
            balanced = _tame_bleed(refined, segment, primary, kit_probs=probs if kit_route else None,
                                   keys=KEYS, fps=FPS)
            balanced = refine_tom_fills(balanced, segment, probs["kit"], probs["drum"], KEYS, FPS)
            candidates = segment_kit
            segment_kit = balanced if covered else combine_kit(balanced, candidates)
            if len(refined) > len(primary):
                from .hat_review import review

                segment_kit = review(segment_kit, primary, segment, probs["kit"], probs["drum"], KEYS, FPS)
            if kit_route:
                segment_kit = _restore_snare_hits(
                    segment_kit, candidates, probs["kit"], probs["drum"], KEYS, FPS
                )
            kit.name = "Drums (ADTOF + Dettato)"
            kit.source_engine = "adtof+dettato"
        for n in segment_kit:
            if start / SR <= n.start + left / SR < end / SR:
                if use_kit:
                    kit_indices.append(len(kit.notes))
                kit.notes.append(CanonicalNote(n.pitch, n.start + left / SR, n.end + left / SR, n.velocity))
    if kit_indices:
        kit.notes = balance_kit_dynamics(kit.notes, wave, kit_indices)
    return [tr for tr in (kit, tuned) if tr.notes] or [kit]
