"""本地打击乐推理，按模型分支保留鼓件与有调定音鼓的语义。"""

import json
from bisect import bisect_left
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .cymbals import balance_cymbals, refine_cymbals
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
        use_kit = kit_detector is not None and (covered or probs["router"] < model.th_router)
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
                segment_kit.append(CanonicalNote(key, t, t + 0.1, velocity))
        if use_kit:
            refined = refine_cymbals(primary, segment, probs["kit"], probs["drum"], KEYS, FPS)
            if log:
                moved = sum(a.pitch != b.pitch for a, b in zip(primary, refined))
                if moved:
                    log(f"    [打击乐] 将 {moved} 次连续击打细分为叮叮镲、踩镲或铃鼓")
            if probs["router"] < model.th_router:
                refined = balance_cymbals(refined, segment_kit)
                primary = refine_hats(refined, segment_kit)
            else:
                primary = refined
            segment_kit = primary if covered else combine_kit(primary, segment_kit)
            kit.name = "Drums (ADTOF + Dettato)"
            kit.source_engine = "adtof+dettato"
        for n in segment_kit:
            if start / SR <= n.start + left / SR < end / SR:
                kit.notes.append(CanonicalNote(n.pitch, n.start + left / SR, n.end + left / SR, n.velocity))
    return [tr for tr in (kit, tuned) if tr.notes] or [kit]
