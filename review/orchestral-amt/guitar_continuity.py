"""用相同音源回放吉他 A/B 分谱，计算各解码边界的音色变化相对原声的误差。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tinysoundfont import Synth

from core.midi.exporter import read_midi_score
from core.midi.guitar import _spectrum
from core.midi_pipeline import load_audio_resampled


def render(tracks, font, samples):
    synth = Synth(gain=-18, samplerate=16000)
    bank = synth.sfload(str(font))
    events = []
    for channel, track in enumerate(tracks):
        synth.program_select(channel, bank, 0, track.program)
        for note in track.notes:
            events.append((round(note.start * 16000), note.velocity, channel, note.pitch))
            events.append((round(note.end * 16000), 0, channel, note.pitch))
    result = np.zeros(samples, dtype=np.float32)
    pos = 0
    for when, velocity, channel, pitch in sorted(events + [(samples, 0, 0, -1)]):
        when = min(when, samples)
        if when > pos:
            buf = np.frombuffer(synth.generate(when - pos), np.float32)
            result[pos:when] = buf.reshape(-1, 2).mean(axis=1)
        if velocity:
            synth.noteon(channel, pitch, velocity)
        elif pitch >= 0:
            synth.noteoff(channel, pitch)
        pos = when
    return result


def distances(wave):
    values = []
    for i in range(80000, len(wave) - 32768, 80000):
        left, right = wave[i - 32768:i], wave[i:i + 32768]
        if min(np.std(left), np.std(right)) <= 1e-5:
            values.append(np.nan)
        else:
            values.append(.5 * np.abs(_spectrum(left) - _spectrum(right)).sum())
    return np.array(values)


def count_events(tracks):
    votes = defaultdict(Counter)
    ends = {}
    overlap = 0
    for track in tracks:
        for n in track.notes:
            votes[int((n.start + .025) // 5)][track.program] += 1
    for n in sorted((n for t in tracks for n in t.notes), key=lambda n: n.start):
        if ends.get(n.pitch, 0) > n.start + .05 and abs(n.start - round(n.start / 5) * 5) <= .4:
            overlap += 1
        ends[n.pitch] = n.end
    owner = {i: v.most_common(1)[0][0] for i, v in votes.items()}
    switches = sorted(i * 5 for i in owner if i-1 in owner and owner[i-1] != owner[i])
    return switches, overlap


def levels(wave):
    """按半秒统计回放响度，不依赖转谱端使用的拨弦能量近似。"""
    frames = wave[:len(wave) // 8000 * 8000].reshape(-1, 8000)
    return 20 * np.log10(np.std(frames, axis=1) + 1e-9)


def dynamics(source, audio):
    expected, actual = levels(source), levels(audio)
    mask = (actual > -75) & (expected > np.percentile(expected, 98) - 30)
    pairs = mask[1:] & mask[:-1]
    if not pairs.any() or not expected[mask].std() or not actual[mask].std():
        return None
    return {
        "相关系数": round(float(np.corrcoef(expected[mask], actual[mask])[0, 1]), 4),
        "相对响度误差标准差": round(float(np.std((actual - expected)[mask])), 4),
        "相邻响度变化平均绝对误差": round(float(np.mean(np.abs(np.diff(actual - expected)[pairs]))), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("midis", type=Path, nargs=2)
    parser.add_argument("--font", type=Path, default=Path("models/soundfonts/GeneralUser-GS.sf2"))
    args = parser.parse_args()
    wave = load_audio_resampled(args.audio, target_sr=16000)
    reference = distances(wave)
    scores = [read_midi_score(path)[0] for path in args.midis]
    renders = [render(ts, args.font, len(wave)) for ts in scores]
    curves = [distances(audio) for audio in renders]
    active = np.isfinite(reference + curves[0] + curves[1])
    if not active.any():
        raise ValueError("未找到三份音频共同发声的窗口边界")
    print("共同活跃边界", active.sum())
    for path, tracks, curve, audio in zip(args.midis, scores, curves, renders):
        switches, overlap = count_events(tracks)
        print(path.name, "切换时刻", switches, "边界同音重叠", overlap,
              "频谱变化平均绝对误差", np.abs(curve[active] - reference[active]).mean(),
              "力度对照", dynamics(wave, audio))


if __name__ == "__main__":
    main()
