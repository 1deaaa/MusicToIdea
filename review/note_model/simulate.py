"""按曲种子生成含齐奏、八度叠奏和串音的短句。训练用，不参与产品转谱。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

RATE = 16000
# 乐器族顺序与 evidence.FAMILIES 一致。最后一组只作干扰声。
PATCHES = (
    (
        (40, 55, 90),
        (41, 48, 77),
        (42, 36, 70),
        (43, 29, 58),
        (48, 42, 86),
        (49, 44, 80),
    ),
    ((56, 54, 78), (57, 40, 68), (58, 30, 53), (60, 43, 72), (61, 42, 76)),
    ((68, 59, 84), (69, 53, 76), (70, 35, 65), (71, 51, 82), (73, 60, 89)),
    ((0, 29, 86), (1, 40, 80), (2, 38, 80)),
    (
        (24, 42, 76),
        (46, 42, 84),
        (89, 41, 76),
        (11, 53, 86),
        (33, 30, 54),
        (19, 44, 80),
    ),
)


def phrases(rng):
    beat = rng.uniform(0.32, 0.76)
    root = rng.integers(0, 12) + 48
    scale = rng.choice([[0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10]])
    chords = rng.choice([0, 3, 4, 5, 1], 16)

    def pitch(k):
        return root + scale[k % 7] + 12 * (k // 7)

    lines = []
    for _ in range(rng.integers(3, 10)):
        family = rng.choice(5, p=[0.29, 0.21, 0.21, 0.15, 0.14])
        program, lo, hi = PATCHES[family][rng.integers(len(PATCHES[family]))]
        if lines and rng.random() < 0.27:
            line = lines[rng.integers(len(lines))][2]
        else:
            line = []
            unit = rng.choice([0.5, 1, 1, 2, 4])
            step = 0
            degree = rng.choice([0, 2, 4, 6])
            while step * beat < 15:
                duration = unit * rng.choice([1, 1, 1, 2, 0.5])
                if rng.random() > 0.15:
                    chord = chords[int(step // 4)]
                    for offset in (
                        [0, 2, 4] if family == 3 and rng.random() < 0.4 else [degree]
                    ):
                        k = chord + offset + rng.choice([0, 0, 0, 1, -1])
                        line.append((0.25 + step * beat, beat * duration, pitch(k)))
                step += duration
        lines.append((family, program, line))
        aim = rng.uniform(lo + 4, hi - 4)
        velocity = rng.integers(52, 112)
        events = []
        for start, length, p in line:
            p = int(p + 12 * round((aim - p) / 12))
            t = start + rng.normal(0, 0.017)
            end = t + max(0.075, length * rng.uniform(0.53, 1.03))
            events.append(
                (
                    round(t * RATE),
                    round(end * RATE),
                    p,
                    int(np.clip(velocity + rng.normal(0, 11), 32, 125)),
                )
            )
        yield int(family), int(program), events


def simulate(synth, bank, seed):
    rng = np.random.default_rng(seed)
    mix = np.zeros(20 * RATE, np.float32)
    stem = np.zeros_like(mix)
    labels = []
    for i, (family, program, notes) in enumerate(phrases(rng)):
        synth.program_select(i, bank, 0, program)
        events = []
        for a, b, p, v in notes:
            events.extend([(a, v, p), (b, 0, p)])
            labels.append((a / RATE, b / RATE, p, family))
        buf = []
        last = 0
        for t, v, p in sorted(events + [(len(mix), 0, -1)]):
            if t > last:
                buf.append(np.frombuffer(synth.generate(t - last), np.float32))
            if v:
                synth.noteon(i, p, v)
            elif p >= 0:
                synth.noteoff(i, p)
            last = t
        y = np.concatenate(buf).reshape(-1, 2).mean(1)[: len(mix)]
        y *= rng.uniform(0.35, 1) / max(1e-5, np.sqrt(np.mean(y * y)))
        mix += y
        stem += y * (1 if i == 0 or rng.random() < 0.25 else rng.uniform(0.005, 0.17))
    # 同一份时序，分别模拟混响、残留伴奏以及分离后低频衰减。
    ir = rng.normal(size=RATE) * np.exp(-np.arange(RATE) / rng.uniform(1000, 4500))
    ir *= rng.uniform(0.08, 0.7) / np.linalg.norm(ir)
    ir[:250] = 0
    ir[0] = 1
    mix = fftconvolve(mix, ir.astype(np.float32))[: len(mix)]
    if rng.random() < 0.65:
        stem = np.diff(stem, prepend=0)
    return {
        "audio": np.float32(mix / np.max(abs(mix))),
        "stem": np.float32(stem / np.max(abs(stem))),
        "labels": np.array(labels),
    }


if __name__ == "__main__":
    from tinysoundfont import Synth

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in range(args.start, args.start + args.count):
        synth = Synth(gain=-15, samplerate=RATE)
        bank = synth.sfload(str(args.font))
        np.savez(args.out / f"{seed:05d}.npz", **simulate(synth, bank, seed))
        del synth
        if seed % 10 == 0:
            print(seed, flush=True)
