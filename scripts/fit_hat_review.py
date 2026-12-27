"""从本机 GMD 演奏缓存拟合底鼓、军鼓同击时的闭镲补击判别器。"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from core.midi.cymbals import balance_cymbals
from core.midi.hat_review import candidates
from core.midi.percussion import combine_kit, refine_hats
from scripts.cymbal_gap import (
    FPS,
    KEYS,
    _read_cache,
    evaluation,
    long_folder,
    refine_cymbals,
    root,
)


def examples():
    folders = [root / d for d in ("dense", "hold", "blind", "gmd")] + [long_folder]
    seen = set()
    for folder in folders:
        for path in sorted(folder.glob("drummer*.pkl")):
            if path.stem in seen:
                raise ValueError(f"重复演奏 {path.stem}")
            seen.add(path.stem)
            truth, scores, primary, native, covered = _read_cache(
                path, folder == long_folder
            )
            if scores["router"] >= 0.5:
                continue
            audio, rate = sf.read(
                path.with_suffix(".wav"), dtype="float32", always_2d=True
            )
            if rate != 44100:
                raise ValueError(f"采样率不符 {path}")
            args = audio.mean(1), scores["kit"], scores["drum"], KEYS, FPS
            notes = refine_cymbals(primary, *args)
            notes = refine_hats(balance_cymbals(notes, native), native)
            if not covered:
                notes = combine_kit(notes, native)
            pairs = candidates(notes, primary, *args)
            if pairs is None:
                continue
            hats = [t for p, t in truth if p in evaluation.GROUPS["踩镲"]]
            for i, features in zip(*pairs):
                yield features, int(any(abs(notes[i].start - t) <= 0.05 for t in hats))


def fit():
    x, y = map(np.asarray, zip(*examples()))
    scaler = StandardScaler()
    model = LogisticRegression().fit(scaler.fit_transform(x), y)
    weights = model.coef_[0] / scaler.scale_
    print(f"补击 {len(y)}，其中匹配踩镲 {y.sum()}")
    return weights, model.intercept_[0] - scaler.mean_ @ weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    params, bias = fit()
    with args.output.open("x", encoding="utf8") as file:
        file.write(
            '"""GMD 闭镲补击复核，由 scripts.fit_hat_review 生成。数据署名见 docs/benchmark.md。"""\n\n'
        )
        file.write(f"BIAS = {bias:.10g}\nWEIGHTS = (\n")
        for i in range(0, len(params), 4):
            file.write(
                "    " + ", ".join(f"{v:.10g}" for v in params[i : i + 4]) + ",\n"
            )
        file.write(")\n")
