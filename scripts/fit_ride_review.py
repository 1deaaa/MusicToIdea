"""仅用本地 GMD 鼓件缓存拟合 Ride 复核器。按鼓手分折，商业录音与叠击压力集不参与拟合。"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.midi.ride_review import accepts_ride, candidates, eligible
from scripts.cymbal_gap import FPS, KEYS, _read_cache, evaluation, long_folder, refine_cymbals, root


def examples():
    folders = [root / d for d in ("dense", "hold", "blind", "gmd")]
    folders += [Path("output/独立鼓件"), Path("output/鼓件第三组"), long_folder]
    seen = set()
    for folder in folders:
        for path in sorted(folder.glob("drummer*.pkl")):
            if path.stem in seen:
                raise ValueError(f"重复样本 {path.stem}")
            seen.add(path.stem)
            truth, scores, notes, _, covered = _read_cache(path, folder == long_folder)
            if not covered and scores["router"] >= .5:
                continue
            wave, rate = sf.read(path.with_suffix(".wav"), dtype="float32", always_2d=True)
            if rate != 44100:
                raise ValueError(f"采样率不符 {path}")
            args = wave.mean(1), scores["kit"], scores["drum"], KEYS, FPS
            current = refine_cymbals(notes, *args, learned=False)
            for i, row in candidates(current, *args, training=True):
                # 即使同时击打 Ride，重镲标签也优先。
                keys = {k for k, t in truth if abs(current[i].start - t) <= .05}
                y = next((j for j, group in enumerate(("Crash", "Ride", "踩镲"))
                          if keys.intersection(evaluation.GROUPS[group])), 3)
                yield path.stem.split("_")[0], y, row
    if len(seen) != 444:
        raise ValueError(f"预期四组共 444 段，实际 {len(seen)} 段")


def fit():
    players, y, x = map(np.asarray, zip(*examples()))
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800))
    cross = np.zeros((len(x), 4))
    for train, test in GroupKFold(5).split(x, y, players):
        cross[test] = model.fit(x[train], y[train]).predict_proba(x[test])
    model.fit(x, y)
    for label, scores in (("分组交叉验证", cross), ("拟合", model.predict_proba(x))):
        selected = eligible(x) & accepts_ride(scores)
        print(label, "重镲、Ride、踩镲、其他", np.bincount(y[selected], minlength=4))
        if np.any(y[selected] == 0):
            raise ValueError("发现误改真重镲，不导出参数")
    scale, linear = model.steps[0][1], model.steps[1][1]
    weights = linear.coef_ / scale.scale_
    return np.column_stack([weights, linear.intercept_ - weights @ scale.mean_])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    parameters = fit()
    with args.output.open("x", encoding="utf8") as file:
        file.write('"""GMD 鼓件复核参数，由 scripts.fit_ride_review 生成。数据署名见 docs/benchmark.md。"""\n\n')
        file.write("WEIGHTS = (\n")
        for row in parameters:
            file.write("    (\n")
            for i in range(0, len(row), 5):
                file.write("        " + ", ".join(f"{v:.10g}" for v in row[i:i+5]) + ",\n")
            file.write("    ),\n")
        file.write(")\n")
