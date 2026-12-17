"""同曲镲片音色对照。按鼓手分组交叉验证，参考标签不参与提取。"""
import csv
import pickle
from pathlib import Path

import numpy as np
import soundfile as sf
from dettato.drums.infer import FPS, KEYS

from core.midi.cymbals import refine_cymbals
from core.midi.schema import CanonicalNote
from scripts.cymbal_gap import evaluation, root


def features(notes, wave, scores):
    times = np.array([n.start for n in notes])
    frames = np.rint(times * FPS).astype(int)

    def peak(head, keys):
        arr = scores[head]
        windows = (frames[:, None] + np.arange(-2, 3)).clip(0, len(arr)-1)
        return arr[windows][:, :, [KEYS.index(k) for k in keys]].max((1, 2))

    families = [(49, 52, 55, 57), (51, 53, 59), (42, 44, 46)]
    a, b, r, s, h, j = [peak(head, keys) for keys in families for head in ("kit", "drum")]
    fields = [a, b, r, s, h, j]
    profiles = []
    for t in times:
        offset = round(t * 44100)
        indices = np.arange(offset - 3528, offset + 7056).clip(0, len(wave)-1)
        spec = abs(np.fft.rfft(wave[indices].reshape(12, 882) * np.hanning(882))) ** 2
        bands = spec[:, 10:410].reshape(12, 40, 10).mean(2)
        pre, attack, tail = bands[:3].mean(0), bands[3:7].max(0), bands[7:].mean(0)
        profiles.append([pre, attack, tail])
    pre, attack, tail = np.log10(np.array(profiles) + 1e-9).transpose(1, 0, 2)
    for values in (attack-pre, attack-tail, attack, tail):
        fields.extend(values.reshape(len(times), 5, 8).mean(2).T)
    for values in (attack, tail):
        shape = values[:, 8:] - values[:, 8:].mean(1, keepdims=True)
        shape /= np.maximum(np.linalg.norm(shape, axis=1, keepdims=True), 1e-6)
        stats = []
        for idx, t in enumerate(times):
            near = np.flatnonzero((abs(times-t) > .055) & (abs(times-t) < 5))
            similar = near[(shape[near] @ shape[idx]) > .85]
            stats.append([len(similar), sum(notes[k].pitch == 51 for k in similar),
                          sum(r[similar] > .5), sum(a[similar] > .1),
                          sum(r[near] > .5), sum(a[near] > .1), len(near)])
        fields.extend(np.array(stats).T)
    return np.array(fields).T


def collect():
    rows = []
    for group in ("dense", "hold", "blind", "gmd"):
        for path in sorted((root / group).rglob("*.pkl")):
            truth, scores, hits = pickle.loads(path.read_bytes())
            wave, sr = sf.read(path.with_suffix(".wav"), dtype="float32")
            assert sr == 44100
            if wave.ndim > 1:
                wave = wave.mean(axis=1)
            primary = [CanonicalNote(k, t, t+.08) for k, pairs in hits.items() for t, _ in pairs]
            result = refine_cymbals(primary, wave, scores["kit"], scores["drum"], KEYS, FPS, timbre=False)
            notes = [n for n, o in zip(result, primary) if o.pitch == 49]
            if not notes:
                continue
            for note, vector in zip(notes, features(notes, wave, scores)):
                if note.pitch == 49:
                    label = [any(k in keys and abs(t-note.start) <= .05 for k, t in truth)
                             for keys in evaluation.GROUPS.values()]
                    rows.append([path.stem, note.start, *label, *vector])
    with Path("output/镲片特征.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)


def validate():
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import LeaveOneGroupOut

    with Path("output/镲片特征.csv").open() as f:
        rows = list(csv.reader(f))
    x = np.array([row[5:] for row in rows], dtype=float)
    y = np.array([0 if row[2] == "True" else 1 if row[3] == "True" else 2 for row in rows])
    groups = [row[0].split("_")[0] for row in rows]
    output = [row[:5] for row in rows]
    for width in (6, 26, 40):
        scores = np.zeros((len(y), 3))
        for train, test in LeaveOneGroupOut().split(x, y, groups):
            model = ExtraTreesClassifier(n_estimators=128, random_state=42, n_jobs=4)
            model.fit(x[train, :width], y[train])
            scores[test] = model.predict_proba(x[test, :width])
        for row, values in zip(output, scores):
            row.extend(values[:2])
        for confidence in (.8, .9, .95):
            chosen = (scores[:, 1] >= confidence) & (scores[:, 0] <= .01)
            print(width, confidence, np.bincount(y[chosen], minlength=3))
    with Path("output/镲片折外.csv").open("w", newline="") as f:
        csv.writer(f).writerows(output)


if __name__ == "__main__":
    collect()
    validate()
