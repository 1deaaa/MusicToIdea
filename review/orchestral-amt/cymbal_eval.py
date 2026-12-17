"""逐文件比较 ADTOF 宽类映射和细分镲片，输入为 GMD 原始同名 WAV 与 MIDI。"""

import argparse
import json
from pathlib import Path

import mido
import numpy as np
import torch
from dettato.drums import DrumTranscriber
from dettato.drums.features import SR, features
from dettato.drums.infer import FPS, KEYS
from safetensors.torch import load_file

from core.midi.cymbals import refine_cymbals
from core.midi.schema import CanonicalNote
from core.midi_pipeline import (
    _create_ort_session,
    load_audio_resampled,
    pick_adtof_drum_hits,
)

GROUPS = {"Crash": (49, 52, 55, 57), "Ride": (51, 53, 59), "踩镲": (22, 26, 42, 44, 46)}


def reference(path):
    time = 0.
    for event in mido.MidiFile(path):
        time += event.time
        if event.type == "note_on" and event.velocity:
            yield event.note, time


def counts(expected, actual):
    """按时间单调一对一匹配，同一击不能重复命中。"""
    expected, actual = sorted(expected), sorted(actual)
    i = j = matched = 0
    while i < len(expected) and j < len(actual):
        delta = actual[j] - expected[i]
        if abs(delta) <= .05:
            matched += 1
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    return np.array([len(expected), len(actual), matched])


def evaluate(paths, *, dense_only=False):
    weights = Path("models/midi/dettato-drums/dettato-drums.safetensors")
    config = json.loads(weights.with_name("config.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    model = DrumTranscriber(config, load_file(str(weights)), device)
    session = _create_ort_session("models/midi/adtof_frame_rnn.onnx")
    totals = {group: np.zeros((2, 3), dtype=int) for group in GROUPS}
    for path in paths:
        ref = list(reference(path.with_suffix(".mid")))
        wave = load_audio_resampled(path, target_sr=SR, mono=True)
        scores = session.run(None, {"waveform": wave[None, :]})[0]
        hits = pick_adtof_drum_hits(scores)
        old = [CanonicalNote(k, t, t + .08) for k, pairs in hits.items() for t, _ in pairs]
        new = old
        if len(hits[49]) >= 3:
            probs = model.probabilities(features(wave).astype(np.float32))
            inputs = (old, wave, probs["kit"], probs["drum"], KEYS, FPS)
            new = refine_cymbals(*inputs, timbre=not dense_only)
            if dense_only:
                old = refine_cymbals(*inputs, dense_ride=False)
        for group, keys in GROUPS.items():
            truth = [t for k, t in ref if k in keys]
            pair = [counts(truth, [n.start for n in notes if n.pitch in keys]) for notes in (old, new)]
            if group == "Crash" and pair[1][2] < pair[0][2]:
                print("命中减少", path, pair[0][2] - pair[1][2])
            totals[group] += pair
    print("录音数", len(paths))
    for group, pair in totals.items():
        for label, (ref, pred, hit) in zip(("原细分" if dense_only else "原始", "细分"), pair):
            print(group, label, "参考", ref, "预测", pred, "命中", hit,
                  "误报", pred - hit, "F1", round(200 * hit / max(1, ref + pred), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dense-only", action="store_true", help="仅比较密集叮叮镲复核前后")
    args = parser.parse_args()
    files = sorted(args.directory.rglob("*.wav"))
    if not files:
        parser.error("目录内没有 WAV 录音")
    evaluate(files, dense_only=args.dense_only)
