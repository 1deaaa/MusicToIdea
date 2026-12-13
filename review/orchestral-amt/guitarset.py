"""对 GuitarSet 麦克风录音做成对消融。研究环境另需 duckdb、mir_eval。"""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import duckdb
import mir_eval
import numpy as np

from core import midi_pipeline as pipeline
from core.midi.exporter import read_midi_score
from core.midi.schema import MasterTempoGrid


def measure(labels, midi):
    tracks, _, _ = read_midi_score(midi)
    notes = [(t.program, n) for t in tracks for n in t.notes]
    ref = np.array([(n["onset_s"], n["offset_s"], n["midi"]) for n in labels])
    pred = np.array([(n.start, n.end, n.pitch) for _, n in notes]).reshape(-1, 3)
    scores = []
    for ratio in (None, .2):
        _, _, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref[:, :2], mir_eval.util.midi_to_hz(ref[:, 2]),
            pred[:, :2], mir_eval.util.midi_to_hz(pred[:, 2]),
            onset_tolerance=.05, pitch_tolerance=50, offset_ratio=ratio,
        )
        scores.append(f1)
    return len(labels), len(notes), sum(p == 24 for p, _ in notes), *scores


def compare(audio, out, labels):
    # 缓存同一条录音的事件，基线与实验仅改变后处理。
    events = []
    decode = pipeline._iter_muscriptor_events_guarded

    def record(*args, **kwargs):
        events.extend(decode(*args, **kwargs))
        return iter(events)

    def run(mode):
        midi = out / f"{audio.stem}-{mode}.mid"
        pipeline.transcribe_muscriptor(
            audio, midi, models_dir=Path("models").resolve(), target_profile="guitar",
            tempo_grid=MasterTempoGrid(), preferred_variant="large",
        )
        return [audio.stem, mode, *measure(labels, midi)]

    with patch.object(pipeline, "_iter_muscriptor_events_guarded", record), \
            patch.object(pipeline, "_discard_padded_onsets", lambda groups, duration: None), \
            patch.object(pipeline, "stabilize_guitar_tracks", lambda tracks, wave: tracks), \
            patch.object(pipeline, "boundary_attacks", lambda wave: None):
        baseline = run("A")
    with patch.object(pipeline, "_iter_muscriptor_events_guarded", lambda *a, **kw: iter(events)):
        full = run("B")
        with patch.object(pipeline, "repair_premature_offsets_from_audio", lambda t, *a, **kw: t):
            no_repair = run("C")
            with patch.object(pipeline, "refine_onsets_to_audio", lambda t, *a: t):
                neither = run("E")
        with patch.object(pipeline, "refine_onsets_to_audio", lambda t, *a: t):
            no_refine = run("D")
        return baseline, full, no_repair, no_refine, neither


def upstream(weights):
    """同权重、同重采样、同批量解码，对照上游无乐器条件的导出。"""
    import torch
    from muscriptor.models.lm import TorchAutocast

    model = pipeline._load_muscriptor_model(weights.resolve(), "cuda", torch.bfloat16)
    model._model.autocast = TorchAutocast(enabled=True, device_type="cuda", dtype=torch.bfloat16)

    def run(audio, out, labels):
        wave = pipeline.load_audio_resampled(audio, target_sr=16000)
        data, _ = model.transcribe_and_postprocess(
            (torch.from_numpy(wave).unsqueeze(0), 16000),
            detect_tempo=False, prelude_forcing=False, batch_size=8,
        )
        midi = out / (audio.stem + ".native.mid")
        midi.write_bytes(data)
        return [[audio.stem, "native", *measure(labels, midi)]]

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path, help="使用指定的大模型权重单独运行上游对照")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = duckdb.read_parquet(str(args.shard)).select("track_id,audio_mono_mic.bytes,notes")
    loader = lru_cache(maxsize=1)(pipeline._load_muscriptor_model)
    run = upstream(args.native) if args.native else compare
    filename = "native.csv" if args.native else "scores.csv"
    with patch.object(pipeline, "_load_muscriptor_model", loader), \
            (args.output / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "mode", "ref", "pred", "acoustic", "onset", "offset"])
        for name, data, labels in rows.fetchall():
            audio = args.output / (Path(name).name + ".wav")
            audio.write_bytes(data)
            writer.writerows(run(audio, args.output, labels))
            stream.flush()


if __name__ == "__main__":
    main()
