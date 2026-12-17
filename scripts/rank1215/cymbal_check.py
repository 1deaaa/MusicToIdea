"""对同一份鼓件模型输出做消融，单列 Crash 和 Ride，避免被五类鼓总分掩盖。"""

import csv
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pretty_midi
import soundfile as sf

from core.midi.cymbals import refine_cymbals
from core.midi.schema import MasterTempoGrid
from core.midi_pipeline import transcribe_stem_to_midi

bench = Path("output/bench1215")
root = Path("output/rank1215")
evaluation = import_module("review.orchestral-amt.cymbal_eval")


def sources(dest):
    for i, p in enumerate(sorted((bench / "tempo-test").glob("Track*"))):
        audio = dest / (p.name + ".wav")
        data, rate = sf.read(
            root / "validation/sw/drums.wav", start=(70 * i + 5) * 44100, frames=60 * 44100, dtype="float32"
        )
        assert rate == 44100 and len(data) == 60 * rate
        sf.write(audio, data, rate, subtype="FLOAT")
        yield p, audio, 60, 60
    for p in sorted((bench / "blind-test").glob("Track*")):
        yield p, root / "drumcompare" / (p.name + "SW.wav"), 45, 60
    for name in ("Track01877", "Track01878"):
        yield bench / "test" / name, bench / name / "auto/mix/stems/mix_(Drums).wav", 0, float("inf")


def events(path, start=0, length=float("inf")):
    midi = pretty_midi.PrettyMIDI(str(path))
    return [
        (n.pitch, n.start - start)
        for tr in midi.instruments
        if tr.is_drum
        for n in tr.notes
        if start <= n.start < start + length
    ]


def run():
    dest = root / "crash-slakh"
    dest.mkdir()
    with (dest / "scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["曲目", "鼓件", "参考", "预测前", "预测后", "命中前", "命中后"])
        for p, audio, start, length in sources(dest):
            truth = events(p / "all_src.mid", start, length)
            pair = []
            for enabled in (False, True):
                out = dest / (p.name + ("-after.mid" if enabled else "-before.mid"))
                with patch(
                    "core.midi.percussion.refine_cymbals",
                    side_effect=lambda *args, flag=enabled: refine_cymbals(*args, dense_ride=flag, timbre=False),
                ):
                    transcribe_stem_to_midi(
                        audio_path=audio,
                        stem_role="drums",
                        out_midi_path=out,
                        models_dir=Path("models"),
                        base_dir=Path.cwd(),
                        tempo_grid=MasterTempoGrid(),
                        log_cb=print,
                    )
                pair.append(events(out))
            for group, keys in evaluation.GROUPS.items():
                ref = [t for k, t in truth if k in keys]
                a, b = [evaluation.counts(ref, [t for k, t in pred if k in keys]) for pred in pair]
                writer.writerow([p.name, group, len(ref), a[1], b[1], a[2], b[2]])
            f.flush()


if __name__ == "__main__":
    run()
