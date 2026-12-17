"""用 MAESTRO 测试演奏显式渲染踏板，隔离 Transkun 后处理影响。"""
import csv
from bisect import bisect_right
from dataclasses import replace
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pretty_midi
import soundfile as sf

from core.midi.exporter import read_midi_score
from core.midi.postprocess import _PitchEnergyTracker, apply_piano_pedal_policy, repair_premature_offsets_from_audio
from core.midi_pipeline import MasterTempoGrid, PIANO_PEDAL_PRESERVE, transcribe_piano_transkun
from review.bench1215.score import measure

root = Path("output/pedal_baked")
sr = 44100


def sustained(track):
    """独立按离键时的踏板状态延至抬起，同音再击时终止。"""
    events = [c for c in track.control_changes if c.number == 64]
    times = [c.time for c in events]
    held = {}
    for n in sorted(track.notes, key=lambda n: -n.start):
        end = n.end
        i = bisect_right(times, end)
        if i and events[i-1].value >= 64:
            end = next((c.time for c in events[i:] if c.value < 64), max(32, end))
        end = min(end, held.get(n.pitch, float("inf")))
        held[n.pitch] = n.start
        if n.start < 32 and end > n.start:
            yield n.start, end, n.pitch, 0, n.velocity


def render(synth, notes):
    events = [(a, k, v) for a, b, k, _, v in notes] + [(b, k, 0) for a, b, k, _, v in notes]
    data = []
    pos = 0
    for t, k, v in sorted(events + [(32, 0, 0)]):
        end = round(t * sr)
        if end > pos:
            data.append(synth.generate(end - pos))
            pos = end
        if t >= 32:
            break
        if v:
            synth.noteon(0, k, v)
        else:
            synth.noteoff(0, k)
    wave = np.frombuffer(b"".join(data), np.float32).reshape(-1, 2)
    return wave * (.85 / max(.001, abs(wave).max()))


def prepare():
    sys.path.insert(0, str(Path("output/吉他验收/synth").resolve()))
    from tinysoundfont import Synth
    root.mkdir(exist_ok=True)
    with ZipFile("output/maestro3.zip") as z:
        rows = csv.DictReader(io.StringIO(z.read("maestro-v3.0.0/maestro-v3.0.0.csv").decode()))
        test = [r for r in rows if r["split"] == "test"]
        for num, name in enumerate(["GeneralUser-GS", "SGM-v2.01-YamahaGrand-Guit-Bass-v2.7"]):
            synth = Synth(gain=-16, samplerate=sr)
            font = synth.sfload(f"models/soundfonts/{name}.sf2")
            for i, row in enumerate(test[num::5][:12]):
                path = root / str(num * 12 + i)
                if path.with_suffix(".mid").exists():
                    continue
                midi = path.with_suffix(".midi")
                midi.write_bytes(z.read("maestro-v3.0.0/" + row["midi_filename"]))
                synth.program_select(0, font, 0, 0)
                synth.control_change(0, 120, 0)
                truth = pretty_midi.PrettyMIDI(str(midi)).instruments[0]
                sf.write(path.with_suffix(".wav"), render(synth, list(sustained(truth))), sr)
                transcribe_piano_transkun(path.with_suffix(".wav"), path.with_suffix(".mid"),
                                          models_dir=Path("models"), tempo_grid=MasterTempoGrid(),
                                          piano_pedal_mode=PIANO_PEDAL_PRESERVE)
                print(path, flush=True)


def evaluate():
    scores = []
    for i in range(24):
        path = root / f"{i}.mid"
        if not path.exists():
            raise FileNotFoundError(f"缺少 {path}，请先用 --prepare 生成评测录音和转谱。")
        truth = pretty_midi.PrettyMIDI(str(path.with_suffix(".midi"))).instruments[0]
        ref = [n for n in sustained(truth) if 1 <= n[0] < 29]
        src = replace(read_midi_score(path)[0][0], role="piano")
        wave = sf.read(path.with_suffix(".wav"), dtype="float32")[0].mean(1)
        tracker = _PitchEnergyTracker(wave, sr)
        baked = apply_piano_pedal_policy(src, waveform=wave, sr=sr, _tracker=tracker)
        legacy = repair_premature_offsets_from_audio(replace(baked, role="other"), wave, sr, _tracker=tracker)
        repaired = repair_premature_offsets_from_audio(baked, wave, sr, _tracker=tracker)
        scores.append([])
        for track in (src, baked, legacy, repaired):
            pred = [(n.start, n.end, n.pitch, 0, n.velocity) for n in track.notes if 1 <= n.start < 29]
            scores[-1].append(measure(ref, pred, False, True)[0])
        print(path.stem, scores[-1], flush=True)
    print(np.mean(scores[:12], 0), np.mean(scores[12:], 0))


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    evaluate()
