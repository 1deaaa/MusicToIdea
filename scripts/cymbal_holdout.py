"""用未参加规则探索的 GMD 演奏重渲染鼓组，先固定样本再比较。"""
import csv
import io
import json
import pickle
import sys
from zipfile import ZipFile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import torch
from dettato.drums import DrumTranscriber
from dettato.drums.features import features
from safetensors.torch import load_file

from scripts.cymbal_gap import root
from core.midi_pipeline import _create_ort_session, pick_adtof_drum_hits


def select(skip=0):
    used = {p.stem for p in root.rglob("drummer*.pkl")}
    choices = []
    with ZipFile(root / "gmd/midi.zip") as z:
        for row in csv.DictReader(io.StringIO(z.read("groove/info.csv").decode())):
            name = row["id"].replace("/", "_")
            if name in used or not 12 <= float(row["duration"]) <= 95:
                continue
            midi = mido.MidiFile(file=io.BytesIO(z.read("groove/"+row["midi_filename"])))
            t, truth = 0., []
            for m in midi:
                t += m.time
                if m.type == "note_on" and m.velocity:
                    truth.append((m.note,t))
            choices.append((sum(p in (49,52,55,57) for p,_ in truth),name,truth,midi))
    return sorted(choices, reverse=True)[skip:skip+48]


def render(bank, midi):
    sr = 44100
    synth, font = bank
    synth.program_select(9, font, 0, 0, True)
    synth.control_change(9, 121, 0)
    pos, t, data = 0, 0., []
    for m in midi:
        t += m.time
        end = round(t*sr)
        if end > pos:
            data.append(synth.generate(end-pos))
            pos = end
        if m.type in ("note_on","note_off"):
            key = {22:42,26:46}.get(m.note,m.note)
            if m.type == "note_on" and m.velocity:
                synth.noteon(9,key,m.velocity)
            else:
                synth.noteoff(9,key)
    data.append(synth.generate(sr))
    synth.control_change(9,120,0)
    wave = np.frombuffer(b"".join(data), np.float32).reshape(-1,2).mean(1)
    return wave * (.85 / max(.001, abs(wave).max()))


def run(extra=False):
    sys.path.insert(0, str(Path("output/吉他验收/synth").resolve()))
    from tinysoundfont import Synth
    folder = Path("output/鼓件第三组" if extra else "output/独立鼓件")
    folder.mkdir(exist_ok=True)
    synth = Synth(gain=-20,samplerate=44100)
    bank = "SGM-v2.01-YamahaGrand-Guit-Bass-v2.7" if extra else "GeneralUser-GS"
    font = synth.sfload(f"models/soundfonts/{bank}.sf2")
    weights = Path("models/midi/dettato-drums/dettato-drums.safetensors")
    model = DrumTranscriber(json.loads(weights.with_name("config.json").read_text()), load_file(str(weights)),
                             "cuda" if torch.cuda.is_available() else "cpu")
    session = _create_ort_session("models/midi/adtof_frame_rnn.onnx")
    for count,name,truth,midi in select(48 if extra else 0):
        path = folder/(name+".pkl")
        if path.exists():
            continue
        wave = render((synth,font),midi)
        hits = pick_adtof_drum_hits(session.run(None, {"waveform":wave[None,:]})[0])
        scores = model.probabilities(features(wave).astype(np.float32))
        sf.write(path.with_suffix(".wav"),wave,44100,subtype="FLOAT")
        path.write_bytes(pickle.dumps((truth,scores,hits)))
        print(name,count)


if __name__ == "__main__":
    run("--extra" in sys.argv)
