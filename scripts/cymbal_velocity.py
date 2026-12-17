"""在同一批已正确匹配的鼓件上核验力度，保留原始演奏力度单位。"""
from collections import defaultdict
from pathlib import Path
import pickle
from zipfile import ZipFile
import csv
import io

import mido
import numpy as np
import soundfile as sf
from dettato.drums.infer import FPS, KEYS, peaks
from core.midi.postprocess import estimate_harmonic_velocities
from core.midi.schema import CanonicalTrack, CanonicalNote
from core.midi.cymbals import balance_cymbals, refine_cymbals
from scripts.cymbal_gap import root, evaluation


def run():
    with ZipFile(root / "gmd/midi.zip") as z:
        files = {r["id"].replace("/", "_"): z.read("groove/"+r["midi_filename"])
                 for r in csv.DictReader(io.StringIO(z.read("groove/info.csv").decode()))}
    for name, paths in (("开发", root.rglob("drummer*.pkl")), ("换音源", Path("output/独立鼓件").glob("*.pkl"))):
        stats = defaultdict(list)
        for path in sorted(paths):
            _, scores, hits = pickle.loads(path.read_bytes())
            if scores["router"] >= .5:
                continue
            audio = sf.read(path.with_suffix(".wav"), dtype="float32", always_2d=True)[0].mean(1)
            notes = [CanonicalNote(k,t,t+.08) for k, pairs in hits.items() for t,_ in pairs]
            track = estimate_harmonic_velocities(CanonicalTrack("鼓",is_drum=True,notes=notes),audio,44100)
            pred = refine_cymbals(track.notes,audio,scores["kit"],scores["drum"],KEYS,FPS)
            truth, t = [], 0
            for m in mido.MidiFile(file=io.BytesIO(files[path.stem])):
                t += m.time
                if m.type == "note_on" and m.velocity:
                    truth.append((m.note,t,m.velocity))
            frames, lanes = peaks(scores["kit"], .5)
            native = [CanonicalNote(KEYS[j], f/FPS, f/FPS+.1,
                                    int(np.clip(round(127*float(scores["kit_vel"][f,j])),1,127)))
                      for f,j in zip(frames,lanes)]
            balanced = balance_cymbals(pred, native)
            for group, pitches in list(evaluation.GROUPS.items())[:2]:
                official = [(f/FPS, int(np.clip(round(127*float(scores["kit_vel"][f,j])),1,127)))
                            for f,j in zip(frames,lanes) if KEYS[j] in pitches]
                ref = [(t,v) for p,t,v in truth if p in pitches]
                for n,new in zip(pred,balanced):
                    if n.pitch not in pitches:
                        continue
                    match = [v for t,v in ref if abs(t-n.start)<=.05]
                    vel = [v for t,v in official if abs(t-n.start)<=.05]
                    if len(match)==len(vel)==1:
                        stats[group].append([match[0],n.velocity,vel[0],new.velocity])
        for group,rows in stats.items():
            a,b,c,d = np.array(rows).T
            print(name,group,len(a),*[round(float(i),2) for i in
                (abs(a-b).mean(),abs(a-c).mean(),abs(a-d).mean(),a.mean(),b.mean(),c.mean())])


if __name__ == "__main__":
    run()
