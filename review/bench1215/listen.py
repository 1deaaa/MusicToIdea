"""同一音源、同一片段，以相近均方根响度串接试听。"""

from pathlib import Path

import numpy as np
import soundfile as sf
from tinysoundfont import Synth

from core.midi.exporter import read_midi_score
from core.midi_pipeline import load_audio_resampled

root = Path("output/bench1215")
sr = 32000
font = Path("models/soundfonts/GeneralUser-GS.sf2")


def render(path, start, duration):
    tracks, _, _ = read_midi_score(path)
    end = round((start + duration) * sr)
    first = round(max(0, start - 3) * sr)
    result = np.zeros((end - first, 2), np.float32)
    synth = Synth(gain=-24, samplerate=sr)
    bank = synth.sfload(str(font))
    for track in tracks:
        if track.default_muted:
            continue
        chan = 9 if track.is_drum else 0
        synth.program_select(chan, bank, 0, 0 if track.is_drum else track.program, track.is_drum)
        synth.control_change(chan, 121, 0)
        synth.pitchbend(chan, 8192)
        events = []
        for note in track.notes:
            on, off = round(note.start * sr), round(note.end * sr)
            if off <= first or on >= end:
                continue
            events.extend([(max(first, on), 3, note.pitch, note.velocity), (off, 0, note.pitch, 0)])
        for cc in track.control_changes:
            events.append((max(first, round(cc.time * sr)), 1, cc.number, cc.value))
        for t, value in track.pitch_bends:
            events.append((max(first, round(t * sr)), 2, 8192 + int(value), 0))
        pos = first
        for when, kind, key, val in sorted(events + [(end, -1, 0, 0)]):
            if when > pos:
                result[pos - first : when - first] += np.frombuffer(
                    synth.generate(when - pos), np.float32
                ).reshape(-1, 2)
                pos = when
            if when >= end:
                break
            if kind == 0:
                synth.noteoff(chan, key)
            elif kind == 1:
                synth.control_change(chan, key, val)
            elif kind == 2:
                synth.pitchbend(chan, key)
            else:
                synth.noteon(chan, key, val)
        synth.control_change(chan, 120, 0)
    return result[-round(duration * sr) :]


def listen(name, src, paths, start, duration=12):
    audio = load_audio_resampled(src, target_sr=sr, mono=False, base_dir=Path.cwd())
    clips = [audio[start * sr : (start + duration) * sr]] + [render(p, start, duration) for p in paths]
    reel = []
    for x in clips:
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        x = x.copy()
        x[:640] *= np.linspace(0, 1, 640)[:, None]
        x[-640:] *= np.linspace(1, 0, 640)[:, None]
        rms = np.sqrt(np.mean(x * x))
        print(name, round(float(rms), 5))
        reel.append(x / max(rms, 1e-6))
        reel.append(np.zeros((sr, 2)))
    data = np.concatenate(reel[:-1])
    sf.write(root / (name + ".wav"), data * (0.94 / np.max(abs(data))), sr)


if __name__ == "__main__":
    for song in ("clip01876", "Track01877", "Track01878"):
        paths = [
            next((root / song / "auto").rglob("*Full_Score*.mid"), None),
            next((root / song / "mu").rglob("*.mid"), None),
            next((root / song / "fast").rglob("*.mid"), root / song / "det/det.mid"),
        ]
        if all(paths):
            src = root / "test" / song / "mix.flac" if song.startswith("Track") else root / (song + ".wav")
            listen(song + "-AB", src, paths, 45 if song.startswith("Track") else 2)
    for song in ("枫丹", "至冬"):
        candidate = next((root / song / "fast").rglob("*.mid"), None)
        if candidate:
            listen(
                song + "-AB",
                next(Path("output").glob(song + "*.flac")),
                [next(Path("output/交响复核").rglob(song + "*Full_Score*.mid")), candidate],
                60,
            )
