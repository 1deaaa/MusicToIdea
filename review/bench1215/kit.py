"""导出同一鼓轨上 Dettato 独立鼓件，和联合识别对照。"""

import numpy as np

from core.midi.percussion import detect_percussion
from core.midi_pipeline import load_audio_resampled
from core.model_catalog import get_model_status
from review.bench1215.score import measure, notes, root


def probe():
    for song in ["Track01877", "Track01878"]:
        source = root / song / "auto/mix"
        wave = load_audio_resampled(source / "stems" / "mix_(Drums).wav", target_sr=44100)
        tracks = detect_percussion(wave, get_model_status("dettato_drums", "models").ckpt_path, print)
        alt = [(n.start, n.end, n.pitch, -1, n.velocity) for t in tracks if t.is_drum for n in t.notes]
        np.save(root / "challenge" / (song + "Drums.npy"), alt)


if __name__ == "__main__":
    probe()
from core.midi.percussion import CanonicalNote, refine_hats
from review.bench1215.score import *


def compare():
    for f in (root / "challenge").glob("*Drums.npy"):
        s = f.stem[:10]
        r = [n for n in notes(root / "test" / s / "all_src.mid") if n[3] == -1]
        a = notes(next((root / s / "auto/mix").glob("*Drums*.mid")))
        b = np.load(f)

        def convert(row):
            return [CanonicalNote(int(n[2]), n[0], n[1], int(n[4])) for n in row]

        fused = [(n.start, n.end, n.pitch, -1, n.velocity) for n in refine_hats(convert(a), convert(b))]
        for x in [a, b, fused]:
            y = [n for n in x if n[2] in [42, 44, 46]]
            print(s, len(x), measure(r, x)[:2], measure([n for n in r if n[2] in [42, 44, 46]], y)[:2])
