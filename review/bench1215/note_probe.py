"""在冻结分轨上测独立音符检测器是否改善短音和时值。"""

from pathlib import Path

import numpy as np

from core.midi.mix_evidence import detect_candidates, load_detector
from core.midi_pipeline import load_audio_resampled
from review.bench1215.score import measure, notes, root

weights = Path("models/midi/dettato-notes/dettato-notes.safetensors")
detector = load_detector(weights)
for song in ["Track01877", "Track01878"]:
    source = root / song / "auto/mix"
    truth = notes(root / "test" / song / "all_src.mid")
    wave = load_audio_resampled(root / "test" / song / "mix.flac", target_sr=16000)
    mix = list(detect_candidates(wave, weights, detector=lambda: detector))
    np.save(root / "challenge" / (song + "Mix.npy"), mix)
    for stem, gm in [("Bass", 4), ("Guitar", 3), ("Piano", 0)]:
        target = [n for n in truth if n[3] == gm]
        raw = notes(next(source.glob("*(" + stem + "_*.mid")))
        wave = load_audio_resampled(source / "stems" / f"mix_({stem}).wav", target_sr=16000)
        candidates = list(detect_candidates(wave, weights, detector=lambda: detector))
        np.save(root / "challenge" / (song + stem + ".npy"), np.array(candidates))
        alt = [(n.start, n.end, n.pitch, gm, 80) for n in candidates]
        for mode, data in [("old", raw), ("det", alt)]:
            print(song, stem, mode, len(data), measure(target, data)[0], measure(target, data, True, True)[0])
