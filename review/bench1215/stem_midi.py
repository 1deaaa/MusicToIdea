"""对比相同转录器在真值分轨、原分离、候选分离上的一致性。"""

from pathlib import Path

import numpy as np
import soundfile as sf

from core.midi.schema import MasterTempoGrid
from core.midi_pipeline import transcribe_stem_to_midi
from review.bench1215.score import measure, notes

base = Path("output/bench1215/challenge")
sr = 44100
hold = base / "hold"
x = np.load(hold / "truth.npy", mmap_mode="r")
for name, index, folder in [("drums", 1, "direct"), ("vocals", 4, "leap")]:
    target = base / ("proxy_" + name)
    target.mkdir(exist_ok=True)
    baseline = sf.read(hold / folder / (name + ".wav"), dtype="float32")[0]
    new = sf.read(base / "base/hold" / (name + ".wav"), dtype="float32")[0]
    truth = np.concatenate([np.pad(t[index], ((sr, sr), (0, 0))) for t in x])
    for method, data in [
        ("clean", truth),
        ("old", baseline),
        ("fusion", (baseline + new) / 2),
        ("base", new),
    ]:
        out = target / (method + ".mid")
        if not out.exists():
            src = out.with_suffix(".wav")
            sf.write(src, data, sr, subtype="FLOAT")
            transcribe_stem_to_midi(
                audio_path=src,
                stem_role=name,
                out_midi_path=out,
                models_dir=Path("models"),
                base_dir=Path.cwd(),
                tempo_grid=MasterTempoGrid(),
                log_cb=print,
            )
        events = notes(out)
        if method == "clean":
            ref = events
        else:
            print(
                "PROXY",
                name,
                method,
                len(ref),
                len(events),
                measure(ref, events, False)[0],
                measure(ref, events, False, True)[0],
            )
