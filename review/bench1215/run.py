"""从仓库根目录以模块运行，每次写入新实验目录。"""

import os
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

from core.pipeline import (
    DirectMidiConfig,
    SeparationRunner,
    detect_hardware_info,
    resolve_preset_parameters,
)
from review.bench1215.paired import route_for_trial

root = Path("output/bench1215").resolve()
os.environ["DETTATO_WEIGHTS"] = str(root / "weights")
hw = detect_hardware_info()
preset = resolve_preset_parameters(hw.recommended_preset, hw)
print(hw, preset)
runner = SeparationRunner(Path.cwd(), Path.cwd() / "models")
for arg in sys.argv[1:]:
    song, mode = arg.split("/")
    if mode not in ("det", "auto", "eight", "mu"):
        raise ValueError(mode)
    src = root / "test" / song / "mix.flac"
    if song.startswith("clip"):
        src = root / (song + ".wav")
        if not src.exists():
            orig = root / "test" / song.replace("clip", "Track") / "mix.flac"
            data, sr = sf.read(orig, start=44100 * 45, frames=44100 * 30)
            sf.write(src, data, sr, subtype="FLOAT")
    out = root / song / mode
    out.mkdir(exist_ok=False, parents=True)
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    try:
        if mode == "det":
            from dettato import Dettato

            model = Dettato.from_pretrained()
            result = model.transcribe(str(src))
            result.save_midi(str(out / "det.mid"))
            print(result.summary())
            del model
            torch.cuda.empty_cache()
        else:
            cfg = DirectMidiConfig(
                "auto",
                (src,),
                out,
                precision=preset["precision"],
                overlap=preset["overlap"],
                segment_size_override=preset["segment_size"],
                use_autocast=hw.recommend_autocast,
                keep_separated_stems=True,
                skip_separation=mode == "mu",
                refine_other_stems=mode == "eight",
            )
            with route_for_trial("before"):
                runner.run_direct_midi_batch(cfg, print)
    finally:
        print("MEASURE", arg, time.monotonic() - t, torch.cuda.max_memory_allocated() / 2**30, flush=True)
