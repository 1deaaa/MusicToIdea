"""固定留出集第 45 至 105 秒，独立执行桌面任务。"""

import sys
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import soundfile as sf
import torch

from core.pipeline import (
    DirectMidiConfig,
    SeparationRunner,
    detect_hardware_info,
    resolve_preset_parameters,
)
from review.bench1215.score import Path, measure, notes, root

base = root / "challenge"


@contextmanager
def route_for_trial(mode):
    """在生产调用链上隔离历史基线、单换人声和后续防护。"""
    bypass = patch("core.midi.plucked.align_offsets", side_effect=lambda tracks, events: (tracks, 0))
    hats = patch("core.midi.percussion.refine_hats", side_effect=lambda tracks, events: tracks)
    route = patch(
        "core.pipeline.vocal_separator_id",
        return_value="leap_xe" if mode == "before" else "subroformer_base",
    )
    with ExitStack() as stack:
        if mode != "default":
            stack.enter_context(route)
        if mode != "guarded":
            stack.enter_context(
                patch("core.midi.choir.audible_candidates", side_effect=lambda events, *_: events)
            )
        if mode == "before":
            stack.enter_context(bypass)
            stack.enter_context(hats)
        yield


def run(mode):
    if mode not in ("before", "after", "default", "guarded"):
        raise ValueError(mode)
    hw = detect_hardware_info()
    preset = resolve_preset_parameters(hw.recommended_preset, hw)
    runner = SeparationRunner(Path.cwd(), Path.cwd() / "models")
    for folder in sorted((root / "blind-test").glob("Track*")):
        src = base / (folder.name + ".wav")
        if not src.exists():
            sr = sf.info(str(folder / "mix.flac")).samplerate
            x, _ = sf.read(str(folder / "mix.flac"), start=45 * sr, frames=60 * sr)
            sf.write(src, x, sr, subtype="FLOAT")
        out = base / mode / folder.name
        if not out.exists():
            out.mkdir(parents=True)
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            cfg = DirectMidiConfig(
                "auto",
                (src.resolve(),),
                out.resolve(),
                precision=preset["precision"],
                overlap=preset["overlap"],
                segment_size_override=preset["segment_size"],
                use_autocast=hw.recommend_autocast,
                keep_separated_stems=True,
            )
            with route_for_trial(mode):
                runner.run_direct_midi_batch(cfg, print)
            print(
                "TIME",
                folder.name,
                mode,
                time.monotonic() - t,
                torch.cuda.max_memory_allocated() / 2**30,
                flush=True,
            )
        ref = notes(folder / "all_src.mid", 45, 60)
        hyp = notes(next(out.rglob("*Full_Score*.mid")))
        print(
            "PAIR",
            folder.name,
            mode,
            len(ref),
            len(hyp),
            measure(ref, hyp, False),
            measure(ref, hyp),
            measure(ref, hyp, True, True),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1])
