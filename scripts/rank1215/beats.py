"""同一输入、拍点匹配和 MIDI 回读口径比较两个节拍跟踪器。"""

import csv
import sys
import time
from pathlib import Path

import pretty_midi
import torch
from beat_this.inference import Audio2Beats

from core.m2i.reference import match_onsets
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.tempo import estimate_master_tempo_from_beats
from core.midi_pipeline import load_audio_resampled

root = Path("output/rank1215")
sys.path.insert(0, str(root / "md_beat_this-main"))


def run():
    from md_beat_this.inference import Audio2Beats as Masked

    out = root / "beats"
    out.mkdir()
    torch.manual_seed(1215)
    with (out / "grid.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["模型", "曲目", "秒", "显存GiB", "拍点", "小节", "恒速导出", "跟随导出"])
        for name, cls, ckpt in [
            ("BeatThis", Audio2Beats, Path("models/midi/beat_this-final0.ckpt")),
            ("MD", Masked, root / "run1.ckpt"),
        ]:
            tracker = cls(checkpoint_path=str(ckpt.resolve()), device="cuda")
            for song in sorted(Path("output/bench1215/blind-test").glob("Track*")):
                wave = load_audio_resampled(song / "mix.flac", target_sr=16000)
                score = pretty_midi.PrettyMIDI(str(song / "all_src.mid"))
                ref = score.get_beats()
                torch.cuda.reset_peak_memory_stats()
                t = time.monotonic()
                beats, db = tracker(wave, 16000)
                elapsed = time.monotonic() - t

                def f1(a, b):
                    return match_onsets({0: a}, {0: b}, 0.07)["f1"]

                row = [
                    name,
                    song.name,
                    round(elapsed, 3),
                    round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    f1(ref, beats),
                    f1(score.get_downbeats(), db),
                ]
                for mode in ("steady", "follow"):
                    grid = estimate_master_tempo_from_beats(beats, db, tempo_mode=mode)
                    path = out / f"{song.name}-{name}-{mode}.mid"
                    export_canonical_tracks_to_midi(
                        [CanonicalTrack("end", notes=[CanonicalNote(60, 0, ref[-1] + 1)])],
                        path,
                        tempo_grid=grid,
                    )
                    ticks = pretty_midi.PrettyMIDI(str(path)).get_beats()
                    row.append(f1(ref, ticks[ticks <= ref[-1] + 0.07]))
                w.writerow(row)
                f.flush()
            del tracker


if __name__ == "__main__":
    run()
