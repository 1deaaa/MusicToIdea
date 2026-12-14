"""在录音原点不变的条件下检查 MIDI 四分音符网格。"""

from pathlib import Path

import numpy as np
import pretty_midi

from core.m2i.reference import match_onsets
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.tempo import _local_beat_this_guard, estimate_master_tempo_from_beats
from core.midi_pipeline import load_audio_resampled

root = Path("output/bench1215")


def compare(path):
    from beat_this.inference import Audio2Beats

    cache = path / "beats.npz"
    if not cache.exists():
        with _local_beat_this_guard(Path("models")):
            tracker = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
            wave = load_audio_resampled(path / "mix.flac", target_sr=16000)
            beats, db = tracker(wave, 16000)
        np.savez(cache, b=beats, d=db)
    data = np.load(cache)
    ref = pretty_midi.PrettyMIDI(str(path / "all_src.mid")).get_beats()
    for mode in ("steady", "dynamic", "follow"):
        grid = estimate_master_tempo_from_beats(data["b"], data["d"], tempo_mode=mode)
        target = root / f"{path.name}-{mode}.mid"
        track = CanonicalTrack("end", notes=[CanonicalNote(60, 0, ref[-1] + 1)])
        export_canonical_tracks_to_midi([track], target, tempo_grid=grid)
        ticks = pretty_midi.PrettyMIDI(str(target)).get_beats()
        delta = np.min(abs(ref[:, None] - ticks), axis=1)
        matches = match_onsets({0: ref}, {0: ticks[ticks <= ref[-1] + 0.07]}, 0.07)
        print(
            path.name,
            mode,
            grid.bpm,
            len(grid.tempo_changes),
            len(ref),
            round(100 * np.mean(delta <= 0.07), 2),
            round(1000 * np.median(delta), 1),
            matches["f1"],
            sep=",",
        )


if __name__ == "__main__":
    print("曲目,模式,主速度,段数,参考拍数,覆盖率,中位误差毫秒,一对一F1")
    for path in sorted(root.glob("*test/Track*")):
        compare(path)
