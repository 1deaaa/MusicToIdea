"""同一组 Beat This 拍点，比较跟拍修复前后的 MIDI 拍点和小节首拍。"""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pretty_midi
from beat_this.inference import Audio2Beats

from core.m2i.reference import match_onsets
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.tempo import estimate_master_tempo_from_beats
from core.midi_pipeline import load_audio_resampled


def score_beats(grid, beats, downbeats, path):
    """按同一回读协议计分，允许直接传入人工标注的拍点与小节首拍。"""
    end = beats[-1]
    marker = CanonicalTrack("末拍", notes=[CanonicalNote(60, 0, end + 1)])
    export_canonical_tracks_to_midi([marker], path, tempo_grid=grid)
    midi = pretty_midi.PrettyMIDI(str(path))

    def f1(ref, pred):
        return match_onsets({0: ref}, {0: pred[pred <= end + .07]}, .07)["f1"]

    return f1(beats, midi.get_beats()), f1(downbeats, midi.get_downbeats())


def compare_grids(beats, downbeats, waveform=None):
    """用完全相同的模型结果分别构建改动前后的节拍网格。"""
    with (
        patch("core.midi.tempo._half_time_grid", return_value=None),
        patch("core.midi.tempo._follow_meters", return_value=()),
        patch("core.midi.tempo._follow_sparse_beats", return_value=()),
        patch("core.midi.tempo._follow_scaled_grid", return_value=None),
        patch("core.midi.tempo.five_beat_grid", return_value=None),
    ):
        old = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode="follow")
    new = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode="follow", waveform=waveform)
    return old, new


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mdb", type=Path, help="含同名 MusicDelta_*_MIX.wav 和 .beats 的目录，默认评测 Slakh")
    args = parser.parse_args()
    folders = (sorted(args.mdb.glob("MusicDelta_*_MIX.wav")) if args.mdb
               else sorted(Path("output/bench1215").glob("*-test/Track*/mix.flac")))
    if not folders:
        raise FileNotFoundError("需要 MDB 混音及拍点标注" if args.mdb else "需要 Slakh 测试曲及同目录的 all_src.mid")
    tracker = Audio2Beats(checkpoint_path=str(Path("models/midi/beat_this-final0.ckpt").resolve()), device="cuda")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["组", "曲目", "旧拍点", "旧小节", "新拍点", "新小节"])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "grid.mid"
        for audio in folders:
            waveform = load_audio_resampled(audio, target_sr=16000)
            beats, downbeats = tracker(waveform, 16000)
            old, new = compare_grids(beats, downbeats, waveform)
            if args.mdb:
                times, positions = np.loadtxt(audio.with_suffix(".beats")).T
                bars = times[positions == 1]
                group, name = "MDB", audio.stem
            else:
                reference = pretty_midi.PrettyMIDI(str(audio.with_name("all_src.mid")))
                times, bars = reference.get_beats(), reference.get_downbeats()
                group, name = audio.parent.parent.name, audio.parent.name
            writer.writerow([group, name, *score_beats(old, times, bars, path), *score_beats(new, times, bars, path)])


if __name__ == "__main__":
    run()
