"""在固定的六轨 MIDI 上复跑真实合谱，复用相同证据对照前后，核对所有暂存音。"""

import csv
from pathlib import Path
from unittest.mock import patch

from core.midi.exporter import (
    export_canonical_tracks_to_midi,
    merge_midi_files,
    read_midi_score,
)
from core.midi.residual_piano import review_piano
from core.midi_pipeline import make_score_reviewer
from review.bench1215.score import measure, notes, root


def run():
    dest = Path("output/rank1215/merge")
    dest.mkdir()
    with (dest / "scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "曲目",
                "范围",
                "参考",
                "预测前",
                "预测后",
                "命中前",
                "命中后",
                "F1前",
                "F1后",
                "含尾前",
                "含尾后",
            ]
        )
        for song in ("Track01917", "Track01916", "Track01940", "Track01968", "Track01878", "Track01877"):
            short = song.startswith("Track019")
            src = root / "challenge/default" / song / song if short else root / song / "auto/mix"
            mix = root / "challenge" / (song + ".wav") if short else root / "test" / song / "mix.flac"
            truth = notes(
                root / ("blind-test" if short else "test") / song / "all_src.mid",
                45 if short else 0,
                60 if short else 10000,
            )
            roles = ("vocals", "piano", "drums", "guitar", "bass", "other")
            audio = {k: next((src / "stems").glob("*_(" + k.title() + ").wav")) for k in roles}
            midi = [(k, next(src.glob("*_(" + k.title() + "_*.mid"))) for k in roles]
            grid = read_midi_score(midi[0][1])[1]
            before = dest / (song + "-before.mid")
            after = dest / (song + "-after.mid")

            def capture(tracks, mix_notes, side, path=before, tempo=grid):
                export_canonical_tracks_to_midi(tracks, path, tempo_grid=tempo)
                return review_piano(tracks, mix_notes, side)

            with patch("core.midi.residual_piano.review_piano", capture):
                merge_midi_files(
                    midi,
                    after,
                    tempo_grid=grid,
                    stem_audio_paths=audio,
                    mix_audio_path=mix,
                    prepared_stems=True,
                    score_reviewer=make_score_reviewer(mix, Path("models"), Path.cwd(), print),
                )
            a, b = notes(before), notes(after)
            held = read_midi_score(after)[2].get("held", [])
            assert len(a) - len(b) == len(held)
            for group in ("全谱", "键盘"):
                ref, x, y = [[n for n in ns if group == "全谱" or n[3] == 0] for ns in (truth, a, b)]
                w.writerow(
                    [
                        song,
                        group,
                        len(ref),
                        len(x),
                        len(y),
                        measure(ref, x)[1],
                        measure(ref, y)[1],
                        measure(ref, x)[0],
                        measure(ref, y)[0],
                        measure(ref, x, True, True)[0],
                        measure(ref, y, True, True)[0],
                    ]
                )
            f.flush()


if __name__ == "__main__":
    run()
