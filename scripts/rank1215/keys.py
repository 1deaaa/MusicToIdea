"""比较总谱内钢琴专轨与其他残轨的钢琴音，逐轨检查原声支持。"""

import csv
from pathlib import Path

import pretty_midi

from core.midi.exporter import decode_track_name
from core.midi.mix_evidence import detect_candidates, load_detector
from core.midi_pipeline import MixReference
from core.model_catalog import get_model_status
from review.bench1215.score import measure, notes, root


def probe():
    dest = Path("output/rank1215")
    weights = get_model_status("dettato_notes", "models").ckpt_path
    detector = load_detector(weights)
    with (dest / "keyboard.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["曲号", "轨道", "音色", "音数", "原声支持", "真值同族", "真值任意族", "全谱同族", "去本轨后同族"]
        )
        for sub in ["blind-test", "test"]:
            for folder in sorted((root / sub).glob("Track*")):
                song = folder.name
                short = sub == "blind-test"
                path = root / "challenge/default" / song if short else root / song / "auto"
                if not path.exists():
                    continue
                midi = next(path.rglob("*Full_Score*.mid"))
                ref = [
                    n
                    for n in notes(folder / "all_src.mid", 45 if short else 0, 60 if short else float("inf"))
                    if n[3] >= 0
                ]
                original = root / "challenge" / (song + ".wav") if short else folder / "mix.flac"
                mid, side = MixReference(original).channels
                detected = [
                    (n.start, n.end, n.pitch, 0, 0)
                    for wave in (mid, side)
                    if wave is not None
                    for n in detect_candidates(wave, weights, detector=lambda: detector)
                ]
                tracks = [
                    t
                    for t in pretty_midi.PrettyMIDI(str(midi)).instruments
                    if not t.is_drum and t.program < 8
                ]
                target = [n for n in ref if n[3] == 0]
                for tr in tracks:

                    def make(track):
                        return [(n.start, n.end, n.pitch, 0, n.velocity) for n in track.notes]

                    pred = make(tr)
                    others = [n for other in tracks if other != tr for n in make(other)]
                    w.writerow(
                        [
                            song,
                            decode_track_name(tr.name),
                            tr.program,
                            len(pred),
                            measure(detected, pred)[1],
                            measure(ref, pred)[1],
                            measure(ref, pred, False)[1],
                            measure(target, pred + others)[0],
                            measure(target, others)[0],
                        ]
                    )
                    f.flush()


if __name__ == "__main__":
    probe()
