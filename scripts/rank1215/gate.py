"""复用真实分轨，核对可疑钢琴音与一对一真值。"""

import csv
from pathlib import Path

from core.midi.exporter import read_midi_score
from core.midi.mix_evidence import detect_candidates, load_detector
from core.midi.residual_piano import review_piano
from core.midi_pipeline import MixReference
from core.model_catalog import get_model_status
from review.bench1215.score import measure, notes, root

dest = Path("output/rank1215")


def run():
    weights = get_model_status("dettato_notes", "models").ckpt_path
    detector = load_detector(weights)
    with (dest / "protected.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "曲号",
                "总参考",
                "主轨和其他轨键盘数",
                "暂存",
                "命中前",
                "命中后",
                "起音F1前",
                "起音F1后",
                "含尾前",
                "含尾后",
            ]
        )
        for dataset in ["tempo-test", "blind-test", "test"]:
            for p in sorted((root / dataset).glob("Track*")):
                song = p.name
                source = p / "mix.flac"
                start, length = 0, 9999
                if dataset == "tempo-test":
                    work = dest / "validation"
                    source = work / (song + ".wav")
                    files = [work / (song + s + ".mid") for s in ["piano", "other"]]
                    start, length = 60, 60
                else:
                    work = root / song / "auto"
                    if dataset == "blind-test":
                        start, length = 45, 60
                        work = root / "challenge/default" / song
                        source = root / "challenge" / (song + ".wav")
                    if not work.exists():
                        continue
                    files = [
                        next(work.rglob("*" + s + "*.mid")) for s in ["Piano_Transkun", "Other_MuScriptor"]
                    ]
                tracks = [
                    t
                    for path, role in zip(files, ("piano", "other"))
                    for t in read_midi_score(path, default_label=role)[0]
                ]
                mid, side = MixReference(source).channels

                def detect(x):
                    return (
                        list(detect_candidates(x, weights, detector=lambda: detector))
                        if x is not None
                        else []
                    )

                out, held = review_piano(tracks, detect(mid), detect(side))
                ref = [n for n in notes(p / "all_src.mid", start, length) if n[3] == 0]

                def pred(ts):
                    return [
                        (n.start, n.end, n.pitch, 0, n.velocity)
                        for t in ts
                        if not t.is_drum and t.program < 8
                        for n in t.notes
                    ]

                a, b = pred(tracks), pred(out)
                assert len(a) == len(b) + len(held)
                w.writerow(
                    [
                        song,
                        len(ref),
                        len(a),
                        len(held),
                        measure(ref, a)[1],
                        measure(ref, b)[1],
                        measure(ref, a)[0],
                        measure(ref, b)[0],
                        measure(ref, a, True, True)[0],
                        measure(ref, b, True, True)[0],
                    ]
                )
                f.flush()


if __name__ == "__main__":
    run()
