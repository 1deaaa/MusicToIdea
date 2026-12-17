"""把同族音色归并后评测，区分错分音色与缺音；生成同音源试听。"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

from core.m2i.parts import compare_parts, resolve_staves
from core.m2i.reference import align_reference
from core.midi.exporter import read_midi_score

dest = Path("output/rank1215")


def family(tracks):
    def group(p):
        if p in (40, 41, 42, 43, 44, 45, 48, 49):
            return 48
        if 56 <= p < 80:
            return 73
        return p

    return [replace(t, program=group(t.program)) for t in tracks]


def evaluate():
    with (dest / "family.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["录音", "分离器", "弦乐族", "管乐族"])
        for name in ("枫丹", "至冬"):
            source = next(Path("output").glob(name + "*.flac"))
            original = read_midi_score(Path.home() / "Downloads" / (name + "交响乐-成品.mid"))[0]
            warp, _ = align_reference(original, source)
            ref = family(resolve_staves(original)[0])
            for variant in ("control", "split", "bowed"):
                pred = family(read_midi_score(dest / name / (variant + "_merged.mid"))[0])
                parts = compare_parts(ref, pred, lambda t, warp=warp: warp(t) - 50, start=1, end=29)[
                    "summary"
                ]
                scores = {
                    p["program"]: round(200 * p["matched"] / (p["reference"] + p["estimate"]), 2)
                    for p in parts
                }
                writer.writerow([name, variant, scores.get(48), scores.get(73)])


def audio():
    sys.path.append("output/bench1215/lib")
    from review.bench1215.listen import listen

    for name in ("枫丹", "至冬"):
        folder = dest / name
        if not (folder / "对照.wav").exists():
            listen(
                str((folder / "对照").resolve()),
                folder / "mix.wav",
                [folder / (v + "_merged.mid") for v in ("control", "split", "bowed")],
                7,
            )


if __name__ == "__main__":
    evaluate()
    audio()
