"""定位仅靠重分配能修复多少参考声部。参考轨仅用于评测。"""
import csv
from collections import Counter

from core.m2i.parts import _index
from review.bench1215.score import measure
from scripts.palette_metrics import inputs, aligned, root, songs, read_midi_score, links, labels


def note_rows(tracks, warp=float):
    return [(warp(n.start), warp(n.end), n.pitch, tr.program // 8, n.velocity)
            for tr in tracks if not tr.is_drum and not tr.default_muted for n in tr.notes]


def run():
    with (root / "归属差距.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["曲目", "路线", "模式", "参考音色帧", "正确", "同音错轨", "仅保留其他齐奏",
                         "音高缺失", "相邻跳变", "两端都错", "目标轨不存在", "另一版连续", "另一版连续且正确",
                         "起音", "含尾", "同族起音", "同族含尾"])
        for song in songs:
            audio, ref = inputs(song)
            warp = aligned(song, audio, ref)
            truth = _index(ref, warp, 0, float("inf"))[0]
            pairs = links(ref, warp)
            reference = note_rows(ref, warp)
            outputs = {}
            for route in ("分轨", "速写"):
                for mode in ("自动", "锁定"):
                    folder = root / route / song / mode
                    tracks = read_midi_score(folder / (folder / "完成.txt").read_text(encoding="utf8"))[0]
                    outputs[route, mode] = tracks, labels(pairs, tracks)
            for route in ("分轨", "速写"):
                for mode in ("自动", "锁定"):
                    tracks, own = outputs[route, mode]
                    other = outputs["速写" if route == "分轨" else "分轨", mode][1]
                    active, by_gm, _ = _index(tracks, float, 0, float("inf"))
                    counts = Counter()
                    for pitch, frames in truth.items():
                        for t, expected in frames.items():
                            seen = active[pitch].get(t, set())
                            counts["正确"] += len(seen & expected)
                            key = "音高缺失" if not seen else "齐奏" if seen & expected else "错轨"
                            counts[key] += len(expected - seen)
                    jumps = [(pairs[i][2], pred) for i, pred in own.items() if pred[0] != pred[1]]
                    bridges = [i for i, (x, y) in own.items() if x != y and i in other and other[i][0] == other[i][1]]
                    row = [song, route, mode, sum(counts.values()), *[counts[k] for k in ("正确", "错轨", "齐奏", "音高缺失")],
                           len(jumps), sum(g not in p for g,p in jumps), sum(g not in by_gm for g,p in jumps),
                           len(bridges), sum(pairs[i][2] == other[i][0] for i in bridges)]
                    prediction = note_rows(tracks)
                    row.extend(measure(reference, prediction, family, offset)[0]
                               for family in (False, True) for offset in (False, True))
                    print(*row)
                    writer.writerow(row)


if __name__ == "__main__":
    run()
