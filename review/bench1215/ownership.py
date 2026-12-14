"""检查同度齐奏完整保留率与键盘吉他之间的单向混淆。"""

import csv
import sys
from collections import defaultdict

from score import notes, root


def ownership(ref, hyp):
    def nearby(events):
        grouped = defaultdict(list)
        for t, _, pitch, family, _ in events:
            if family >= 0:
                grouped[pitch].append((t, family))
        return grouped

    ref_index = nearby(ref)
    hyp_index = nearby(hyp)
    unison = kept = guitar = piano = gp = pg = 0
    for pitch, rows in ref_index.items():
        last = -1
        for t, _ in rows:
            if t - last <= 0.035:
                continue
            last = t
            truth = {f for s, f in rows if abs(s - t) <= 0.035}
            found = {f for s, f in hyp_index[pitch] if abs(s - t) <= 0.05}
            if len(truth) > 1:
                unison += 1
                kept += int(truth <= found)
            elif truth == {3}:
                guitar += 1
                gp += int(0 in found and 3 not in found)
            elif truth == {0}:
                piano += 1
                pg += int(3 in found and 0 not in found)
    return [unison, kept, guitar, gp, piano, pg]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["曲目", "路线", "跨族同度", "全保留", "单独吉他", "有钢琴无吉他", "单独钢琴", "有吉他无钢琴"]
    )
    for song in ("Track01877", "Track01878"):
        truth = notes(root / "test" / song / "all_src.mid")
        for name in ("auto", "mu", "det", "fast"):
            path = next((root / song / name).rglob("*Full_Score*.mid" if name == "auto" else "*.mid"), None)
            if path:
                writer.writerow([song, name, *ownership(truth, notes(path))])
