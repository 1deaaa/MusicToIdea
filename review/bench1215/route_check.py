"""复核分轨与速写的误报、漏音、同度保留和共同正确音的力度。"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ownership import ownership
from score import measure, notes, root

base = root / "challenge"


def render(dest):
    from core.pipeline import DirectMidiConfig, SeparationRunner

    dest.mkdir(parents=True)
    inputs = tuple((base / (d.name + ".wav")).resolve() for d in sorted((root / "blind-test").glob("Track*")))
    runner = SeparationRunner(Path.cwd(), Path.cwd() / "models")
    runner.run_direct_midi_batch(
        DirectMidiConfig("dettato", inputs, dest.resolve()), lambda s: print(s, file=sys.stderr)
    )


def index(events):
    result = defaultdict(list)
    for t, _, pitch, family, velocity in events:
        result[pitch, family].append((t, velocity))
    return result


def compare(folder, dest):
    song = folder.name
    truth = notes(folder / "all_src.mid", 45, 60)
    paths = [
        next((base / "default" / song).rglob("*Full_Score*.mid")),
        next((dest / song).rglob("*dettato*.mid")),
    ]
    ref, *versions = [[n for n in events if n[3] >= 0] for events in (truth, *map(notes, paths))]
    onsets = defaultdict(list)
    for t, _, pitch, *_ in ref:
        onsets[pitch].append(t)
    rows = []
    for pred in versions:
        pitch = measure(ref, pred, False)[1]
        correct = measure(ref, pred)[1]
        windows, kept, *_ = ownership(ref, pred)
        rows.append(
            Counter(
                参考=len(ref),
                输出=len(pred),
                音高命中=pitch,
                多出=len(pred) - pitch,
                附近无同音=sum(not any(abs(t - s) <= 0.05 for s in onsets[p]) for t, _, p, *_ in pred),
                漏掉=len(ref) - pitch,
                同族命中=correct,
                齐奏窗口=windows,
                齐奏完整=kept,
                共同音=0,
                力度误差和=0,
                独有正确音=0,
            )
        )
    origin, a, b = map(index, (ref, *versions))
    for key, events in origin.items():
        for t, vel in events:
            # 排除同族同键密集重拨与多候选，避免把相邻音的力度拿来对比。
            if sum(abs(s - t) <= 0.1 for s, _ in events) != 1:
                continue
            found = [[v for s, v in table[key] if abs(s - t) <= 0.05] for table in (a, b)]
            for i, row in enumerate(rows):
                if all(len(v) == 1 for v in found):
                    row["共同音"] += 1
                    row["力度误差和"] += abs(found[i][0] - vel)
                elif len(found[i]) == 1 and not found[1 - i]:
                    row["独有正确音"] += 1
    return rows


def report(dest):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    totals = [Counter(), Counter()]

    def emit(song, rows):
        for name, row in zip(("分轨", "速写"), rows):
            writer.writerow(
                [
                    song,
                    name,
                    *row.values(),
                    round(row["力度误差和"] / row["共同音"], 2) if row["共同音"] else "",
                ]
            )

    for folder in sorted((root / "blind-test").glob("Track*")):
        pair = compare(folder, dest)
        if not totals[0]:
            writer.writerow(["曲目", "路线", *pair[0], "共同音力度MAE"])
        emit(folder.name, pair)
        for total, row in zip(totals, pair):
            total.update(row)
    emit("合计", totals)


if __name__ == "__main__":
    dest = base / "route-check"
    if "--run" in sys.argv:
        dest = Path(sys.argv[sys.argv.index("--run") + 1])
        render(dest)
    report(dest)
