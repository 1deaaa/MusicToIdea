"""汇总留出测试，分别报告乐器族、旋律时值和鼓件。"""

import csv
import re

from review.bench1215.score import measure, notes, root

base = root / "challenge"


def report():
    parts = {
        "全谱": lambda n: True,
        "有调": lambda n: n[3] != -1,
        "拨弦": lambda n: n[3] in (3, 4),
        "鼓": lambda n: n[3] == -1,
        "踩镲": lambda n: n[3] == -1 and n[2] in (42, 44, 46),
        "钢琴": lambda n: n[3] == 0,
    }
    with (base / "quality.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "路线",
                "曲号",
                "分项",
                "参考数",
                "预测数",
                "音高起音F1",
                "同族起音F1",
                "加音尾F1",
                "同族命中",
                "严格命中",
                "同族力度MAE",
                "秒",
                "主进程GiB",
            ]
        )
        for mode in ["before", "after", "default", "guarded"]:
            if not (base / (mode + ".log")).exists():
                continue
            log = (base / (mode + ".log")).read_text(encoding="utf-8")
            totals = {key: [0] * 5 for key in parts}
            for name, elapsed, peak in re.findall(r"TIME (Track\d+) " + mode + r" ([\d.]+) ([\d.]+)", log):
                truth = notes(root / "blind-test" / name / "all_src.mid", 45, 60)
                pred = notes(next((base / mode / name).rglob("*Full_Score*.mid")))
                for key, pick in parts.items():
                    ref = [n for n in truth if pick(n)]
                    hyp = [n for n in pred if pick(n)]
                    pitch = measure(ref, hyp, False)
                    onset = measure(ref, hyp)
                    off = measure(ref, hyp, True, True)
                    row = [len(ref), len(hyp), pitch[1], onset[1], off[1]]
                    totals[key] = [a + b for a, b in zip(totals[key], row)]
                    writer.writerow(
                        [
                            mode,
                            name,
                            key,
                            *row[:2],
                            pitch[0],
                            onset[0],
                            off[0],
                            *row[3:],
                            onset[2],
                            round(float(elapsed), 2),
                            round(float(peak), 3),
                        ]
                    )
            for key, (r, h, p, n, o) in totals.items():
                if r + h:
                    data = [
                        mode,
                        "微平均",
                        key,
                        r,
                        h,
                        *[round(200 * i / (r + h), 2) for i in [p, n, o]],
                        n,
                        o,
                    ]
                    writer.writerow(data + ["", "", ""])
                    print(*data)


if __name__ == "__main__":
    report()
