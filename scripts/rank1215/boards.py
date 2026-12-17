"""获取公开榜同项排名，保留原始页，排除原始分轨对照。"""

import csv
import html
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path("output/rank1215")


def board(key):
    multi = key in ("bass", "drums", "other", "vocals", "instrum")
    url = "https://mvsep.com/quality_checker/" + (
        "multisong_leaderboard?sort=" + key if multi else "leaderboard/" + key
    )
    if key == "lead_back_vocals":
        url += "?sort=lead"
    rows = []
    count = 0
    for i in range(1, 13):
        page = url + (("&" if "?" in url else "?") + "page=" + str(i) if i > 1 else "")
        data = root / f"{key}-{i}.html"
        if not data.exists():
            raw = subprocess.check_output(["curl.exe", "-fsSL", "--retry", "2", "--max-time", "35", page])
            data.write_bytes(raw)
        s = data.read_text(encoding="utf8")
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", s, re.DOTALL):
            cells = [
                html.unescape(re.sub("<[^>]*>", "", td)).strip()
                for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.DOTALL)
            ]
            if len(cells) < 6 or not cells[0].isdigit() or not cells[1].isdigit():
                continue
            if "Original stems" in cells[2]:
                continue
            if int(cells[0]) != count + (5 if multi else 1):
                raise ValueError(f"{page} 排名不连续，请检查榜单格式或对照项变化")
            count += 1
            rows.append([key, count, *cells[:3], " / ".join(cells[5:]), page])
        target = "10846" if key in ("vocals", "instrum") else "10847"
        if (
            (multi and any(row[3] == target for row in rows))
            or 'rel="next"' not in s
            or (not multi and i >= 4)
        ):
            break
    print(key, len(rows), rows[:1], flush=True)
    return rows


if __name__ == "__main__":
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        results = list(
            pool.map(
                board,
                [
                    "bass",
                    "drums",
                    "other",
                    "vocals",
                    "instrum",
                    "wind",
                    "strings",
                    "guitar",
                    "piano",
                    "lead_back_vocals",
                ],
            )
        )
    with (root / "ranks.csv").open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(["分项", "算法名次", "页面名次", "编号", "名称", "平台各项得分", "页面"])
        for group in results:
            w.writerows(group)
