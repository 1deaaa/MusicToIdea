"""逐条保存平台的公开提交条件与指标。"""

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path

from fetch import curl


def read(entry):
    url = f"https://mvsep.com/quality_checker/entry/{entry}"
    html = curl(url).decode()
    title = re.search("<h4[^>]*>(.*?)</h4>", html)
    info = html.partition("Algorithm info:</b>")[2].partition("<b>Metrics")[0]
    return (
        entry,
        unescape(title[1]) if title else "",
        "; ".join(re.findall(r"Metric sdr for ([^<]+)", html)),
        unescape(" ".join(re.sub("<[^>]+>", " ", info).split()))[:500],
        url,
    )


ids = [
    "10846",
    "11330",
    "10197",
    "11329",
    "11422",
    "11136",
    "11437",
    "11465",
    "10847",
    "11473",
    "11453",
    "11432",
    "10913",
    "10674",
    "11292",
    "11293",
    "11420",
    "9245",
    "11256",
    "11421",
    "9578",
    "9007",
    "10610",
    "8933",
    "10701",
    "9570",
    "8375",
    "8376",
]
with (
    ThreadPoolExecutor(4) as pool,
    Path("output/bench1215/entries.csv").open("x", encoding="utf-8-sig", newline="") as f,
):
    writer = csv.writer(f)
    writer.writerow(["编号", "提交名", "SDR", "提交条件摘录", "来源"])
    writer.writerows(pool.map(read, ids))
