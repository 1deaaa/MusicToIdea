"""按编号追加前四首包含至少八个速度变化且跨度超过 8% 的测试曲。"""

import io
import json
import sys

import pretty_midi
from fetch import HF, ROOT, curl, fetch

repo = "datasets/DreamyWanderer/Slakh2100-FLAC-Redux-Reduced"
rev = "368add9a2d203ba8a416c44dff8936e720f83704"
blind = "--blind" in sys.argv
count = 0
for entry in json.loads(curl(f"{HF}api/{repo}/tree/{rev}/data/test")):
    name = entry["path"].split("/")[-1]
    if name <= ("Track01913" if blind else "Track01878"):
        continue
    url = f"{HF}{repo}/resolve/{rev}/{entry['path']}/"
    raw = curl(url + "all_src.mid")
    tempos = pretty_midi.PrettyMIDI(io.BytesIO(raw)).get_tempo_changes()[1]
    if len(tempos) < 9 or max(tempos) / min(tempos) < 1.08:
        continue
    folder = ROOT / ("blind-test" if blind else "tempo-test") / name
    for item in json.loads(curl(f"{HF}api/{repo}/tree/{rev}/{entry['path']}")):
        f = item["path"].split("/")[-1]
        if f in ("mix.flac", "all_src.mid"):
            fetch((url + f, folder / f, item.get("lfs", {}).get("oid")))
    count += 1
    if count == 4:
        break
