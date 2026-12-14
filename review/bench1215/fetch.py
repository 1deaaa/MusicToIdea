"""下载公开测试分轨与补充权重，校验大文件。"""

import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("output/bench1215")
HF = "https://huggingface.co/"


def curl(url):
    return subprocess.check_output(["curl.exe", "-fsSL", "--retry", "3", "--max-time", "180", url])


def fetch(job):
    url, path, digest = job
    path.parent.mkdir(exist_ok=True, parents=True)
    data = path.read_bytes() if path.exists() else curl(url)
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(path)
    if not path.exists():
        path.write_bytes(data)
    print(path, len(data), flush=True)


def jobs():
    for name in ("dettato-notes", "dettato-drums"):
        target = ROOT / "weights" / name.replace("-notes", "")
        target.mkdir(exist_ok=True, parents=True)
        for src in (Path("models/midi") / name).iterdir():
            if src.suffix in (".json", ".safetensors"):
                shutil.copyfile(
                    src, target / ("model.safetensors" if src.suffix == ".safetensors" else src.name)
                )
    for name, rev in [
        ("dettato-evidence", "5633f28ee330a48bc31bdd3f9f98bb1a71206141"),
        ("dettato-grouper", "5a94cea2329f53228d7bcf1fd6a9f8d9778cc75b"),
    ]:
        repo = "kobimusic/" + name
        for item in json.loads(curl(HF + "api/models/" + repo + "/revision/" + rev + "?blobs=true"))[
            "siblings"
        ]:
            f = item["rfilename"]
            if f in ("config.json", "model.safetensors"):
                yield (
                    HF + repo + "/resolve/" + rev + "/" + f,
                    ROOT / "weights" / name / f,
                    item.get("lfs", {}).get("sha256"),
                )
    repo = "datasets/DreamyWanderer/Slakh2100-FLAC-Redux-Reduced"
    rev = "368add9a2d203ba8a416c44dff8936e720f83704"
    print(rev)
    for i in (1876, 1877, 1878):
        for item in json.loads(curl(f"{HF}api/{repo}/tree/{rev}/data/test/Track{i:05}?recursive=true")):
            f = item["path"]
            if item["type"] == "file":
                yield (
                    f"{HF}{repo}/resolve/{rev}/{f}",
                    ROOT / f.removeprefix("data/"),
                    item.get("lfs", {}).get("oid"),
                )


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs()))
