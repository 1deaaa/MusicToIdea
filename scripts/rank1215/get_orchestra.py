"""仅在独立实验目录取得铜管、木管和弓弦候选，校验公开仓库文件指纹。"""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

repo = "noblebarkrr/BS-Roformer-MVSep-Mega-53-stems"
rev = "0677941f9cdfd891a6bc3336229244e197035327"
dest = Path("output/rank1215/models")
dest.mkdir(exist_ok=True)


def get(url):
    return subprocess.check_output(["curl.exe", "-fsSL", "--retry", "2", "--max-time", "200", url])


def download(item):
    path = item["rfilename"]
    name = path.split("/")[-1]
    if name not in {
        f"bs_mega_53stem_{stem}_mvsep{suffix}"
        for stem in ["woodwind", "brass", "bowed_strings"]
        for suffix in [".ckpt", "_config.yaml"]
    }:
        return
    target = dest / name
    data = (
        target.read_bytes() if target.exists() else get(f"https://huggingface.co/{repo}/resolve/{rev}/{path}")
    )
    expected = item.get("lfs", {}).get("sha256")
    if len(data) != item["size"] or expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(path)
    if not target.exists():
        target.write_bytes(data)
    print(name, len(data), hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                download,
                json.loads(get(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"))[
                    "siblings"
                ],
            )
        )
