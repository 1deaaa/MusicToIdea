"""下载并校验独立评测用的上游实现，生产路径不依赖这些文件。"""

import hashlib
import shutil
import sys
from zipfile import ZipFile

from core.model_catalog import MODEL_SPECS, get_model_status
from review.bench1215.fetch import ROOT, fetch

base = ROOT / "challenge"
base.mkdir(exist_ok=True, parents=True)


def extract(archive, member, target):
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with archive.open(member) as source, target.open("xb") as out:
        shutil.copyfileobj(source, out)


def sub():
    rev = "adb2424e99b00393602f365a22a3ed831fc276fe"
    fetch(("https://codeload.github.com/ArchiMickey/SubRoformer/zip/" + rev, base / "official.zip", None))
    with ZipFile(base / "official.zip") as z:
        if z.comment.decode() != rev:
            raise ValueError("源码版本不匹配")
        for f in z.namelist():
            if f.startswith("SubRoformer-" + rev + "/subroformer/") and f.endswith((".py", ".yaml")):
                target = base / "SubRoformer-main" / f.split("/", 1)[1]
                if not target.resolve().is_relative_to((base / "SubRoformer-main").resolve()):
                    raise ValueError(f)
                extract(z, f, target)
    spec = MODEL_SPECS["subroformer_base"]
    original = get_model_status(spec.model_id, "models").ckpt_path
    if hashlib.sha256(original.read_bytes()).hexdigest() != spec.sha256:
        raise ValueError(original)
    dest = base / "base.safetensors"
    if not dest.exists():
        shutil.copyfile(original, dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != spec.sha256:
        raise ValueError(dest)
    fetch(
        (
            spec.global_urls[0].replace("_ema_fp16", "_ema_perceptual_finetuned_200000_fp16"),
            base / "base_perceptual_finetuned_200000.safetensors",
            "c0ac06e4a16ce7e765ea6622b7d58bfa58957a03cab0fc42b15387a399c6c177",
        )
    )


def sod():
    fetch(
        (
            "https://github.com/repertorium/SynthSOD-Baseline/releases/download/pretrained-models/SynthSOD-Baseline-pretrained-models.zip",
            base / "sod.zip",
            "52ce6c91a6222df07878bb369b1518c0aaf98379e3a5219434fd4d1c8623ed1e",
        )
    )
    fetch(
        (
            "https://raw.githubusercontent.com/asteroid-team/asteroid/master/asteroid/models/x_umx.py",
            base / "xumx.py",
            "d1a6481ec21a0f328e93dbcd9e0bc516fdb6dc5e333958e99aa4ecced2b9672b",
        )
    )
    with ZipFile(base / "sod.zip") as z:
        for group in ("brass", "strings", "woodwinds"):
            member = f"exp/train_xumx_synthsod_{group}/best_model.pth"
            extract(z, member, base / member)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {"sod": sod, "sub": sub}[arg]()
