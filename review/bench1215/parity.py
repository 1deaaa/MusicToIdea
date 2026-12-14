"""对照官方输出和内置轻量推理路径。"""

import numpy as np
import soundfile as sf

from core.model_catalog import get_model_status
from core.subroformer import separate
from review.bench1215.score import Path, root

base = root / "challenge"
src = root / "separation/mix.wav"
dest = base / "local"
separate(
    src,
    Path.cwd(),
    get_model_status("subroformer_base", "models").ckpt_path,
    dest,
    {"vocals": "vocals", "other": "other"},
    4,
    True,
    lambda: None,
    print,
)


def read(f):
    return sf.read(f)[0]


v = read(dest / "vocals.wav")
print("人声最大误差", np.max(np.abs(read(base / "base/mus/vocals.wav") - v)))
print("重建最大误差", np.max(np.abs(read(src) - read(dest / "other.wav") - v)))
