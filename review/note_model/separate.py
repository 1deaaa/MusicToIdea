"""将同一数据划分中的片段按指定顺序批处理，调用产品的两种分离器。"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from core.pipeline import SeparationRunner


def join_batch(files, dest):
    rows = []
    with sf.SoundFile(dest / "joined.wav", "x", 44100, 2, subtype="PCM_24") as out:
        for path in files:
            if path.suffix == ".npz":
                with np.load(path) as data:
                    y = soxr.resample(data["audio"], 16000, 44100)[:, None]
            else:
                y, sr = sf.read(path, dtype="float32", always_2d=True)
                if sr != 44100:
                    raise ValueError(f"需要 44100 Hz 文件 {path}")
            if y.shape[1] == 1:
                y = np.repeat(y, 2, axis=1)
            out.write(np.zeros((44100 * 3, 2), np.float32))
            rows.append([str(path.resolve()), out.tell(), len(y)])
            out.write(y)
    (dest / "index.json").write_text(json.dumps(rows), encoding="utf8")


def run(files, dest, repo):
    if not files:
        raise ValueError("请提供模拟样本或实录")
    if len({f.stem for f in files}) != len(files):
        raise ValueError("同批次样本名须唯一")
    if len({f.suffix for f in files}) != 1:
        raise ValueError("不同来源请分批处理")
    dest.mkdir(parents=True, exist_ok=False)
    join_batch(files, dest)
    runner = SeparationRunner(repo, repo / "models")
    source = dest / "joined.wav"
    for role, model in (("wind", "wind_mega53"), ("strings", "bowed_strings")):
        path = runner._run_single_stem_with_optional_tta(
            model_id=model,
            primary_stem=role,
            output_basename=dest.name + "_" + role,
            input_file=source,
            stage_dir=dest,
            overlap=2,
            use_autocast=True,
            low_vram_mode=False,
            segment_size_override=0,
            use_tta=False,
            log_cb=print,
        )
        info = sf.info(path)
        if info.samplerate != 44100 or info.frames != sf.info(source).frames:
            raise ValueError("分离结果时间轴与原声不同")
        path.rename(dest / (role + ".wav"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    run(args.files, args.dest.resolve(), Path(__file__).resolve().parents[2])
