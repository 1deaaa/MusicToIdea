"""在相同伴奏和 Other 母轨上，比较管乐总轨与铜管、木管专用权重。"""

import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from core.model_catalog import MODEL_SPECS
from core.pipeline import (
    SeparationRunner,
    configure_ffmpeg_env,
    project_other_stems_wiener,
)

dest = Path("output/rank1215").resolve()
base = Path("output/bench1215/challenge")
songs = ["枫丹", "至冬"]
names = ["Strings", "Wind", "Synth_Misc"]
sr = 44100


def extract(role, src):
    model = "bowed_strings" if role == "strings" else "wind_mega53"
    primary = "strings" if role == "strings" else "wind"
    spec = MODEL_SPECS[model]
    models = Path("models").resolve()
    if role not in ("strings", "wind"):
        # 仅在隔离目录重用分离器已注册的单轨接口；配置和权重均来自目标模型。
        models = dest / role
        models.mkdir(exist_ok=True)
        ckpt = dest / "models" / f"bs_mega_53stem_{role}_mvsep.ckpt"
        torch.load(ckpt, map_location="meta", weights_only=True)
        cfg = ckpt.with_name(ckpt.stem + "_config.yaml").read_text()
        assert "target_instrument: " + role in cfg
        if not (models / spec.filename).exists():
            shutil.copyfile(ckpt, models / spec.filename)
            (models / spec.yaml_filename).write_text(cfg.replace(role, "wind"))
    target = dest / "raw" / role
    path = target / (role + ".wav")
    if not path.exists():
        runner = SeparationRunner(Path.cwd(), models)
        runner._run_model_step(
            model_id=model,
            input_file=src,
            target_dir=target,
            output_format="WAV",
            overlap=4,
            use_autocast=True,
            low_vram_mode=False,
            segment_size_override=0,
            custom_output_names={primary: role},
            single_stem=primary,
            log_cb=print,
        )
    return sf.read(path, dtype="float32")[0]


def run(roles):
    configure_ffmpeg_env(Path.cwd())
    src = dest / "orchestra.wav"
    if not src.exists():
        clips = []
        for song in songs:
            path = next(Path("output/交响复核").rglob(song + "*_(Instrumental).wav"))
            x, rate = sf.read(path, start=40 * sr, frames=50 * sr, dtype="float32")
            assert rate == sr and len(x) == 50 * sr
            clips.append(x)
        sf.write(src, np.concatenate(clips), sr, subtype="FLOAT")
    waves = {role: extract(role, src) for role in roles}
    for i, song in enumerate(songs):
        out = dest / song
        out.mkdir(exist_ok=True)
        cut = slice((50 * i + 10) * sr, (50 * i + 40) * sr)
        raw = {k: v[cut] for k, v in waves.items()}

        def read(name, song=song):
            return sf.read(base / song / (name + ".wav"), dtype="float32")[0]

        other = sum(read("current_" + n) for n in names)
        candidates = {
            "control": (raw["strings"], raw["wind"]),
            "split": (raw["strings"], raw["brass"] + raw["woodwind"]),
        }
        if "bowed_strings" in raw:
            candidates["bowed"] = (raw["bowed_strings"], raw["wind"])
        for key, (strings, wind) in candidates.items():
            output = project_other_stems_wiener(other, strings, wind, reference_audio=read("mix"))
            print(song, key, np.max(abs(sum(output) - other)))
            for name, audio in zip(names, output):
                path = out / (key + "_" + name + ".wav")
                if not path.exists():
                    sf.write(path, audio, sr, subtype="FLOAT")


if __name__ == "__main__":
    run(["wind", "strings", "brass", "woodwind", *sys.argv[1:]])
