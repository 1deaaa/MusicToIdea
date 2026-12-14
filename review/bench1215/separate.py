"""在 MUSDB18 公开短样上隔离分离顺序和 SW 增广的影响。"""

import csv
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from core.pipeline import SeparationRunner, configure_ffmpeg_env

base = Path.cwd()
root = base / "output/bench1215"
out = root / "separation"
sr = 44100
roles = ["vocals", "bass", "drums", "guitar", "piano", "other"]


def prepare(out=out, selection=slice(0, 6)):
    out.mkdir(exist_ok=False)
    clips = []
    with ZipFile(root / "mus.zip") as archive:
        songs = [n for n in archive.namelist() if n.startswith("test/") and n.endswith(".mp4")][selection]
        for i, name in enumerate(songs):
            path = out / f"{i}.mp4"
            path.write_bytes(archive.read(name))
            channels = []
            for stream in range(5):
                raw = subprocess.check_output(
                    [
                        str(base / ".runtime/ffmpeg/ffmpeg.exe"),
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-map",
                        f"0:a:{stream}",
                        "-f",
                        "f32le",
                        "-ac",
                        "2",
                        "-ar",
                        str(sr),
                        "-",
                    ]
                )
                channels.append(np.frombuffer(raw, np.float32).reshape(-1, 2)[: 7 * sr])
            clips.append(np.stack(channels))
    data = np.stack(clips)
    np.save(out / "truth.npy", data)
    (out / "songs.txt").write_text("\n".join(songs), encoding="utf8")
    mix = np.concatenate([np.pad(x[0], ((sr, sr), (0, 0))) for x in clips])
    sf.write(out / "mix.wav", mix, sr, subtype="FLOAT")
    sf.write(out / "flip.wav", -mix[:, ::-1], sr, subtype="FLOAT")


def separate(out=out, variants=("leap", "direct", "flip", "cascade")):
    configure_ffmpeg_env(base)
    runner = SeparationRunner(base, base / "models")
    for variant, source in [("leap", "mix"), ("direct", "mix"), ("flip", "flip"), ("cascade", "leap/other")]:
        if variant not in variants:
            continue
        leap = variant == "leap"
        t = time.monotonic()
        runner._run_model_step(
            model_id="leap_xe" if leap else "sw_fixed",
            input_file=out / (source + ".wav"),
            target_dir=out / variant,
            output_format="WAV",
            overlap=4,
            use_autocast=True,
            low_vram_mode=False,
            segment_size_override=0,
            custom_output_names={s: s for s in (["vocals", "other"] if leap else roles)},
            log_cb=print,
        )
        print("SECONDS", variant, time.monotonic() - t)


def report():
    truth = np.load(out / "truth.npy")

    def read(folder, stem):
        wave = sf.read(out / folder / (stem + ".wav"), dtype="float32")[0]
        return wave.reshape(len(truth), -1, 2)[:, sr : sr + truth.shape[2]]

    def score(a, b):
        return [
            round(float(10 * np.log10(np.sum(x * x) / max(1e-12, np.sum((x - y) ** 2)))), 3)
            if np.mean(x * x) > 1e-7
            else ""
            for x, y in zip(a, b)
        ]

    rows = {}
    for name, idx in [("vocals", 4), ("bass", 2), ("drums", 1), ("other", 3)]:
        stems = ["other", "piano", "guitar"] if idx == 3 else [name]
        direct, flip, cascade = [sum(read(v, s) for s in stems) for v in ("direct", "flip", "cascade")]
        candidates = {"SW": direct, "SW_TTA": (direct - flip[:, :, ::-1]) / 2}
        if name == "vocals":
            candidates["Leap"] = read("leap", "vocals")
        else:
            candidates["cascade"] = cascade
        for method, pred in candidates.items():
            rows[name + "_" + method] = score(truth[:, idx], pred)
    with (out / "sdr.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rows)
        w.writerows(zip(*rows.values()))


if __name__ == "__main__":
    prepare()
    separate()
    report()
