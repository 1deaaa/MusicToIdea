"""仅替换鼓分离结果。转谱仍走同一套鼓件识别与合谱前处理。"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from safetensors.torch import load_file

from core.midi.schema import MasterTempoGrid
from core.midi_pipeline import transcribe_stem_to_midi
from core.model_catalog import get_model_status
from core.subroformer import _vocals
from core.vendor.subroformer.model import SBRoformer
from review.bench1215.score import measure, notes, root


class DrumView(torch.nn.Module):
    """官方模型顺序为人声、贝斯、鼓、其他，沿用项目相同分窗。"""

    def __init__(self):
        super().__init__()
        st = get_model_status("subroformer_base", "models")
        self.net = SBRoformer(**json.loads(st.spec.companion_files[0][3]))
        self.net.load_state_dict(load_file(str(st.ckpt_path)))

    def forward(self, x):
        return self.net(x)[:, 2:3]


def run(dest):
    dest.mkdir()
    model = DrumView().cuda().eval()
    with (dest / "results.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["曲号", "方法", "参考", "输出", "命中", "F1", "耗时"])
        for folder in sorted((root / "blind-test").glob("Track*")):
            src = root / "challenge"
            ref = [n for n in notes(folder / "all_src.mid", 45, 60) if n[3] == -1]
            sw, sr = sf.read(next((src / "default" / folder.name).rglob("*_(Drums).wav")), dtype="float32")
            mix, rate = sf.read(src / (folder.name + ".wav"), dtype="float32")
            assert sr == rate == 44100
            if mix.ndim == 1:
                mix = np.repeat(mix[:, None], 2, axis=1)
            if sw.ndim == 1:
                sw = np.repeat(sw[:, None], 2, axis=1)
            t = time.monotonic()
            pred = _vocals(
                model, soxr.resample(mix, sr, 48000), 4, "cuda", torch.bfloat16, lambda: None, lambda _: None
            )
            sub = soxr.resample(pred, 48000, sr)[: len(sw)]
            print("Base", time.monotonic() - t)
            for key, data in [("SW", sw), ("Base", sub), ("SW+Base", (sw + sub) / 2)]:
                t = time.monotonic()
                wav = dest / (folder.name + key + ".wav")
                sf.write(wav, data, sr, subtype="FLOAT")
                out = wav.with_suffix(".mid")
                transcribe_stem_to_midi(
                    audio_path=wav,
                    stem_role="drums",
                    out_midi_path=out,
                    models_dir=Path("models"),
                    base_dir=Path.cwd(),
                    tempo_grid=MasterTempoGrid(),
                    log_cb=print,
                )
                hyp = [n for n in notes(out) if n[3] == -1]
                score, hits, _ = measure(ref, hyp)
                w.writerow(
                    [folder.name, key, len(ref), len(hyp), hits, score, round(time.monotonic() - t, 2)]
                )
                f.flush()


if __name__ == "__main__":
    run(Path("output/rank1215/drumcompare"))
