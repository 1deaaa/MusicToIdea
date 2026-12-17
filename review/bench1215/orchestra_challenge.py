"""复用 SynthSOD 的四声部 X-UMX 结构，按乐器族合成候选。仅在独立评测进程中运行。"""

from pathlib import Path

import numpy as np
import torch

ROOT = Path("output/bench1215/challenge")


def scalar(dtype, value):
    if dtype != np.dtype("int64"):
        raise ValueError(dtype)
    return np.frombuffer(value, dtype=dtype, count=1)[0]


def encode(data, codec):
    if codec != "latin1":
        raise ValueError(codec)
    return data.encode("latin1")


def load(group):
    scalar.__module__ = "numpy.core.multiarray"
    encode.__module__ = "_codecs"
    torch.serialization.add_safe_globals(
        [scalar, encode, np.dtype, type(np.dtype("int64")), torch.torch_version.TorchVersion]
    )
    path = ROOT / "exp" / f"train_xumx_synthsod_{group}" / "best_model.pth"
    return torch.load(path, map_location="cpu", weights_only=True)


def prepare():
    import hashlib

    import soundfile as sf

    from core.midi_pipeline import load_audio_resampled
    from core.pipeline import project_other_stems_wiener

    src = ROOT / "xumx.py"
    if (
        hashlib.sha256(src.read_bytes()).hexdigest()
        != "d1a6481ec21a0f328e93dbcd9e0bc516fdb6dc5e333958e99aa4ecced2b9672b"
    ):
        raise ValueError("请先核对上游 X-UMX 版本")
    code = (
        src.read_text(encoding="utf8")
        .replace("from .base_models import BaseModel", "BaseModel = nn.Module")
        .replace("super().__init__(sample_rate)", "super().__init__()")
    )
    (ROOT / "local_xumx.py").write_text(code, encoding="utf8")
    from local_xumx import XUMX

    torch.set_num_threads(4)
    sr = 44100
    models = {}
    for group in ["strings", "woodwinds", "brass"]:
        d = load(group)
        d["model_args"]["return_time_signals"] = True
        model = XUMX(**d["model_args"])
        model.load_state_dict(d["state_dict"])
        models[group] = model.eval()
    for song in ["枫丹", "至冬"]:
        target = ROOT / song
        target.mkdir(exist_ok=True)
        source = next(Path("output").glob(song + "*.flac"))
        audio = load_audio_resampled(source, target_sr=sr, mono=False)[50 * sr : 80 * sr]
        baseline = {}
        for name in ["Strings", "Wind", "Synth_Misc"]:
            path = next(Path("output/交响复核").rglob(song + "*_(" + name + ").wav"))
            baseline[name] = sf.read(path, start=50 * sr, frames=30 * sr, dtype="float32")[0]
            sf.write(target / ("current_" + name + ".wav"), baseline[name], sr, subtype="FLOAT")
        separated = {}
        with torch.inference_mode():
            for group, net in models.items():
                _, w = net(torch.tensor(audio.mean(1))[None, None, :])
                separated[group] = w[:, 0, 0].sum(0).numpy()
                print(song, group, w.shape)
        diag = {}
        result = project_other_stems_wiener(
            sum(baseline.values()),
            separated["strings"],
            separated["woodwinds"] + separated["brass"],
            reference_audio=audio,
            diagnostics_out=diag,
        )
        print(diag)
        for name, wave in zip(baseline, result):
            sf.write(target / ("sod_" + name + ".wav"), wave, sr, subtype="FLOAT")


def compare(root=ROOT, variants=("current", "sod"), report="orchestral.csv"):
    import csv
    import time

    import soundfile as sf

    from core.m2i.parts import compare_parts, resolve_staves
    from core.m2i.reference import align_reference, compare_scores
    from core.midi.exporter import merge_midi_files, read_midi_score
    from core.midi_pipeline import (
        MixReference,
        estimate_audio_master_tempo,
        load_audio_resampled,
        make_score_reviewer,
        transcribe_stem_to_midi,
    )
    from core.pipeline import configure_ffmpeg_env

    base = Path.cwd()
    models = base / "models"
    configure_ffmpeg_env(base)
    with (root / report).open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["录音", "分离器", "合谱前后", "管乐同音色", "弦乐同音色", "音高持续", "耗时"])
        for song in ["枫丹", "至冬"]:
            source = next(Path("output").glob(song + "*.flac"))
            original = read_midi_score(Path.home() / "Downloads" / (song + "交响乐-成品.mid"))[0]
            warp, _ = align_reference(original, source)
            truth, _ = resolve_staves(original)
            target = root / song
            mix = target / "mix.wav"
            sr = 44100
            sf.write(
                mix,
                load_audio_resampled(source, target_sr=sr, mono=False)[50 * sr : 80 * sr],
                sr,
                subtype="FLOAT",
            )
            ref = MixReference(mix, base)
            grid = estimate_audio_master_tempo(mix, reference=ref, models_dir=models, base_dir=base)

            def shifted(t, warp=warp):
                return warp(t) - 50

            for variant in variants:
                paths = {}
                midis = []
                start = time.monotonic()
                for name in ["Wind", "Strings", "Synth_Misc"]:
                    audio = target / (variant + "_" + name + ".wav")
                    role = name.lower()
                    paths[role] = audio
                    out = audio.with_suffix(".mid")
                    if not out.exists():
                        transcribe_stem_to_midi(
                            audio_path=audio,
                            stem_role=role,
                            out_midi_path=out,
                            models_dir=models,
                            base_dir=base,
                            tempo_grid=grid,
                            reference_mix_path=ref,
                            log_cb=print,
                        )
                    midis.append((role, out))
                raw = [tr for _, p in midis for tr in read_midi_score(p)[0]]
                merged = merge_midi_files(
                    midis,
                    target / (variant + "_merged.mid"),
                    tempo_grid=grid,
                    stem_audio_paths=paths,
                    mix_audio_path=mix,
                    prepared_stems=True,
                    score_reviewer=make_score_reviewer(mix, models, base, print, lambda: None, reference=ref),
                )
                for step, tracks in (("前", raw), ("后", read_midi_score(merged)[0])):
                    rows = compare_parts(truth, tracks, shifted, start=1, end=29)["summary"]
                    groups = []
                    for codes in (range(56, 80), [40, 41, 42, 43, 44, 45, 48, 49]):
                        selected = [r for r in rows if r["program"] in codes]
                        count = sum(r["reference"] + r["estimate"] for r in selected)
                        groups.append(
                            round(200 * sum(r["matched"] for r in selected) / count, 2) if count else None
                        )
                    pitch = compare_scores(truth, tracks, shifted, start=1, end=29)["pitch_activity"]["f1"]
                    writer.writerow([song, variant, step, *groups, pitch, round(time.monotonic() - start, 2)])
                    f.flush()


if __name__ == "__main__":
    compare()
