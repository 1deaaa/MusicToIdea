"""对未用于发现重复钢琴现象的四首歌曲，固定取 60 至 120 秒验证专轨与残轨。"""

import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from core.midi.mix_evidence import detect_candidates, load_detector
from core.midi.schema import MasterTempoGrid
from core.midi_pipeline import MixReference, transcribe_stem_to_midi
from core.model_catalog import get_model_status
from core.pipeline import SeparationRunner, configure_ffmpeg_env
from review.bench1215.score import measure, notes, root


def run():
    dest = Path("output/rank1215/validation").resolve()
    dest.mkdir()
    configure_ffmpeg_env(Path.cwd())
    folders = sorted((root / "tempo-test").glob("Track*"))
    runner = SeparationRunner(Path.cwd(), Path.cwd() / "models")
    src = dest / "mix.wav"
    sr = 44100
    parts = []
    for p in folders:
        x, rate = sf.read(p / "mix.flac", start=55 * sr, frames=70 * sr, dtype="float32", always_2d=True)
        assert rate == sr and len(x) == 70 * sr
        parts.append(x)
    sf.write(src, np.concatenate(parts), sr, subtype="FLOAT")
    runner._run_model_step(
        model_id="sw_fixed",
        input_file=src,
        target_dir=dest / "sw",
        output_format="WAV",
        overlap=4,
        use_autocast=True,
        low_vram_mode=False,
        segment_size_override=0,
        custom_output_names={s: s for s in ("bass", "drums", "other", "piano", "guitar", "vocals")},
        log_cb=print,
    )
    weights = get_model_status("dettato_notes", "models").ckpt_path
    detector = load_detector(weights)
    with (dest / "check.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["曲号", "来源", "钢琴数", "原声支持", "真值同族", "真值任意族", "参考数", "独立命中"])
        for i, folder in enumerate(folders):
            original = dest / (folder.name + ".wav")
            sf.write(original, parts[i][5 * sr : 65 * sr], sr, subtype="FLOAT")
            ref = MixReference(original)
            candidates = [
                (n.start, n.end, n.pitch, 0, 0)
                for channel in ref.channels
                if channel is not None
                for n in detect_candidates(channel, weights, detector=lambda: detector)
            ]
            truth = [n for n in notes(folder / "all_src.mid", 60, 60) if n[3] >= 0]
            primary = []
            for role in ("piano", "other"):
                wave = dest / (folder.name + role + ".wav")
                x, rate = sf.read(
                    dest / "sw" / (role + ".wav"), start=(70 * i + 5) * sr, frames=60 * sr, dtype="float32"
                )
                sf.write(wave, x, rate, subtype="FLOAT")
                out = wave.with_suffix(".mid")
                transcribe_stem_to_midi(
                    audio_path=wave,
                    stem_role=role,
                    out_midi_path=out,
                    models_dir=Path("models"),
                    base_dir=Path.cwd(),
                    tempo_grid=MasterTempoGrid(),
                    reference_mix_path=ref,
                    log_cb=print,
                )
                pred = [n for n in notes(out) if n[3] == 0]
                w.writerow(
                    [
                        folder.name,
                        role,
                        len(pred),
                        measure(candidates, pred)[1],
                        measure(truth, pred)[1],
                        measure(truth, pred, False)[1],
                        sum(n[3] == 0 for n in truth),
                        measure(truth, primary + pred)[1] - measure(truth, primary)[1],
                    ]
                )
                f.flush()
                primary = pred


if __name__ == "__main__":
    run()
