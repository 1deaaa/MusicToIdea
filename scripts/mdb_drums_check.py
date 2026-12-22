"""用 MDB Drums 独立鼓轨和 SW-Fixed 分离鼓轨核验镲片改判与逐击保护。"""

import argparse
import csv
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from core.midi.schema import MasterTempoGrid
from core.midi_pipeline import transcribe_stem_to_midi
from core.pipeline import SeparationRunner, configure_ffmpeg_env
from scripts.cymbal_gap import baseline_cymbals
from scripts.rank1215.cymbal_check import evaluation, events


CLASSES = {"Crash": ("CRC", "CHC", "SPC"), "Ride": ("RDC", "RDB"), "踩镲": ("CHH", "OHH", "PHH")}


def _transcribe(source, destination, baseline):
    with baseline_cymbals() if baseline else nullcontext():
        transcribe_stem_to_midi(
            audio_path=source, stem_role="drums", out_midi_path=destination, models_dir=Path("models"),
            base_dir=Path.cwd(), tempo_grid=MasterTempoGrid(), log_cb=print,
        )
    return events(destination)


def _separated(runner, mix, folder):
    if not (folder / "drums.wav").exists():
        runner._run_model_step(
            model_id="sw_fixed", input_file=mix, target_dir=folder, output_format="WAV", overlap=4,
            use_autocast=True, low_vram_mode=False, segment_size_override=0,
            custom_output_names={s: s for s in ("bass", "drums", "other", "piano", "guitar", "vocals")},
            log_cb=print,
        )
    return folder / "drums.wav"


def run(root):
    """将原仓库的三类文件按原名放到同一目录，分离缓存分曲保存。"""
    files = sorted(root.glob("MusicDelta_*_Drum.wav"))
    if len(files) != 23:
        raise ValueError("需要 MDB Drums 的 23 首独立鼓轨、对应混音及 subclass 标注")
    configure_ffmpeg_env(Path.cwd())
    runner = SeparationRunner(Path.cwd(), Path.cwd() / "models")
    out = root / "正式对照"
    out.mkdir(exist_ok=True)
    totals = defaultdict(lambda: np.zeros((2, 3), dtype=int))
    regressions = []
    with (out / "回读.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["输入", "曲目", "鼓件", "参考", "预测前", "预测后", "命中前", "命中后", "疑似丢击秒数"])
        for source in files:
            stem = source.stem.removesuffix("_Drum")
            name = stem.removeprefix("MusicDelta_")
            separated = _separated(runner, root / (stem + "_MIX.wav"), root / "SW" / name)
            for route, audio in (("原轨", source), ("分离", separated)):
                print(route, name, flush=True)
                pair = [_transcribe(audio, out / f"{name}-{route}-{label}.mid", baseline)
                        for label, baseline in (("前", True), ("后", False))]
                annotation = (root / (stem + "_subclass.txt")).read_text(encoding="utf8")
                truth = [(float(t), k) for t, k in (s.split() for s in annotation.splitlines() if s.strip())]
                for group, labels in CLASSES.items():
                    keys = evaluation.GROUPS[group]
                    ref = [t for t, k in truth if k in labels]
                    before, after = [[t for k, t in notes if k in keys] for notes in pair]
                    a, b = (evaluation.counts(ref, times) for times in (before, after))
                    totals[route, group] += (a, b)
                    # 同一首内新增命中也不能抵消某次真实重镲的丢失。
                    lost = [t for t in ref if any(abs(t-u) <= .05 for u in before)
                            and not any(abs(t-u) <= .05 for u in after)]
                    if group == "Crash" and (lost or b[2] < a[2]):
                        regressions.append((route, name, lost))
                    writer.writerow([route, name, group, len(ref), a[1], b[1], a[2], b[2], lost])
                file.flush()
    for key, pair in totals.items():
        print(*key, pair.tolist())
    if regressions:
        raise AssertionError(f"真重镲命中下降：{regressions}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
