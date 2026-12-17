"""在同一分离钢琴轨上比较三个官方版本，保留项目踏板和力度处理。"""

import csv
import time
from pathlib import Path

import torch

from core.midi.schema import MasterTempoGrid
from core.midi_pipeline import transcribe_stem_to_midi
from core.model_catalog import get_model_status
from review.bench1215.score import measure, notes, root

work = Path("output/rank1215")


def run():
    dest = work / "piano"
    dest.mkdir()
    with (dest / "scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["曲号", "模型", "参考", "输出", "起音命中", "带尾命中", "力度MAE", "秒", "GiB"])
        for key in ["builtin", "checkpointMSimpler", "checkpointMSimplerAug"]:
            weights = dest / key
            if key != "builtin":
                conf = weights / "midi"
                conf.mkdir(parents=True)
                data = torch.load(work / key / "checkpoint.pt", weights_only=True, map_location="cpu")
                torch.save(data, conf / "transkun_2.0.pt")
                (conf / "transkun_2.0.conf").write_bytes((work / key / "model.conf").read_bytes())
                assert get_model_status("transkun_v2", weights).ckpt_path == conf / "transkun_2.0.pt"
            for song in sorted((root / "blind-test").glob("Track*")):
                ref = [n for n in notes(song / "all_src.mid", 45, 60) if n[3] == 0]
                src = next((root / "challenge/default" / song.name).rglob("*_(Piano).wav"))
                out = dest / (song.name + key + ".mid")
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                transcribe_stem_to_midi(
                    audio_path=src,
                    stem_role="piano",
                    out_midi_path=out,
                    models_dir=weights,
                    base_dir=Path.cwd(),
                    tempo_grid=MasterTempoGrid(),
                    log_cb=print,
                )
                pred = notes(out)
                _, hits, mae = measure(ref, pred)
                w.writerow(
                    [
                        song.name,
                        key,
                        len(ref),
                        len(pred),
                        hits,
                        measure(ref, pred, True, True)[1],
                        mae,
                        round(time.monotonic() - start, 3),
                        round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    ]
                )
                f.flush()


if __name__ == "__main__":
    run()
