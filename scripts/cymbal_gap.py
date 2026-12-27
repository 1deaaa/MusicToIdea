"""固定本机可信 GMD 推理缓存，同场比较细分、原生解码及新方案。"""
import csv
import pickle
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from dettato.drums.infer import FPS, KEYS, peaks

from core.midi.cymbals import refine_cymbals
from core.midi.percussion import refine_hats, kit_coverage
from core.midi.schema import CanonicalNote

evaluation = import_module("review.orchestral-amt.cymbal_eval")
root = Path("output/鼓件复核")
long_folder = Path("output/同版验收/独立长录")


@contextmanager
def baseline_cymbals():
    """保留旧版 Ride 音色复核，对所有评测关闭相同的新增判据。"""
    with ExitStack() as stack:
        stack.enter_context(patch("core.midi.ride_review.review", side_effect=lambda notes, *_: notes))
        for method in ("_match_stick_hats", "_match_layered_hits", "_match_steady_rides",
                       "_match_dominant_rides", "_match_ride_phrases", "_match_tambourine"):
            stack.enter_context(patch("core.midi.cymbals." + method, return_value=None))
        yield


def _read_cache(path, long_takes):
    payload = pickle.loads(path.read_bytes())
    if long_takes:
        truth, scores, primary, hits = payload
        native = [CanonicalNote(k, t, t + .1) for pitched, t, k, _ in hits if not pitched]
    else:
        truth, scores, hits = payload
        primary = [CanonicalNote(k, t, t+.08) for k, pairs in hits.items() for t, _ in pairs]
        frames, cols = peaks(scores["kit" if scores["router"] < .5 else "drum"], .5)
        native = [CanonicalNote(KEYS[j], f/FPS, f/FPS+.1) for f, j in zip(frames, cols)]
        hits = [(False, n.start, n.pitch, 1) for n in native]
    return truth, scores, primary, native, kit_coverage(primary, hits) >= .65


def run(holdout=False, extra=False, *, layered=False, long_takes=False):
    totals = defaultdict(lambda: np.zeros(3, dtype=int))
    rows = []
    ids = set()
    lost = []
    groups = [Path("output/独立鼓件")] if holdout else [root / d for d in ("dense", "hold", "blind", "gmd")]
    if extra:
        groups = [Path("output/鼓件第三组")]
    if long_takes:
        groups = [long_folder]
    for folder in groups:
        group = folder.name
        for path in sorted(folder.rglob("*.pkl")):
            assert path.stem not in ids
            ids.add(path.stem)
            truth, scores, primary, native, covered = _read_cache(path, long_takes)
            wave, sr = sf.read(path.with_suffix(".wav"), dtype="float32")
            assert sr == 44100
            if wave.ndim > 1:
                wave = wave.mean(axis=1)
            kit = scores["router"] < .5
            args = primary, wave, scores["kit"], scores["drum"], KEYS, FPS
            if layered:
                with baseline_cymbals():
                    old = refine_cymbals(*args)
            else:
                old = refine_cymbals(*args, timbre=False)
            new = refine_cymbals(*args)
            current = refine_hats(old, native) if kit else old if covered else native
            proposed = refine_hats(new, native) if kit else new if covered else native
            variants = ({"原生": native, "改动前": current, "叠击复核": proposed}
                        if layered else {"原生": native, "现有": current, "音色": proposed})
            for name, keys in evaluation.GROUPS.items():
                ref = [t for k, t in truth if k in keys]
                for method, notes in variants.items():
                    counts = evaluation.counts(ref, [n.start for n in notes if n.pitch in keys])
                    totals[method, name] += counts
                    rows.append([group, path.stem, method, name, *counts])
                if name == "Crash":
                    before, after = [[n.start for n in notes if n.pitch in keys] for notes in (current, proposed)]
                    missing = [round(t, 3) for t in ref if any(abs(u-t) <= .05 for u in before)
                               and not any(abs(u-t) <= .05 for u in after)]
                    if missing or rows[-1][-1] < rows[-2][-1]:
                        lost.append((path.stem, missing))
    for key, (r, n, h) in totals.items():
        print(*key, r, n, h, n-h, round(200*h/(r+n), 2))
    expected = 148 if long_takes else 48 if holdout or extra else 200
    assert len(rows) == expected * 9
    print("逐段 Crash 命中下降或丢失真击", lost)
    dest = "鼓件换音源" if holdout else "鼓件同场"
    if extra:
        dest = "鼓件第三组"
    if long_takes:
        dest = "鼓件长录"
    if layered:
        dest += "叠击"
    with Path("output", dest+".csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["组", "录音", "路线", "鼓件", "参考", "预测", "命中"])
        writer.writerows(rows)


def check_yuuhizaka():
    """按初版原声与参考谱对齐的四次连续重镲复核正式转谱出口。"""
    from core.midi.exporter import read_midi_score
    from core.midi.schema import MasterTempoGrid
    from core.midi_pipeline import transcribe_stem_to_midi

    folder = Path("output/同版验收/doriko初版/夕日坂")
    source = folder / "sw" / "drums.wav"
    if not source.is_file() or abs(sf.info(source).duration - 380.347) > 0.02:
        raise ValueError(f"需要由 380.347 秒的《夕日坂》初版分离出的鼓轨：{source}")
    dest = folder / "真重镲回归.mid"
    transcribe_stem_to_midi(
        audio_path=source, stem_role="drums", out_midi_path=dest,
        models_dir=Path("models"), base_dir=Path.cwd(), tempo_grid=MasterTempoGrid(), log_cb=print,
    )
    tracks = read_midi_score(dest)[0]
    hits = [n for t in tracks if t.is_drum for n in t.notes
            if n.pitch in evaluation.GROUPS["Crash"] and 253 <= n.start < 257]
    # 参考谱在同一时刻叠了两种重镲，这里按四个独立起音计。
    expected = [254.455, 255.145, 255.489, 255.834]
    print("重镲起音与力度", sorted((round(n.start, 3), n.velocity) for n in hits))
    if tuple(evaluation.counts(expected, [n.start for n in hits])) != (4, 4, 4):
        raise AssertionError("夕日坂 4:13–4:17 的四次重镲应逐击匹配")
    if len({n.velocity for n in hits}) == 1:
        raise AssertionError("四次重镲的力度差异丢失")


if __name__ == "__main__":
    import sys
    if "--yuuhizaka" in sys.argv:
        check_yuuhizaka()
    else:
        run("--holdout" in sys.argv, "--extra" in sys.argv, layered="--layered" in sys.argv,
            long_takes="--long" in sys.argv)
