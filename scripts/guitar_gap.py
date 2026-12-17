"""同一批 GuitarSet 麦克风录音对照上游、既有分轨与独立音尾复核。"""
import csv
from pathlib import Path
import sys

from core.midi.mix_evidence import load_detector, detect_candidates
from core.midi.plucked import align_offsets
from core.midi.exporter import read_midi_score
from core.midi_pipeline import load_audio_resampled
from review.bench1215.score import measure


def run():
    root = Path("output/吉他验收")
    sys.path.insert(0, str((root / "synth").resolve()))
    import duckdb
    labels = {}
    for path in root.glob("*.parquet"):
        labels.update(duckdb.read_parquet(str(path)).select("track_id,notes").fetchall())
    weights = Path("models/midi/dettato-notes/dettato-notes.safetensors")
    detector = load_detector(weights)
    with Path("output/吉他音尾同场.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["分组", "录音", "方案", "起音", "含尾", "参考", "预测", "含尾命中"])
        for group in ("public", "留出"):
            for path in sorted((root / group).glob("*.wav")):
                ref = [(n["onset_s"], n["offset_s"], round(n["midi"]),0,80) for n in labels[path.stem]]
                base = read_midi_score(path.with_name(path.stem+"-B.mid"))[0]
                native = read_midi_score(path.with_suffix(".native.mid"))[0]
                wave = load_audio_resampled(path, target_sr=16000, mono=True)
                events = list(detect_candidates(wave, weights, detector=lambda: detector))
                revised, _ = align_offsets(base, events)
                blended, _ = align_offsets(base, events, guitar=True)
                for name, tracks in (("原生",native),("分轨缓存",base),("复核",revised),("融合",blended)):
                    pred = [(n.start,n.end,n.pitch,0,n.velocity) for t in tracks for n in t.notes]
                    onset = measure(ref,pred,False)[0]
                    offset, hits, _ = measure(ref,pred,False,True)
                    writer.writerow([group,path.stem,name,onset,offset,len(ref),len(pred),hits])
                f.flush()


if __name__ == "__main__":
    run()
