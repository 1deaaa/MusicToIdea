"""用完整原曲对分轨 MIDI 重新分组，检查直接替换归属的收益。仅用于离线实验。"""
from pathlib import Path
import numpy as np
from core.midi.dettato import _load_pipeline
from core.midi.schema import CanonicalTrack, CanonicalNote
from core.midi_pipeline import load_audio_resampled
from scripts.palette_metrics import aligned, inputs, links, labels, compare, measures, root, songs, read_midi_score


def run():
    model = _load_pipeline(Path("models"), "cuda")
    for song in songs:
        path, truth = inputs(song)
        folder = root / "分轨" / song / "自动"
        base = read_midi_score(folder / (folder / "完成.txt").read_text(encoding="utf8"))[0]
        notes = sorted((n.start, n.end, n.pitch) for t in base if not t.default_muted and not t.is_drum
                       for n in t.notes if 21 <= n.pitch <= 108)
        wave = load_audio_resampled(path, target_sr=16000, mono=True, base_dir=Path.cwd())
        groups, info = model.grouper.group(wave, np.array(notes), model.transcriber)
        out = [CanonicalTrack(g["instrument"], g["program"], notes=[
            CanonicalNote(int(p), a, b, int(v)) for a,b,p,v in g["notes"]
        ]) for g in groups]
        warp = aligned(song, path, truth)
        pairs = links(truth, warp)
        print(song, info, [(t.program, len(t.notes)) for t in out])
        print(measures(truth, warp, out))
        print(compare(pairs, labels(pairs, base), labels(pairs, out)))


if __name__ == "__main__":
    run()
