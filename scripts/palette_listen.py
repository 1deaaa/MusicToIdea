"""用同一音源合成对齐的参考谱、自动谱和锁定谱，附原声对照。"""
from pathlib import Path
from tempfile import TemporaryDirectory

from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import MasterTempoGrid
from review.bench1215 import listen
from scripts.palette_metrics import aligned, inputs, root


def excerpt(song, route, start):
    audio, ref = inputs(song)
    warp = aligned(song, audio, ref)
    for track in ref:
        for n in track.notes:
            n.start = max(0, warp(n.start))
            n.end = max(n.start + 0.01, warp(n.end))
        for cc in track.control_changes:
            cc.time = max(0, warp(cc.time))
        track.pitch_bends = [(max(0, warp(t)), value) for t, value in track.pitch_bends]
    dirs = [root / route / song / m for m in ("自动", "锁定")]
    paths = [d / (d / "完成.txt").read_text(encoding="utf8") for d in dirs]
    with TemporaryDirectory() as folder:
        refpath = Path(folder) / "ref.mid"
        export_canonical_tracks_to_midi(ref, refpath, tempo_grid=MasterTempoGrid())
        listen.listen(str(root / f"{song}-{route}-{start}"), audio, [refpath, *paths], start, 10)


if __name__ == "__main__":
    excerpt("枫丹", "速写", 227)
    excerpt("至冬", "速写", 196)
    excerpt("至冬", "分轨", 97)
    excerpt("枫丹", "分轨", 13)
