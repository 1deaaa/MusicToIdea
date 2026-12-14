"""固定音高和起音，对照原混音、分轨和旧音尾。"""

import numpy as np

from core.midi.exporter import read_midi_score
from core.midi.mix_evidence import Candidate
from core.midi.plucked import align_offsets
from review.bench1215.score import measure, notes, root

for song in ["Track01877", "Track01878"]:
    ref = notes(root / "test" / song / "all_src.mid")
    for stem, gm in [("Guitar", 3), ("Bass", 4)]:
        target = [n for n in ref if n[3] == gm]
        tracks = read_midi_score(next((root / song / "auto/mix").glob("*(" + stem + "_*.mid")))[0]
        for kind in ("old", "Mix", stem):
            events = (
                []
                if kind == "old"
                else [Candidate(*row) for row in np.load(root / "challenge" / (song + kind + ".npy"))]
            )
            result, count = align_offsets(tracks, events)
            hyp = [(n.start, n.end, n.pitch, t.program // 8, n.velocity) for t in result for n in t.notes]
            print(song, stem, kind, count, measure(target, hyp, True, True)[0])
