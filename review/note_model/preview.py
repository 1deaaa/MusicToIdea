"""只对管弦轨上多项证据均弱的短音降低力度，另存听辨副本。"""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np

from core.midi.event_patch import prepare_note_edits
from core.midi.exporter import read_midi_score

from .evidence import VERSION
from .score import rows


def weak(notes, timing):
    """不对起音之前证据不完整、较长或非管弦声部的音作处理。"""
    return (
        (notes[:, 0] >= 0.14)
        & (notes[:, 1] - notes[:, 0] <= 1)
        & np.isin(notes[:, 3], [0, 1, 2])
        & (timing.max(1) < 0.005)
    )


def preview(source, cache, dest):
    if dest.suffix.lower() not in (".mid", ".midi") or dest.exists():
        raise ValueError("请指定新的 MIDI 文件名")
    original = source.read_bytes()
    tracks = read_midi_score(source)[0]
    with np.load(cache) as data:
        notes = data["notes"]
        if data["version"] != VERSION or not np.array_equal(notes, rows(tracks)):
            raise ValueError("证据缓存与当前工程不完全对应，请重新提取")
        chosen = weak(notes, data["x"][:, 0, :6])
    edits = []
    for t, end, p, _, i, _, v in notes[chosen]:
        before = {"start": t, "end": end, "pitch": int(p), "velocity": int(v)}
        edits.append(
            {
                "track": int(i),
                "before": before,
                "after": {**before, "velocity": max(1, round(v * 0.45))},
            }
        )
    if not edits:
        return 0
    output = prepare_note_edits(source, tracks, edits)
    if source.read_bytes() != original:
        raise ValueError("原谱已变化，请重新提取")
    buf = BytesIO()
    output.save(file=buf)
    with dest.open("xb") as f:
        f.write(buf.getvalue())
    return len(edits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print("降力度音符数", preview(args.source, args.cache, args.dest))
