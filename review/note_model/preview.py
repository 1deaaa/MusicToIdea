"""在独立试听副本中降低管弦弱证据短音的力度，可选从副本移除。"""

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


def preview(source, cache, dest, *, paired=False, gain=0.45):
    if not 0 <= gain <= 1:
        raise ValueError("力度比例必须在 0 到 1 之间")
    if dest.suffix.lower() not in (".mid", ".midi") or dest.exists():
        raise ValueError("请指定新的 MIDI 文件名")
    original = source.read_bytes()
    tracks = read_midi_score(source)[0]
    with np.load(cache) as data:
        notes = data["notes"]
        if not np.array_equal(notes, rows(tracks)):
            raise ValueError("证据缓存与当前工程不完全对应，请重新提取")
        if paired:
            from .dual_review import select

            chosen = select(notes, data["timing"])
        else:
            if data["version"] != VERSION:
                raise ValueError("缓存版本不符")
            chosen = weak(notes, data["x"][:, 0, :6])
    edits = []
    for t, end, p, _, i, _, v in notes[chosen]:
        before = {"start": t, "end": end, "pitch": int(p), "velocity": int(v)}
        edits.append(
            {
                "track": int(i),
                "before": before,
                "after": {**before, "velocity": max(1, round(v * gain))}
                if gain
                else None,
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
    parser.add_argument(
        "--paired", action="store_true", help="使用 paired 生成的双来源证据"
    )
    parser.add_argument(
        "--gain", type=float, default=0.45, help="副本中的力度比例，0 表示从副本移除"
    )
    args = parser.parse_args()
    print(
        "试听处理音符数",
        preview(args.source, args.cache, args.dest, paired=args.paired, gain=args.gain),
    )
