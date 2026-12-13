"""对已有 MIDI 逐音提取原混音证据。参考谱仅用于离线验证。"""

import argparse
from pathlib import Path

import numpy as np

from core.midi.exporter import read_midi_score
from core.midi.note_support import windows

from .evidence import VERSION, audio16, extract, load_local
from .prepare import sounding, targets


def family(track):
    name = track.name.lower()
    if "contrabassoon" in name:
        return 2
    if any(k in name for k in ("violin", "viola", "cello", "contrabass", "string")):
        return 0
    if 56 <= track.program <= 63:
        return 1
    if 64 <= track.program <= 79:
        return 2
    if 0 <= track.program <= 3 and (not name or "piano" in name):
        return 3
    if track.program in (40, 41, 42, 43, 44, 45, 48, 49):
        return 0
    return -1


def rows(tracks):
    return sorted(
        (n.start, n.end, n.pitch, family(t), i, j, n.velocity)
        for i, t in enumerate(tracks)
        if not t.default_muted and not t.is_drum and t.program != 47
        for j, n in enumerate(t.notes)
        if 21 <= n.pitch <= 108
    )


def chunks(model, audio, notes):
    """前后各取 4 秒上下文，按起音所在的 24 秒窗口唯一归属。"""
    for ids, start, segment in windows(audio, notes[:, 0]):
        selected = notes[ids]
        local = selected[:, :3].copy()
        local[:, :2] -= start
        features = extract(model, segment, notes=local)
        yield selected, features["x"], features["g"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("midi", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".npz":
        parser.error("需要新的 .npz 文件名")
    audio = audio16(args.audio)
    notes = np.asarray(rows(read_midi_score(args.midi)[0]), float)
    if not len(notes) or not np.any(notes[:, 0] < len(audio) / 16000):
        parser.error("未找到音频范围内可复核的有调音符")
    data = list(chunks(load_local(args.weights, args.device), audio, notes))
    result = {k: np.concatenate(v) for k, v in zip(("notes", "x", "g"), zip(*data))}
    if args.reference:
        from core.m2i.reference import align_reference

        ref = read_midi_score(args.reference)[0]
        warp, _ = align_reference(ref, args.audio)
        labels = [(warp(t), warp(e), p, f) for t, e, p, f, *_ in rows(ref)]
        result["y"] = targets(result["notes"], labels)
        result["active"] = sounding(result["notes"], labels)
    print(
        "已核对音符",
        len(result["notes"]),
        "范围外跳过",
        len(notes) - len(result["notes"]),
    )
    with args.out.open("xb") as dest:
        np.savez_compressed(dest, **result, version=VERSION, synthetic=False)


if __name__ == "__main__":
    main()
