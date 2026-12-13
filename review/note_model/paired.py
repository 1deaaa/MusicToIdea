"""从原曲和实际分离结果提取配对证据。分轨产生候选，参考谱只用于标注。"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from core.midi.note_support import duration_features, windows

from .evidence import _anchors, _timbre, audio16, load_local
from .prepare import bsed, sounding, targets


@torch.no_grad()
def paired(model, waves, existing=None):
    """按原曲、管乐、弦乐顺序返回各窗口测量。工程模式保持原音符行号。"""
    m = model.transcriber
    stems = [m.run(y, batch=2)[0] for y in waves[1:]]
    if existing is None:
        groups = []
        for i, maps in enumerate(stems):
            rows = _anchors(m.notes(maps))
            rows[:, 0] = rows[:, 0].clip(0)
            groups.append(np.column_stack((rows, np.full(len(rows), 1 - i))))
        notes = np.vstack(groups)
        notes = notes[np.argsort(notes[:, 0])]
    else:
        notes = existing
    if not len(notes):
        return None
    maps, _, sub = m.run(
        waves[0], batch=2, sub_hop_frac=0.5, sub_taps=("hidden", "stem")
    )
    measures = np.stack(
        [duration_features(z, m.hop, notes) for z in [maps, *stems]], axis=1
    )
    timbre = _timbre(model, waves[0], sub, notes[:, :3])
    return {"notes": notes, "timing": measures, "g": timbre}


def read_slice(file, start, length):
    y, sr = sf.read(file, start=start, frames=length, dtype="float32", always_2d=True)
    if sr != 44100 or len(y) != length:
        raise ValueError(file)
    return soxr.resample(y.mean(1), sr, 16000)


def save_labeled(out, source, result):
    """提取完特征后才把同源参考标注关联到候选。"""
    if source.suffix == ".npz":
        with np.load(source) as raw:
            labels = raw["labels"]
    else:
        labels = bsed(source)
    n = result["notes"]
    with out.open("xb") as stream:
        np.savez_compressed(
            stream,
            **result,
            y=targets(n, labels)[:, 0],
            held=sounding(n, labels)[:, 0],
            synthetic=source.suffix == ".npz",
        )


def corpus(model, root, dest):
    sources = [root / (k + ".wav") for k in ("joined", "wind", "strings")]
    for path, start, length in json.loads((root / "index.json").read_text()):
        f = Path(path)
        out = dest / (f.stem + ".npz")
        if out.exists():
            continue
        waves = [read_slice(src, start, length) for src in sources]
        result = paired(model, waves)
        if result is None:
            continue
        save_labeled(out, f, result)
        print(out.name, len(result["notes"]), flush=True)


def project(model, files, cache, dest):
    waves = [audio16(f) for f in files]
    if any(abs(len(y) - len(waves[0])) > 1600 for y in waves[1:]):
        raise ValueError("分轨与原曲时长不匹配")
    with np.load(cache) as data:
        notes = data["notes"]
        if (
            notes.ndim != 2
            or notes.shape[1] != 7
            or not len(notes)
            or np.any(np.diff(notes[:, 0]) < 0)
        ):
            raise ValueError("需要按起音排序的 score 工程缓存")
        if notes[0, 0] < 0 or notes[-1, 0] >= min(map(len, waves)) / 16000:
            raise ValueError("工程起音超出音频范围")
        results = []
        for idx, start, segment in windows(waves[0], notes[:, 0]):
            row = notes[idx, :4].copy()
            row[:, :2] -= start
            a = round(start * 16000)
            parts = [y[a : a + len(segment)] for y in waves[1:]]
            results.append(paired(model, [segment, *parts], row))
        result = {k: np.concatenate([z[k] for z in results]) for k in ("timing", "g")}
        if len(result["timing"]) != len(notes):
            raise ValueError("工程音符超出音频范围")
        if "y" in data:
            result.update(y=data["y"][:, 0], held=data["active"][:, 0])
        with dest.open("xb") as stream:
            np.savez_compressed(stream, notes=notes, **result, synthetic=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("source", type=Path, help="分离批次目录或 score 工程缓存")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--project", nargs=3, type=Path, metavar=("原曲", "管乐", "弦乐")
    )
    args = parser.parse_args()
    model = load_local(args.weights, "cuda")
    if args.project:
        if args.out.exists():
            parser.error("请使用新的缓存名")
        project(model, args.project, args.source, args.out)
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        corpus(model, args.source, args.out)
