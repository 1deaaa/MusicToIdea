"""开发用离线证据抽取。输入原曲和待核音符，完全不接收参考答案。"""

import os
from collections import namedtuple
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from core.midi.harmonics import partials
from core.midi.note_support import timing_features

FAMILIES = ("strings", "brass", "woodwind", "piano")
SHIFTS = (0, -12, 12)
VERSION = 1
Note = namedtuple("Note", "start end pitch")


def audio16(path):
    wave, sr = sf.read(path, always_2d=True, dtype="float32")
    return soxr.resample(wave.mean(1), sr, 16000)


def load_local(weights, device):
    """仅在独立训练或评分进程中加载本地模型，缺包即报错。"""
    from importlib.metadata import version

    if version("dettato") != "2.0.1":
        raise RuntimeError("特征适配器要求 dettato==2.0.1")
    import torch
    from dettato import Dettato
    from dettato.evidence import EvidenceRepairer
    from dettato.grouper import Grouper
    from dettato.transcriber import Transcriber

    torch.set_num_threads(4)
    os.environ["DETTATO_WEIGHTS"] = str(Path(weights).resolve(strict=True))
    return Dettato(
        Transcriber.from_pretrained(device),
        EvidenceRepairer.from_pretrained(device),
        Grouper.from_pretrained(device),
        None,
        device,
    )


def _anchors(raw):
    return np.column_stack([raw[k] for k in ("onset", "offset", "pitch")])


def _near(notes, events, key):
    out = np.zeros((len(notes), 3))
    for p in np.unique(notes[:, 2]):
        i = np.where(notes[:, 2] == p)[0]
        j = np.where(events["pitch"] == p)[0]
        if not len(j):
            continue
        dt = abs(notes[i, 0, None] - events["onset"][j])
        pos = dt.argmin(1)
        delay = dt.min(1)
        hit = delay <= 0.10
        out[i[hit]] = np.column_stack(
            (np.ones(hit.sum()), events[key][j[pos[hit]]], delay[hit])
        )
    return out


def _spectral(y, notes):
    points = list(map(Note._make, notes))

    def relative(delay):
        h = partials(y, points, delay)
        return np.log1p(100 * h[:, :6] / np.maximum(h[:, 6:], 1e-6))

    current = relative(0.075)
    return np.column_stack((current, current - relative(-0.075), relative(0.19)[:, :3]))


def hypotheses(notes):
    candidates = np.repeat(notes[:, None, :3], 3, axis=1)
    candidates[:, :, 2] += SHIFTS
    return candidates


def _features(y, notes, maps, hop, raw, rep):
    rows = hypotheses(notes).reshape(-1, 3)
    p = rows[:, 2].astype(int) - 21
    x = np.column_stack(
        [
            timing_features(maps, hop, rows[:, [0, 2]]),
            _near(rows, raw, "conf"),
            _near(rows, rep, "score"),
            rows[:, 2] / 100,
            np.minimum(rows[:, 1] - rows[:, 0], 3),
            _spectral(y, rows),
        ]
    )
    x[(p < 0) | (p > 87)] = 0
    return x.astype(np.float32).reshape(len(notes), 3, -1)


def _timbre(model, y, sub, notes):
    from dettato.grouper.core import INSTRUMENTS, _Song

    meta, feat, fsc = model.grouper.features_from_run(*sub, notes, model.transcriber)
    # Grouper 以起音和音高排序，并把极短音延至 20 ms。恢复工程行号后才能与原轨对应。
    order = np.lexsort((notes[:, 2], notes[:, 0]))
    expected = notes[order].copy()
    expected[:, 1] = np.maximum(expected[:, 1], expected[:, 0] + 0.02)
    if not np.allclose(meta[:, :3], expected, atol=1e-4):
        raise RuntimeError("音色特征与音符顺序不匹配")
    pred = model.grouper.predict(_Song(y, meta, feat, fsc))
    probs = pred["probs"]
    groups = ((27, 30, 31, 32, 33, 34), range(37, 43), range(43, 61), (0, 1))
    assert len(INSTRUMENTS) == 73 and INSTRUMENTS[37] == "trumpet"
    family = np.column_stack([probs[:, g].sum(1) for g in groups])
    return np.column_stack((family, probs, pred["emb"])).astype(np.float32)[
        np.argsort(order)
    ]


def extract(model, y, *, stem=None, notes=None):
    """训练可传入污染分轨，实曲复核直接传入工程音符。"""
    import torch

    m = model.transcriber
    with torch.no_grad():
        maps, taps, sub = m.run(
            y, batch=4, taps=("hidden",), sub_hop_frac=0.5, sub_taps=("hidden", "stem")
        )
        rep, raw, _ = model.repairer.from_run(m, maps, taps.pop("hidden"))
        if notes is None:
            notes = _anchors(raw)
            if stem is not None:
                extra = _anchors(m.notes(m.run(stem, batch=4)[0]))
                notes = np.vstack([notes, extra[_near(extra, raw, "conf")[:, 0] == 0]])
                notes = notes[notes[:, 0].argsort()]
        notes = np.array(notes, dtype=float, copy=True)
        if not len(notes):
            return None
        notes[:, 0] = notes[:, 0].clip(0)
        if np.any((notes[:, 2] < 21) | (notes[:, 2] > 108)):
            raise ValueError("仅支持 MIDI 音高 21–108")
        return {
            "notes": notes,
            "x": _features(y, notes, maps, m.hop, raw, rep),
            "g": _timbre(model, y, sub, notes),
            "version": VERSION,
        }
