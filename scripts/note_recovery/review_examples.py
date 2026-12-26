"""生成声部复核训练样本。只处理调用者明确提供的训练音频和同版标注。"""

from pathlib import Path

import numpy as np
import soundfile as sf

from core.midi.voice_review.features import acoustic, candidates, stereo_view
from core.midi.voice_review.refine import _events


def clip(path, tracks, sketch, mix, reference, audio, stems):
    """传入同一段最长 30 秒的主谱、速写、原声检测事件和参考轨道。"""
    if Path(path).exists():
        raise FileExistsError(path)
    b = _events(tracks)
    if not len(b) or b[-1, 0] >= 30:
        raise ValueError("需要有效的单个 30 秒训练片段")
    raw = np.array(
        [(n.start, n.pitch, n.end, n.confidence) for n in mix], float
    ).reshape(-1, 4)
    v = candidates(b, _events(sketch), raw)
    acoustic(v, [audio, *[stems[r] for r in ("piano", "guitar", "bass", "other")]], 0)
    # 先生成全部输入，最后才附加参考谱，避免把参考信息传入特征。
    np.savez(
        path,
        r=_events(reference)[:, :5],
        **{key: v[key] for key in ("b", "g", "raw", "c", "u", "a", "attack")},
    )


def timbre(path, audio, reference, seed):
    """按整曲编号固定随机种子，允许同音高同时属于多个乐器族。"""
    if Path(path).exists():
        raise FileExistsError(path)
    ref = _events(reference)[:, :4]
    ref[:, 3] //= 8
    blocks = []
    with sf.SoundFile(audio) as src:
        for offset in range(0, len(src), 30 * src.samplerate):
            start = offset // src.samplerate
            notes = ref[(ref[:, 0] >= start) & (ref[:, 0] < start + 30)].copy()
            if not len(notes):
                continue
            notes[:, [0, 2]] -= start
            src.seek(offset)
            x = src.read(30 * src.samplerate, dtype="float32", always_2d=True)
            y = np.zeros((len(notes), 16), np.float32)
            for j, note in enumerate(notes):
                lo, hi = np.searchsorted(
                    notes[:, 0], note[0] + np.array([-0.05, 0.050001])
                )
                nearby = notes[lo:hi]
                y[j, nearby[nearby[:, 1] == note[1], 3].astype(int)] = 1
            notes[:, 0] += np.random.default_rng(seed + start).normal(
                0, 0.018, len(notes)
            )
            blocks.append((notes, stereo_view(x, src.samplerate, notes), y))
    if not blocks:
        raise ValueError("未找到与音频同时段的有调参考音符")
    c, a, y = (np.concatenate(parts) for parts in zip(*blocks))
    np.savez(path, c=c, a=a, y=y)
