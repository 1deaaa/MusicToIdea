"""检查一个音符附近的频谱。所有数值为局部相对测量，不推断真实乐器。"""

from pathlib import Path
import json

import numpy as np
import soundfile as sf

from core.m2i.document import load_score
from core.m2i.operations import pitch_number
from core.m2i.registry import CommandResult, register_command
from core.m2i.views import note_index


def configure(parser):
    parser.add_argument(
        "--audio",
        type=Path,
        action="append",
        required=True,
        help="原声或分轨，可重复传入",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="额外比较的 MIDI 音高或音名，可重复传入",
    )
    parser.add_argument("--id", required=True, help="紧凑视图的 n 编号")
    parser.add_argument("--view", required=True, help="对应的乐谱版本")


def measure(path, note, candidates=()):
    with sf.SoundFile(path) as audio:
        sr = audio.samplerate
        audio.seek(min(len(audio), round(note.start * sr)))
        x = audio.read(
            round(sr * min(0.4, note.end - note.start)), always_2d=True
        ).mean(axis=1)
    if len(x) < 16:
        return {"file": path.name, "error": "音符太短或超出音频范围"}
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=4 * len(x))) * 4 / len(x)
    bins = np.fft.rfftfreq(len(x) * 4, 1 / sr)
    pitches = {}
    nearby = {note.pitch + delta for delta in (-12, -1, 0, 1, 12)}
    for pitch in sorted(nearby.union(candidates).intersection(range(128))):
        hz = 440 * 2 ** ((pitch - 69) / 12)
        pitches[pitch] = [
            round(
                float(
                    20 * np.log10(max(1e-8, np.interp(hz * k, bins, spectrum, right=0)))
                ),
                1,
            )
            for k in (1, 2, 3)
        ]
    return {
        "file": path.name,
        "resolution_hz": round(sr / len(x), 2),
        "partials_dbfs": pitches,
    }


@register_command(
    "evidence",
    summary="对照原声和分轨的基频、邻音与八度谐波",
    configure_parser=configure,
)
def handle(ctx, args):
    score = load_score(ctx)
    view, keys = note_index(score)
    if args.view != view or args.id not in keys:
        raise ValueError("音符编号或版本无效，请重新 inspect --view compact")
    track, note = [(tr, n) for tr in score.tracks for n in tr.notes][
        int(args.id[1:]) - 1
    ]
    if track.is_drum:
        raise ValueError("无调鼓件请用 audit 对照瞬态")
    candidates = [pitch_number(int(p) if p.isdecimal() else p) for p in args.candidate]
    data = dict(
        pitch=note.pitch,
        start=note.start,
        end=note.end,
        measurements=[measure(f, note, candidates) for f in args.audio],
    )
    return CommandResult(data=data, text=json.dumps(data, ensure_ascii=False))
