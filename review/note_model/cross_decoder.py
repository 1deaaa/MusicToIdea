"""用独立 MuScriptor 解码分离管乐，检验复核方法对候选来源的依赖。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core import midi_pipeline as mp
from core.midi.note_support import duration_features

from .paired import read_slice, save_labeled


def candidates(net, y, mix):
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    audio = mp._prepare_muscriptor_audio_agc(y, target_profile="wind", mix_wave_16k=mix)
    opened = {}
    rows = []
    for e in mp._iter_muscriptor_events_guarded(
        net,
        audio,
        y,
        instruments=mp.MUSCRIPTOR_INSTRUMENT_GROUPS["wind"],
        use_prelude_forcing=True,
        batch_size=1,
    ):
        if isinstance(e, NoteStartEvent):
            opened[e.index] = e
        if isinstance(e, NoteEndEvent):
            s = opened.pop(e.start_event_index, None)
            if s is None or not 21 <= s.pitch <= 108:
                continue
            p = int(net._program_for_instrument(s.instrument))
            t = max(0.0, float(s.start_time))
            end = np.clip(float(e.end_time), t + 0.025, t + 8)
            rows.append((t, end, s.pitch, 1 if 56 <= p <= 63 else 2, p))
    return np.asarray(sorted(rows), dtype=float).reshape(-1, 5)


@torch.inference_mode()
def run(root, dest, models):
    from muscriptor import TranscriptionModel
    from muscriptor.models.lm import TorchAutocast

    from core.midi.mix_evidence import load_detector

    torch.set_num_threads(4)
    st = mp.get_best_available_muscriptor_model(models, preferred_variant="auto")
    if st is None:
        raise FileNotFoundError("缺少 MuScriptor 本地权重")
    net = TranscriptionModel.load_model(
        weights_path=str(st.ckpt_path), device="cuda", dtype=torch.bfloat16
    )
    net._model.autocast = TorchAutocast(
        enabled=True, device_type="cuda", dtype=torch.bfloat16
    )
    m = load_detector(mp.get_model_status("dettato_notes", models).ckpt_path)
    dest.mkdir(exist_ok=True, parents=True)
    for f, start, length in json.loads((root / "index.json").read_text()):
        file = Path(f)
        cache = dest / (file.stem + ".npz")
        if cache.exists():
            continue
        mix, wind = [
            read_slice(root / (k + ".wav"), start, length) for k in ("joined", "wind")
        ]
        n = candidates(net, wind, mix)
        print(file.name, len(n), flush=True)
        if not len(n):
            continue
        timing = np.stack(
            [duration_features(m.run(y)[0], m.hop, n) for y in (mix, wind)], 1
        )
        save_labeled(cache, file, {"notes": n, "timing": timing})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    for root in args.sources:
        run(root, root.parent / (root.name + "_wind"), Path("models"))
