"""固定旧人声分轨，对比合唱补音前后；含器乐负例和两首交响。"""

import sys
from unittest.mock import patch

import torch

from core.midi.choir import audible_candidates, resolve_vocal_phrases
from core.midi.schema import MasterTempoGrid
from core.midi_pipeline import MixReference, transcribe_stem_to_midi
from core.pipeline import configure_ffmpeg_env
from review.bench1215.score import Path, root

base = root / "challenge"
torch.set_num_threads(4)
configure_ffmpeg_env(Path.cwd())


def test(name, vocal, src):
    dest = base / ("guard_gpu" if torch.cuda.is_available() else "guard")
    dest.mkdir(exist_ok=True)

    def compare(candidates, voc, mix):
        original = list(candidates)
        new = list(audible_candidates(original, voc, mix))
        print(
            "CANDIDATES",
            name,
            len(original),
            len(new),
            len(resolve_vocal_phrases([], original)),
            len(resolve_vocal_phrases([], new)),
        )
        return new

    def score(mono, candidates):
        result = resolve_vocal_phrases(mono, candidates)
        print("GUARD", name, len(mono), len(result))
        return result

    with (
        patch("core.midi.choir.audible_candidates", compare),
        patch("core.midi.choir.resolve_vocal_phrases", score),
    ):
        transcribe_stem_to_midi(
            audio_path=vocal,
            stem_role="vocals",
            out_midi_path=dest / (name + ".mid"),
            models_dir=Path("models"),
            base_dir=Path.cwd(),
            tempo_grid=MasterTempoGrid(),
            reference_mix_path=MixReference(src, Path.cwd()),
            log_cb=print,
        )


route = "default" if "--default" in sys.argv else "after"
for p in sorted((base / route).glob("Track*/*/stems/*(Vocals).wav")):
    name = p.name.split("_")[0]
    test(route + "-" + name, p, base / (name + ".wav"))
if route == "after":
    for name in ("枫丹", "至冬"):
        test(
            name,
            next(Path("output/交响复核").rglob(name + "*_(Vocals).wav")),
            next(Path("output").glob(name + "*.flac")),
        )
