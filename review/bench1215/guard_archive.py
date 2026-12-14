"""对历史人声谱做极端反事实检查，假定所有音都要通过残余过滤。"""

from pathlib import Path

from core.midi.choir import audible_candidates
from core.midi.exporter import read_midi_score
from core.midi_pipeline import load_audio_resampled
from core.pipeline import configure_ffmpeg_env

configure_ffmpeg_env(Path.cwd())
root = Path("output")
for path in root.rglob("*_(Vocals).mid"):
    if "bench1215" in path.parts:
        continue
    name = path.stem.removesuffix("_(Vocals)")
    src = next(
        (p for p in root.glob(name + ".*") if p.suffix.lower() in {".flac", ".wav", ".mp3", ".m4a"}), None
    )
    stem = next(path.parent.parent.rglob(path.stem + ".wav"), None)
    if not src or not stem:
        print(name, "未定位同名音频")
        continue
    events = [n for t in read_midi_score(path)[0] for n in t.notes]

    def read(p):
        return load_audio_resampled(p, target_sr=16000, base_dir=Path.cwd())

    active = list(audible_candidates(events, read(stem), read(src)))
    print(name, len(events), len(active))
