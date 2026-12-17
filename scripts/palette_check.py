"""两份工程谱只向转写器提供 GM 名单，评测另行对齐。运行 python -m scripts.palette_check。"""
from pathlib import Path
from core.midi.exporter import read_midi_score
from core.midi.instrumentation import Palette, DRUMS
from core.m2i.parts import resolve_staves

root = Path("output/配器整曲对照").resolve()
songs = ("至冬", "枫丹")


def inputs(song):
    audio = next(Path("output").glob(song + "*.flac")).resolve()
    ref = Path.home() / "Downloads" / (song + "交响乐-成品.mid")
    tracks = resolve_staves(read_midi_score(ref)[0])[0]
    return audio, tracks


def run():
    from core.pipeline import SeparationRunner, DirectMidiConfig, SeparationConfig, configure_ffmpeg_env

    configure_ffmpeg_env(Path.cwd())
    runner = SeparationRunner(Path.cwd(), Path.cwd() / "models")
    for route in ("速写", "分轨"):
        for song in songs:
            audio, tracks = inputs(song)
            ids = sorted({DRUMS if t.is_drum else t.program for t in tracks if t.notes and not t.default_muted})
            for mode, palette in (("自动", Palette()), ("锁定", Palette("exact", tuple(ids)))):
                folder = root / route / song / mode
                if (folder / "完成.txt").exists():
                    continue
                folder.mkdir(exist_ok=True, parents=True)
                print(route, song, mode, ids)
                if route == "速写":
                    config = DirectMidiConfig("dettato", (audio,), folder, palette=palette)
                    paths = runner.run_direct_midi_batch(config, print)[0].generated_files
                else:
                    stems = list((Path("output/交响复核") / audio.stem).resolve().glob("*.wav"))
                    assert len(stems) == 8
                    config = SeparationConfig("six_stem_hybrid", (audio,), folder, enable_midi=True,
                                              refine_other_stems=True, symphonic_merge_bass=True, palette=palette)
                    paths = runner._run_midi_transcription_stage(
                        song_stem=audio.stem, generated_stems=sorted(stems), track_dir=folder,
                        config=config, log_cb=print, source_audio_path=audio)
                score = paths[0] if route == "速写" else next(p for p in paths if "Full_Score" in p.name)
                for path in paths:
                    if mode == "锁定":
                        assert all((DRUMS if t.is_drum else t.program) in ids for t in read_midi_score(path)[0])
                (folder / "完成.txt").write_text(str(score.relative_to(folder)), encoding="utf8")


if __name__ == "__main__":
    run()
