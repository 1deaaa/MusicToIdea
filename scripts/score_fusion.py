"""按相同分轨和时间轴比较星际穿越原曲、速写以及联合复核。"""
from dataclasses import replace
from pathlib import Path

from core.m2i.parts import resolve_staves
from core.m2i.reference import align_reference
from core.midi.exporter import merge_midi_files, read_midi_score
from core.midi_pipeline import classify_stem_role, make_score_reviewer
from core.pipeline import configure_ffmpeg_env
from scripts.palette_metrics import compare, labels, links, measures


def run():
    configure_ffmpeg_env(Path.cwd())
    folder = Path("output/声部验证")
    audio = next(Path("D:/0/音乐").glob("*Cornfield*.flac"))
    orig = next(folder.rglob("*Full_Score*.mid"))
    sketch = next(folder.rglob("*dettato*.mid"))
    stems = {classify_stem_role(f.name): f.resolve() for f in orig.parent.parent.glob("*.wav")}
    files = [(classify_stem_role(f.name), f) for f in sorted(orig.parent.glob("*.mid")) if f != orig]
    target = folder / "星际联合.mid"
    merge_midi_files(
        files, target, tempo_grid=read_midi_score(orig)[1], stem_audio_paths=stems,
        mix_audio_path=audio, prepared_stems=True,
        score_reviewer=make_score_reviewer(audio, Path("models"), Path.cwd(), print, fusion=True),
    )

    # 参考文件的 Organ 2 分谱导出时使用了三种程序号，按谱表统一为管风琴。
    path = Path.home() / "Downloads/Hanz Zimmer - Cornfield Chase.mid"
    reference = resolve_staves(read_midi_score(path)[0])[0]
    reference = [replace(t, program=19) if t.name.startswith("Organ") else t for t in reference]
    warp, _ = align_reference(reference, audio)
    pairs = links(reference, warp)
    baseline = labels(pairs, read_midi_score(orig)[0])
    for version in (orig, sketch, target):
        tracks = read_midi_score(version)[0]
        current = labels(pairs, tracks)
        print(version.name, measures(reference, warp, tracks))
        print("可判连接", len(current), "跳变", sum(x != y for x, y in current.values()))
        print("与分轨共同可判的连接", compare(pairs, baseline, current))


if __name__ == "__main__":
    run()
