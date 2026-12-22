"""用相同分轨重新合谱，比较三条路线的乐器归属和声部跳变。"""
import argparse
from dataclasses import replace
from pathlib import Path

from core.m2i.parts import resolve_staves
from core.m2i.reference import align_reference
from core.midi.exporter import merge_midi_files, read_midi_score
from core.midi_pipeline import classify_stem_role, make_score_reviewer
from core.pipeline import configure_ffmpeg_env
from scripts.palette_metrics import aligned, compare, inputs, labels, links, measures, root, songs


def paired_inputs(source, orig):
    """只让实际参与转谱的分轨提供响度证据，排除整首伴奏及诊断文件。"""
    files = [(classify_stem_role(f.name), f) for f in sorted(orig.parent.glob("*.mid")) if f != orig]
    stems = {}
    for role, midi in files:
        if role in ("full_mix", "diagnostic") or role in stems:
            raise ValueError(f"分轨目录含额外或重复的谱面：{midi.name}")
        wav = source / midi.with_suffix(".wav").name
        if not wav.is_file():
            raise FileNotFoundError(wav)
        stems[role] = wav.resolve()
    return files, stems


def run(song="星际", *, measure_only=False):
    configure_ffmpeg_env(Path.cwd())
    folder = Path("output/声部验证")
    folder.mkdir(exist_ok=True)
    if song == "星际":
        audio = next(Path("D:/0/音乐").glob("*Cornfield*.flac"))
        orig = next(folder.rglob("*Full_Score*.mid"))
        sketch = next(folder.rglob("*dettato*.mid"))
        source = orig.parent.parent
    else:
        audio = next(Path("output").glob(song + "*.flac")).resolve()
        orig = next((root / "分轨" / song / "自动").rglob("*Full_Score*.mid"))
        guide = root / "速写" / song / "自动"
        sketch = guide / (guide / "完成.txt").read_text(encoding="utf8")
        source = Path("output/交响复核") / audio.stem
    baseline_path = folder / f"{song}同版分轨.mid"
    target = folder / f"{song}同版联合.mid"
    if not measure_only:
        files, stems = paired_inputs(source, orig)
        grid = read_midi_score(orig)[1]
        for fusion, output in ((False, baseline_path), (True, target)):
            merge_midi_files(
                files, output, tempo_grid=grid, stem_audio_paths=stems,
                mix_audio_path=audio, prepared_stems=True,
                score_reviewer=make_score_reviewer(audio, Path("models"), Path.cwd(), print, fusion=fusion),
            )

    # 参考文件的 Organ 2 分谱导出时使用了三种程序号，按谱表统一为管风琴。
    if song == "星际":
        path = Path.home() / "Downloads/Hanz Zimmer - Cornfield Chase.mid"
        reference = resolve_staves(read_midi_score(path)[0])[0]
        reference = [replace(t, program=19) if t.name.startswith("Organ") else t for t in reference]
        warp, _ = align_reference(reference, audio)
    else:
        _, reference = inputs(song)
        warp = aligned(song, audio, reference)
    pairs = links(reference, warp)
    baseline = labels(pairs, read_midi_score(baseline_path)[0])
    for version in (baseline_path, sketch, target):
        tracks = read_midi_score(version)[0]
        current = labels(pairs, tracks)
        print(version.name, measures(reference, warp, tracks))
        print("可判连接", len(current), "跳变", sum(x != y for x, y in current.values()))
        stats = compare(pairs, baseline, current)
        print("与分轨共同可判的连接", {key.replace("锁定", "当前").replace("自动", "分轨"): value
                                     for key, value in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--song", choices=["星际", *songs], default="星际")
    parser.add_argument("--measure-only", action="store_true", help="直接评测已导出的联合版")
    args = parser.parse_args()
    run(args.song, measure_only=args.measure_only)
