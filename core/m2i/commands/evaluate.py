"""按独立参考谱评测转录起音，支持真实录音的时间轴校正。"""

from pathlib import Path

from core.m2i.document import load_score
from core.m2i.reference import align_reference, compare_scores
from core.m2i.registry import register_command, CommandResult


def _configure(parser):
    parser.add_argument("--reference", required=True, type=Path, help="参考 MIDI 文件")
    parser.add_argument("--audio", type=Path, help="时间轴不同时，用原声对齐参考谱")


@register_command(
    "evaluate",
    summary="按独立参考谱评测起音，分开统计同度齐奏和打击时刻",
    category="02_analysis",
    configure_parser=_configure,
)
def handle_evaluate(ctx, args):
    score = load_score(ctx)
    reference = load_score(ctx, file_path=args.reference)
    warp, offsets = float, []
    if args.audio:
        warp, offsets = align_reference(reference.tracks, args.audio)
    report = compare_scores(reference.tracks, score.tracks, warp)
    lines = [
        f"## {score.file_name} 对照 {reference.file_name}",
        "起音 F1（百分数），默认排除静音轨。打击乐只比较击打时刻。",
        "| 口径 | ±50 ms | ±100 ms | ±200 ms |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (("pitched", "保留同度"), ("unique_pitch", "折叠同度"), ("percussion", "打击时刻")):
        values = [item["f1"] for item in report[key].values()]
        lines.append(f"| {label} | " + " | ".join("—" if v is None else str(v) for v in values) + " |")
    if offsets:
        lines.append("参考谱按原声估算对齐，需复核大幅时差与演奏差异。")
    report["offset_seconds_every_10s"] = offsets
    return CommandResult(ok=True, data=report, text="\n".join(lines))
