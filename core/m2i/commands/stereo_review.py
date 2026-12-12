"""从立体声原声提取漏音候选，另存带试听轨的 MIDI。"""

from io import BytesIO
from pathlib import Path

from core.m2i.document import load_score, parse_bar_range
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import bar_beat_to_time


def configure(parser):
    parser.add_argument(
        "--audio", type=Path, required=True, help="与 MIDI 同时间轴的双声道原曲"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="另存包含独立试听轨的 MIDI，须使用新文件名",
    )
    parser.add_argument("--bars", help="仅复核指定小节，例如 1-8")


def analyze(root, audio, start, end):
    from functools import cache
    from core.midi.mix_evidence import detect_candidates, load_detector
    from core.midi.stereo import mid_side
    from core.midi_pipeline import load_audio_resampled, get_model_status

    status = get_model_status("dettato_notes", root / "models")
    if not status.is_ready:
        raise ValueError("请先在模型管理中下载 Dettato 有调音符模型。")
    wave = load_audio_resampled(audio, target_sr=16000, mono=False)
    # 选区前后保留上下文，推理后按原曲绝对秒数定位。
    left = max(0, int((start - 8) * 16000))
    right = min(len(wave), int((end + 8) * 16000)) if end is not None else len(wave)
    if start >= len(wave) / 16000:
        raise ValueError("指定小节超出音频范围。")

    @cache
    def detector():
        return load_detector(status.ckpt_path)

    def detect(channel):
        return [
            n._replace(start=n.start + left / 16000, end=n.end + left / 16000)
            for n in detect_candidates(channel, status.ckpt_path, detector=detector)
        ]

    mid, side = mid_side(wave[left:right])
    return detect(mid), detect(side)


@register_command(
    "stereo-review",
    summary="用立体声和、差通道交叉复核漏音，另存带独立试听轨的副本",
    configure_parser=configure,
)
def handle(ctx, args):
    from core.midi.stereo import stereo_candidates
    from core.midi.event_patch import append_review_track

    if not ctx.file_override:
        raise ValueError("请通过 --file 指定与原声对齐的 MIDI，不读取未保存的钢琴窗。")
    dest = args.out.expanduser().resolve()
    if dest.exists() or dest.suffix.lower() not in (".mid", ".midi"):
        raise ValueError("--out 需要未使用的 .mid 或 .midi 文件名。")
    snapshot = ctx.file_override.expanduser().resolve().read_bytes()
    score = load_score(ctx)
    lo, hi = parse_bar_range(args.bars)
    if args.bars and (not lo or not hi or lo < 1):
        raise ValueError("请指定从第 1 小节开始的有效范围。")
    start = bar_beat_to_time(lo or 1, 1, score.tempo_grid)
    end = bar_beat_to_time(hi + 1, 1, score.tempo_grid) if hi else None
    mid, side = analyze(ctx.repo_root, args.audio, start, end)
    draft, octaves = stereo_candidates(
        score.tracks, mid, side, start=start, end=end or float("inf")
    )
    count = len(draft.notes)
    data = {"candidates": count, "upper_octaves": octaves, "saved_path": None}
    if not count:
        return CommandResult(data=data, text="未找到可交叉确认的漏音，没有生成副本。")
    if score.file_path.read_bytes() != snapshot:
        raise ValueError("原谱在检测过程中被修改，请重新复核。")
    output = append_review_track(score.file_path, draft)
    buffer = BytesIO()
    output.save(file=buffer)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as stream:
        stream.write(buffer.getbuffer())
    data["saved_path"] = str(dest)
    return CommandResult(
        data=data,
        text=f"已另存 {dest.name}。Stereo support 包含 {count} 个候选，其中 {octaves} 个可能是高八度加倍或泛音，请静音对照。",
    )
