"""从整曲生成一个独立的 MIDI 工程，复用桌面端的引擎和节拍处理。"""

import sys
from contextlib import redirect_stdout
from pathlib import Path

from core.m2i.registry import CommandResult, register_command


def _configure(parser):
    parser.add_argument("audio", type=Path, help="本地录音")
    parser.add_argument("--out", type=Path, required=True, help="新建的实验或工程目录")
    parser.add_argument(
        "--engine",
        choices=("auto", "eight", "dettato", "muscriptor"),
        default="auto",
        help="六轨自动、八轨细拆、整曲速写或 MuScriptor 直转",
    )
    parser.add_argument("--keep-stems", action="store_true", help="保留分离得到的音频")
    parser.add_argument("--follow-beats", action="store_true", help="按原曲拍点校准 MIDI 速度网格")


@register_command("transcribe", summary="将本地整曲转为可编辑多轨 MIDI", configure_parser=_configure)
def handle_transcribe(ctx, args):
    src, out = args.audio.resolve(), args.out.resolve()
    if not src.is_file():
        raise ValueError(f"找不到录音：{src}")
    if out.exists():
        raise ValueError("请指定尚不存在的新目录，避免覆盖已有工程。")
    if args.keep_stems and args.engine not in ("auto", "eight"):
        raise ValueError("仅六轨自动与八轨细拆可保留分轨。")

    from core.pipeline import (
        DirectMidiConfig,
        SeparationRunner,
        detect_hardware_info,
        resolve_preset_parameters,
    )

    hw = detect_hardware_info()
    preset = resolve_preset_parameters(hw.recommended_preset, hw)
    config = DirectMidiConfig(
        target_profile="dettato" if args.engine == "dettato" else "auto",
        input_files=(src,),
        output_dir=out,
        precision=preset["precision"],
        overlap=preset["overlap"],
        segment_size_override=preset["segment_size"],
        muscriptor_variant=preset["muscriptor_variant"] if hw.recommended_preset == "low_vram" else "auto",
        use_autocast=hw.cuda_available and preset["precision"] in ("BF16", "FP16"),
        skip_separation=args.engine == "muscriptor",
        refine_other_stems=args.engine == "eight",
        keep_separated_stems=args.keep_stems,
        follow_beats=args.follow_beats,
    )
    runner = SeparationRunner(ctx.repo_root, ctx.repo_root / "models")
    # 部分上游推理器会直接输出计时，标准输出留给 CLI 的结构化结果。
    with redirect_stdout(sys.stderr):
        (result,) = runner.run_direct_midi_batch(config, print)
    files = [str(p) for p in result.generated_files]
    return CommandResult(
        data={"engine": args.engine, "seconds": result.elapsed_seconds, "files": files},
        text=f"已生成 {len(files)} 个文件，用时 {result.elapsed_seconds:.1f} 秒。\n" + "\n".join(files),
    )
