"""硬件探测、audio-separator 子进程调度与 5 种优化分离工作流引擎。"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from core.model_catalog import (
    MODEL_SPECS,
    WORKFLOW_MODES,
    auto_register_models,
    get_missing_models_for_mode,
)


SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".ogg",
    ".aac",
    ".wma",
    ".opus",
    ".aiff",
}


class SeparationCancelledError(RuntimeError):
    """用户在分离执行过程中主动中止任务。"""


@dataclass(frozen=True)
class HardwareInfo:
    """本机推理硬件能力检测结果。"""

    cuda_available: bool
    gpu_name: str
    vram_gb: Optional[float]
    cpu_count: int
    recommend_autocast: bool
    recommend_low_vram: bool
    summary_text: str


@dataclass(frozen=True)
class SeparationConfig:
    """用户提交的单次批量分离作业参数。"""

    mode_id: str
    input_files: Tuple[Path, ...]
    output_dir: Path
    output_format: str = "WAV"  # "WAV" | "FLAC" | "MP3"
    overlap: int = 4  # 2 | 4 | 8
    use_autocast: bool = True
    low_vram_mode: bool = False
    hybrid_strategy: str = "parallel"  # "parallel" | "cascade"
    skip_vocal_extract: bool = False  # 仅 lead_backing 模式生效
    merge_accompaniment: bool = True  # 仅 six_stem_direct 模式生效
    keep_debug_stems: bool = False  # 是否保留对比调试残余轨


@dataclass(frozen=True)
class TrackResult:
    """单首音频文件的分轨完成结果。"""

    input_file: Path
    track_output_dir: Path
    generated_files: Tuple[Path, ...]
    elapsed_seconds: float


@dataclass
class BatchProgress:
    """向界面汇报的实时进度快照。"""

    overall_percent: int
    track_index: int
    total_tracks: int
    step_index: int
    total_steps: int
    track_name: str
    stage_title: str


LogFn = Callable[[str], None]
ProgressFn = Callable[[BatchProgress], None]
TrackDoneFn = Callable[[TrackResult], None]


def collect_audio_files(paths: List[str | Path]) -> List[Path]:
    """展开传入的文件与文件夹路径，去重并过滤出受支持的音频文件。"""
    collected: List[Path] = []
    seen = set()

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    collected.append(resolved)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(resolved)

    return collected


def configure_ffmpeg_env(base_dir: str | Path) -> Optional[Path]:
    """将项目便携目录中的 ffmpeg.exe 注入环境变量并同步配置 pydub。"""
    base = Path(base_dir)
    candidates = [
        base / ".runtime" / "ffmpeg" / "ffmpeg.exe",
        base / "ffmpeg.exe",
    ]

    ffmpeg_exe: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            ffmpeg_exe = cand
            break

    if ffmpeg_exe is None:
        try:
            import imageio_ffmpeg

            pkg_ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
            if pkg_ffmpeg.is_file():
                runtime_dir = base / ".runtime" / "ffmpeg"
                runtime_dir.mkdir(parents=True, exist_ok=True)
                target = runtime_dir / "ffmpeg.exe"
                if not target.is_file():
                    shutil.copy2(pkg_ffmpeg, target)
                ffmpeg_exe = target
        except Exception:
            ffmpeg_exe = None

    if ffmpeg_exe is not None:
        ff_dir = str(ffmpeg_exe.parent)
        old_path = os.environ.get("PATH", "")
        if ff_dir.lower() not in old_path.lower():
            os.environ["PATH"] = ff_dir + os.pathsep + old_path
        os.environ["IMAGEIO_FFMPEG_EXE"] = str(ffmpeg_exe)

    return ffmpeg_exe


def detect_hardware_info() -> HardwareInfo:
    """探测 PyTorch CUDA / 显存规格并给出推理加速建议。"""
    cpu_count = os.cpu_count() or 4
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = props.total_memory / (1024 ** 3)
            low_vram = vram_gb < 6.5
            short_gpu = gpu_name.replace("NVIDIA GeForce ", "").strip()
            summary = f"GPU: {short_gpu} ({vram_gb:.1f} GB)"
            if low_vram:
                summary += " · 低显存建议分段"
            return HardwareInfo(
                cuda_available=True,
                gpu_name=gpu_name,
                vram_gb=vram_gb,
                cpu_count=cpu_count,
                recommend_autocast=True,
                recommend_low_vram=low_vram,
                summary_text=summary,
            )
    except Exception:
        pass

    return HardwareInfo(
        cuda_available=False,
        gpu_name="CPU",
        vram_gb=None,
        cpu_count=cpu_count,
        recommend_autocast=False,
        recommend_low_vram=False,
        summary_text=f"CPU 模式（{cpu_count} 核心）",
    )


def describe_pipeline_steps(config: SeparationConfig) -> List[str]:
    """根据用户配置返回当前作业中每首歌曲执行的语义步骤标签列表。"""
    mode = config.mode_id
    if mode == "vocal_inst":
        return ["分离人声与伴奏"]
    if mode == "six_stem_direct":
        steps = ["分离人声、贝斯、鼓组、吉他、钢琴、其他"]
        if config.merge_accompaniment:
            steps.append("合并乐器为纯伴奏总轨")
        return steps
    if mode == "six_stem_hybrid":
        if config.hybrid_strategy == "cascade":
            return [
                "第 1 步：分离人声与纯伴奏",
                "第 2 步：拆分纯伴奏中的贝斯/鼓/吉他/钢琴/其他",
            ]
        return [
            "第 1 步：提取高纯度人声与伴奏",
            "第 2 步：并行分离贝斯、鼓组、吉他、钢琴、其他",
        ]
    if mode == "lead_backing":
        if config.skip_vocal_extract:
            return ["直接分离主唱干声与和声"]
        return [
            "第 1 步：提取人声总轨与伴奏",
            "第 2 步：细拆主唱干声与和声/伴唱",
        ]
    if mode == "full_flagship":
        step3_label = (
            "第 3 步：拆出纯伴奏中的 5 轨乐器"
            if config.hybrid_strategy == "cascade"
            else "第 3 步：从原曲分离 5 轨乐器"
        )
        return [
            "第 1 步：分离人声总轨与伴奏",
            "第 2 步：细拆主唱干声与和声/伴唱",
            step3_label,
        ]
    raise ValueError(f"不支持的工作流模式: {mode}")


def _resolve_cli_entrypoint() -> List[str]:
    """解析 audio-separator CLI 启动命令，优先同目录下的 Scripts/audio-separator.exe。"""
    py_exe = Path(sys.executable)
    exe_candidate = py_exe.parent / "Scripts" / "audio-separator.exe"
    if exe_candidate.is_file():
        return [str(exe_candidate)]
    return [str(py_exe), "-m", "audio_separator.utils.cli"]


def build_separator_command(
    *,
    model_filename: str,
    input_file: Path,
    output_dir: Path,
    models_dir: Path,
    output_format: str,
    overlap: int,
    use_autocast: bool,
    low_vram_mode: bool,
    custom_output_names: Optional[Dict[str, str]] = None,
) -> List[str]:
    """构造传递给 audio-separator CLI 的标准化命令行参数列表。"""
    cmd = _resolve_cli_entrypoint() + [
        str(input_file),
        "--model_filename",
        model_filename,
        "--model_file_dir",
        str(models_dir),
        "--output_dir",
        str(output_dir),
        "--output_format",
        output_format.upper(),
        "--mdxc_overlap",
        str(overlap),
    ]

    if use_autocast:
        cmd.append("--use_autocast")

    if low_vram_mode:
        cmd.extend(["--mdxc_override_model_segment_size", "--mdxc_segment_size", "512"])

    if custom_output_names:
        cmd.extend(["--custom_output_names", json.dumps(custom_output_names, ensure_ascii=False)])

    return cmd


class SeparationRunner:
    """支持取消控制与多阶段编排的音频批量分离执行器。"""

    def __init__(self, base_dir: str | Path, models_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.models_dir = Path(models_dir)
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None

    def cancel(self) -> None:
        """请求立即中止当前批量作业并清理正在运行的推理子进程。"""
        self._cancel_event.set()
        with self._lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except OSError:
                pass

    def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise SeparationCancelledError("任务已被用户中止。")

    def _run_model_step(
        self,
        *,
        model_id: str,
        input_file: Path,
        target_dir: Path,
        output_format: str,
        overlap: int,
        use_autocast: bool,
        low_vram_mode: bool,
        custom_output_names: Dict[str, str],
        log_cb: LogFn,
    ) -> Dict[str, Path]:
        """执行单次模型分离并返回 {custom_basename: actual_output_path} 映射。"""
        self._check_cancelled()
        target_dir.mkdir(parents=True, exist_ok=True)
        spec = MODEL_SPECS[model_id]

        cmd = build_separator_command(
            model_filename=spec.filename,
            input_file=input_file,
            output_dir=target_dir,
            models_dir=self.models_dir,
            output_format=output_format,
            overlap=overlap,
            use_autocast=use_autocast,
            low_vram_mode=low_vram_mode,
            custom_output_names=custom_output_names,
        )

        log_cb(f"    启动模型：{spec.short_name} ({spec.filename})")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(self.base_dir),
            creationflags=creation_flags,
        )

        with self._lock:
            self._active_proc = proc

        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip()
                if line:
                    log_cb(f"      {line}")
                if self._cancel_event.is_set():
                    self.cancel()
                    break
            return_code = proc.wait()
        finally:
            with self._lock:
                self._active_proc = None

        self._check_cancelled()
        if return_code != 0:
            raise RuntimeError(
                f"模型 {spec.short_name} 执行失败（退出码 {return_code}），请查看上方日志详情。"
            )

        ext = output_format.lower()
        outputs: Dict[str, Path] = {}
        for expected_stem_base in custom_output_names.values():
            exact_path = target_dir / f"{expected_stem_base}.{ext}"
            if exact_path.is_file():
                outputs[expected_stem_base] = exact_path
            else:
                # 兼容极少数格式大小写差异或文件名追加后缀情况，并转义文件名中的方括号
                matches = sorted(target_dir.glob(f"{glob.escape(expected_stem_base)}*.{ext}"))
                if matches:
                    outputs[expected_stem_base] = matches[0]
        return outputs

    def _export_final_audio(self, source_file: Path, dest_path: Path, target_format: str) -> Path:
        """按目标格式导出最终音轨；同格式直接原子移动，否则调用 ffmpeg 无损/高质量转码。"""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        src_ext = source_file.suffix.lstrip(".").upper()
        dst_ext = target_format.upper()

        if src_ext == dst_ext:
            if source_file.resolve() != dest_path.resolve():
                shutil.move(str(source_file), str(dest_path))
            return dest_path

        ffmpeg_exe = configure_ffmpeg_env(self.base_dir)
        if ffmpeg_exe is None:
            raise RuntimeError("未找到 FFmpeg 运行时，无法进行格式转换。")

        cmd = [str(ffmpeg_exe), "-y", "-i", str(source_file)]
        if dst_ext == "MP3":
            cmd.extend(["-codec:a", "libmp3lame", "-b:a", "320k"])
        elif dst_ext == "FLAC":
            cmd.extend(["-codec:a", "flac"])
        else:
            cmd.extend(["-codec:a", "pcm_s16le"])
        cmd.append(str(dest_path))

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg 导出失败 ({dest_path.name}): {res.stdout}")
        return dest_path

    def _merge_accompaniment(
        self,
        stem_files: List[Path],
        output_path: Path,
        output_format: str,
        log_cb: LogFn,
    ) -> Optional[Path]:
        """将多条乐器分轨叠加合成为完整纯伴奏音轨。"""
        valid_files = [p for p in stem_files if p.is_file()]
        if not valid_files:
            log_cb("    [提示] 未找到可合并的乐器分轨，跳过伴奏合成。")
            return None

        configure_ffmpeg_env(self.base_dir)
        from pydub import AudioSegment

        log_cb(f"    正在合成 {len(valid_files)} 条乐器轨为完整纯伴奏...")
        combined = AudioSegment.from_file(str(valid_files[0]))
        for extra_file in valid_files[1:]:
            seg = AudioSegment.from_file(str(extra_file))
            if len(seg) > len(combined):
                combined = combined + AudioSegment.silent(duration=len(seg) - len(combined))
            elif len(seg) < len(combined):
                seg = seg + AudioSegment.silent(duration=len(combined) - len(seg))
            combined = combined.overlay(seg)

        fmt = output_format.lower()
        export_kwargs = {"format": fmt}
        if fmt == "mp3":
            export_kwargs["bitrate"] = "320k"

        combined.export(str(output_path), **export_kwargs)
        log_cb(f"    [+] 已输出合成纯伴奏: {output_path.name}")
        return output_path

    def _run_leap_stage(
        self,
        *,
        song_stem: str,
        input_file: Path,
        stage_dir: Path,
        track_dir: Path,
        config: SeparationConfig,
        vocal_tag: str,
        lossless_stage: bool,
        log_cb: LogFn,
    ) -> Tuple[Path, Path, List[Path]]:
        """执行 Leap Xe 人声/伴奏阶段，返回 (人声中间路径, 伴奏中间路径, 已导出最终文件列表)。"""
        ext = config.output_format.lower()
        stage_fmt = "WAV" if (lossless_stage and config.output_format == "MP3") else config.output_format
        names = {
            "vocals": f"{song_stem}_({vocal_tag})",
            "other": f"{song_stem}_(Instrumental)",
        }
        out_map = self._run_model_step(
            model_id="leap_xe",
            input_file=input_file,
            target_dir=stage_dir,
            output_format=stage_fmt,
            overlap=config.overlap,
            use_autocast=config.use_autocast,
            low_vram_mode=config.low_vram_mode,
            custom_output_names=names,
            log_cb=log_cb,
        )
        voc_stage = out_map[f"{song_stem}_({vocal_tag})"]
        inst_stage = out_map[f"{song_stem}_(Instrumental)"]

        final_voc = self._export_final_audio(
            voc_stage,
            track_dir / f"{song_stem}_({vocal_tag}).{ext}",
            config.output_format,
        )
        final_inst = self._export_final_audio(
            inst_stage,
            track_dir / f"{song_stem}_(Instrumental).{ext}",
            config.output_format,
        )
        voc_for_next = voc_stage if voc_stage.is_file() else final_voc
        inst_for_next = inst_stage if inst_stage.is_file() else final_inst
        return voc_for_next, inst_for_next, [final_voc, final_inst]

    def _run_karaoke_stage(
        self,
        *,
        song_stem: str,
        input_file: Path,
        track_dir: Path,
        config: SeparationConfig,
        log_cb: LogFn,
    ) -> List[Path]:
        """执行 Karaoke BS-Roformer Anvuew 主唱/和声精细拆分。"""
        names = {
            "Vocals": f"{song_stem}_(主唱干声_Lead)",
            "Instrumental": f"{song_stem}_(和声_Backing)",
        }
        out_map = self._run_model_step(
            model_id="karaoke_anvuew",
            input_file=input_file,
            target_dir=track_dir,
            output_format=config.output_format,
            overlap=config.overlap,
            use_autocast=config.use_autocast,
            low_vram_mode=config.low_vram_mode,
            custom_output_names=names,
            log_cb=log_cb,
        )
        return list(out_map.values())

    def _run_sw_instruments_stage(
        self,
        *,
        song_stem: str,
        input_file: Path,
        stage_dir: Path,
        track_dir: Path,
        config: SeparationConfig,
        log_cb: LogFn,
    ) -> List[Path]:
        """执行 SW-Fixed 并提取 5 条乐器分轨，按设置决定是否保留残余调试人声。"""
        ext = config.output_format.lower()
        names = {
            "vocals": f"{song_stem}_(Vocals_SW_Debug)",
            "bass": f"{song_stem}_(Bass)",
            "drums": f"{song_stem}_(Drums)",
            "guitar": f"{song_stem}_(Guitar)",
            "piano": f"{song_stem}_(Piano)",
            "other": f"{song_stem}_(Other)",
        }
        out_map = self._run_model_step(
            model_id="sw_fixed",
            input_file=input_file,
            target_dir=stage_dir,
            output_format=config.output_format,
            overlap=config.overlap,
            use_autocast=config.use_autocast,
            low_vram_mode=config.low_vram_mode,
            custom_output_names=names,
            log_cb=log_cb,
        )

        generated: List[Path] = []
        for stem_label in ("Bass", "Drums", "Guitar", "Piano", "Other"):
            key = f"{song_stem}_({stem_label})"
            if key in out_map and out_map[key].is_file():
                dst = track_dir / out_map[key].name
                shutil.move(str(out_map[key]), str(dst))
                generated.append(dst)

        debug_key = f"{song_stem}_(Vocals_SW_Debug)"
        if config.keep_debug_stems and debug_key in out_map and out_map[debug_key].is_file():
            debug_suffix = "残余人声对照" if config.hybrid_strategy == "cascade" else "SW人声参考"
            dst = track_dir / f"{song_stem}_({debug_suffix}).{ext}"
            shutil.move(str(out_map[debug_key]), str(dst))
            generated.append(dst)

        return generated

    def run_batch(
        self,
        config: SeparationConfig,
        log_cb: LogFn,
        progress_cb: Optional[ProgressFn] = None,
        track_done_cb: Optional[TrackDoneFn] = None,
    ) -> List[TrackResult]:
        """校验模型并按配置依次处理全部输入音频文件。"""
        self._cancel_event.clear()

        if not config.input_files:
            raise ValueError("未提供任何待处理的音频文件。")

        missing = get_missing_models_for_mode(
            config.mode_id,
            self.models_dir,
            skip_vocal_extract=config.skip_vocal_extract,
        )
        if missing:
            missing_names = "、".join(m.filename for m in missing)
            raise RuntimeError(
                f"当前模式所需模型尚未就绪，请先下载或导入：{missing_names}"
            )

        configure_ffmpeg_env(self.base_dir)
        auto_register_models(self.models_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        step_labels = describe_pipeline_steps(config)
        total_tracks = len(config.input_files)
        total_steps = len(step_labels)
        total_units = max(total_tracks * total_steps, 1)
        results: List[TrackResult] = []

        mode_spec = WORKFLOW_MODES[config.mode_id]
        log_cb(f"开始执行工作流：{mode_spec.title} | 共 {total_tracks} 个音频文件")
        log_cb(
            f"输出格式：{config.output_format} | Overlap：{config.overlap} | "
            f"混合精度：{'开' if config.use_autocast else '关'} | "
            f"低显存分段：{'开' if config.low_vram_mode else '关'}"
        )

        for track_idx, input_path in enumerate(config.input_files, start=1):
            self._check_cancelled()
            t0 = time.monotonic()
            song_stem = input_path.stem
            track_dir = config.output_dir / song_stem
            track_dir.mkdir(parents=True, exist_ok=True)
            stage_dir = track_dir / "_tmp_stage"
            ext = config.output_format.lower()

            log_cb("")
            log_cb(f"=== [{track_idx}/{total_tracks}] 处理文件：{input_path.name} ===")

            def emit_step(step_no: int) -> None:
                if progress_cb:
                    done_units = (track_idx - 1) * total_steps + (step_no - 1)
                    pct = int((done_units / total_units) * 100)
                    progress_cb(
                        BatchProgress(
                            overall_percent=min(pct, 99),
                            track_index=track_idx,
                            total_tracks=total_tracks,
                            step_index=step_no,
                            total_steps=total_steps,
                            track_name=input_path.name,
                            stage_title=step_labels[step_no - 1],
                        )
                    )

            generated: List[Path] = []
            try:
                if config.mode_id == "vocal_inst":
                    emit_step(1)
                    _, _, exported = self._run_leap_stage(
                        song_stem=song_stem,
                        input_file=input_path,
                        stage_dir=track_dir,
                        track_dir=track_dir,
                        config=config,
                        vocal_tag="Vocals",
                        lossless_stage=False,
                        log_cb=log_cb,
                    )
                    generated.extend(exported)

                elif config.mode_id == "six_stem_direct":
                    emit_step(1)
                    names = {
                        "vocals": f"{song_stem}_(Vocals)",
                        "bass": f"{song_stem}_(Bass)",
                        "drums": f"{song_stem}_(Drums)",
                        "guitar": f"{song_stem}_(Guitar)",
                        "piano": f"{song_stem}_(Piano)",
                        "other": f"{song_stem}_(Other)",
                    }
                    out_map = self._run_model_step(
                        model_id="sw_fixed",
                        input_file=input_path,
                        target_dir=track_dir,
                        output_format=config.output_format,
                        overlap=config.overlap,
                        use_autocast=config.use_autocast,
                        low_vram_mode=config.low_vram_mode,
                        custom_output_names=names,
                        log_cb=log_cb,
                    )
                    generated.extend(out_map.values())

                    if config.merge_accompaniment:
                        emit_step(2)
                        inst_sources = [
                            out_map[k]
                            for k in (
                                f"{song_stem}_(Bass)",
                                f"{song_stem}_(Drums)",
                                f"{song_stem}_(Guitar)",
                                f"{song_stem}_(Piano)",
                                f"{song_stem}_(Other)",
                            )
                            if k in out_map
                        ]
                        merged = self._merge_accompaniment(
                            inst_sources,
                            track_dir / f"{song_stem}_(Instrumental_Merged).{ext}",
                            config.output_format,
                            log_cb=log_cb,
                        )
                        if merged:
                            generated.append(merged)

                elif config.mode_id == "six_stem_hybrid":
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    is_cascade = config.hybrid_strategy == "cascade"
                    emit_step(1)
                    _, inst_stage, exported = self._run_leap_stage(
                        song_stem=song_stem,
                        input_file=input_path,
                        stage_dir=stage_dir,
                        track_dir=track_dir,
                        config=config,
                        vocal_tag="Vocals",
                        lossless_stage=is_cascade,
                        log_cb=log_cb,
                    )
                    generated.extend(exported)

                    emit_step(2)
                    sw_input = inst_stage if is_cascade else input_path
                    generated.extend(
                        self._run_sw_instruments_stage(
                            song_stem=song_stem,
                            input_file=sw_input,
                            stage_dir=stage_dir,
                            track_dir=track_dir,
                            config=config,
                            log_cb=log_cb,
                        )
                    )

                elif config.mode_id == "lead_backing":
                    if config.skip_vocal_extract:
                        emit_step(1)
                        generated.extend(
                            self._run_karaoke_stage(
                                song_stem=song_stem,
                                input_file=input_path,
                                track_dir=track_dir,
                                config=config,
                                log_cb=log_cb,
                            )
                        )
                    else:
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        emit_step(1)
                        voc_stage, _, exported = self._run_leap_stage(
                            song_stem=song_stem,
                            input_file=input_path,
                            stage_dir=stage_dir,
                            track_dir=track_dir,
                            config=config,
                            vocal_tag="Vocals_All",
                            lossless_stage=True,
                            log_cb=log_cb,
                        )
                        generated.extend(exported)

                        emit_step(2)
                        generated.extend(
                            self._run_karaoke_stage(
                                song_stem=song_stem,
                                input_file=voc_stage,
                                track_dir=track_dir,
                                config=config,
                                log_cb=log_cb,
                            )
                        )

                elif config.mode_id == "full_flagship":
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    emit_step(1)
                    voc_stage, inst_stage, exported = self._run_leap_stage(
                        song_stem=song_stem,
                        input_file=input_path,
                        stage_dir=stage_dir,
                        track_dir=track_dir,
                        config=config,
                        vocal_tag="Vocals_All",
                        lossless_stage=True,
                        log_cb=log_cb,
                    )
                    generated.extend(exported)

                    emit_step(2)
                    generated.extend(
                        self._run_karaoke_stage(
                            song_stem=song_stem,
                            input_file=voc_stage,
                            track_dir=track_dir,
                            config=config,
                            log_cb=log_cb,
                        )
                    )

                    emit_step(3)
                    sw_input = inst_stage if config.hybrid_strategy == "cascade" else input_path
                    generated.extend(
                        self._run_sw_instruments_stage(
                            song_stem=song_stem,
                            input_file=sw_input,
                            stage_dir=stage_dir,
                            track_dir=track_dir,
                            config=config,
                            log_cb=log_cb,
                        )
                    )

                else:
                    raise ValueError(f"未知的工作流模式: {config.mode_id}")

            finally:
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)

            elapsed = time.monotonic() - t0
            log_cb(f"[+] 完成《{input_path.name}》，共输出 {len(generated)} 个音轨，用时 {elapsed:.1f}s")
            track_res = TrackResult(
                input_file=input_path,
                track_output_dir=track_dir,
                generated_files=tuple(generated),
                elapsed_seconds=elapsed,
            )
            results.append(track_res)
            if track_done_cb:
                track_done_cb(track_res)

        if progress_cb:
            progress_cb(
                BatchProgress(
                    overall_percent=100,
                    track_index=total_tracks,
                    total_tracks=total_tracks,
                    step_index=total_steps,
                    total_steps=total_steps,
                    track_name=config.input_files[-1].name,
                    stage_title="全部音频分离完成",
                )
            )

        return results
