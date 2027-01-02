"""离线整曲速写。复用项目下载目录，避免改动进程级 Hub 设置。"""

import json

import torch

from core.cuda_policy import cuda_precision, lower_precision_mode, precision_failure
from core.model_catalog import get_model_status

from .dettato_runtime import dettato_device, engines, load_notes
from .instrument_bias import guide_dettato
from .instrumentation import Palette, resolve_groups
from .schema import CanonicalNote, CanonicalTrack


def _load_pipeline(models_dir, device, palette=Palette(), *, precision=None, log=None, batch_limit=2):
    from dettato import Dettato
    from dettato.evidence.repair import EvidenceRepairer, Repairer
    from dettato.grouper.core import INSTRUMENTS, NoteNet
    from dettato.transcriber.model import LaneNet
    from safetensors.torch import load_file

    def load(stage, network=None):
        status = get_model_status(f"dettato_{stage}", models_dir)
        if not status.is_ready:
            raise FileNotFoundError(f"请先补齐 {status.spec.short_name}")
        cfg = json.loads(status.ckpt_path.with_name("config.json").read_text(encoding="utf-8"))
        weights = load_file(str(status.ckpt_path))
        if network is None:
            return cfg, weights
        model = network(**cfg["model"])
        model.load_state_dict(weights)
        return cfg, model

    cfg, net = load("notes", LaneNet)
    _, Grouper, Drums = engines(device, precision)
    notes = load_notes(net, cfg["thresholds"], device, precision, log, batch_limit)
    cfg, net = load("evidence", Repairer)
    repair = EvidenceRepairer(net, cfg["keep_th"], cfg["insert_th"], device)
    cfg, net = load("grouper", NoteNet)
    if cfg["instruments"] != INSTRUMENTS:
        raise ValueError("Dettato 乐器表与运行环境不匹配，请检查分组模型配置。")
    grouper = Grouper(net, cfg, device)
    guide_dettato(grouper, palette)
    drums = Drums(*load("drums"), device)
    return Dettato(notes, repair, grouper, drums, device)


def _canonical_tracks(result):
    tracks = []
    for track in result.tracks:
        notes = [
            CanonicalNote(int(pitch), max(0.0, float(start)), float(end), max(1, min(127, round(velocity))))
            for start, end, pitch, velocity in track.notes
            if end > max(0.0, start)
        ]
        if notes:
            tracks.append(
                CanonicalTrack(
                    name=track.name,
                    program=int(track.program),
                    is_drum=track.is_drum,
                    notes=notes,
                    has_native_velocity=True,
                    source_engine="dettato",
                    role="drums" if track.is_drum else "other",
                )
            )
    return tracks


def transcribe_mix(audio_path, models_dir, log, *, palette=Palette()):
    """保留分组器给出的齐奏和音色，避免再次执行分轨去重。"""

    def infer(device, precision="FP32", batch=2):
        log(f"    [Dettato] 整曲音符修复与声部归属 · {device} · {precision} · 批量 {batch}")
        pipeline = _load_pipeline(models_dir, device, palette, precision=precision, log=log, batch_limit=batch)
        return pipeline.transcribe(str(audio_path))

    result = None
    if dettato_device() == "cuda":
        precision = cuda_precision()
        batch = 2
        while True:
            try:
                result = infer("cuda", precision, batch)
                break
            except torch.cuda.OutOfMemoryError:
                log("    [Dettato] 显存不足，缩至单窗重试。" if batch == 2 else
                    "    [Dettato] 单窗仍超出显存，改用 CPU。")
                if batch == 1:
                    break
                batch = 1
            except RuntimeError as exc:
                if precision == "FP32" or not precision_failure(exc):
                    raise
                precision = lower_precision_mode(precision)
                log(f"    [Dettato] {exc}，改用 CUDA {precision} 重试。")
            torch.cuda.empty_cache()
    if result is None:
        result = infer("cpu")
    if isinstance(result.info.get("drums"), str):
        log("    [Dettato] 原录音采样率低于 40 kHz，已跳过鼓组。")
    stats = result.info["notes"]
    log(
        f"    [Dettato] 初检 {stats['transcribed']}，删除 {stats['dropped']}，"
        f"补入 {stats['inserted']}，归轨 {stats['grouped']}。"
    )
    tracks = _canonical_tracks(result)
    if palette.mode != "auto" and not palette.allow_others:
        from dettato.grouper.instruments import PROGRAMS
        resolve_groups(tracks, palette, PROGRAMS.values())
    return tracks
