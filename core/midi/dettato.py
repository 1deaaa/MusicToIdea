"""离线整曲速写。复用项目下载目录，避免改动进程级 Hub 设置。"""

import json

import torch

from core.model_catalog import get_model_status

from .instrument_bias import guide_dettato
from .instrumentation import Palette, resolve_groups
from .schema import CanonicalNote, CanonicalTrack


def _load_pipeline(models_dir, device, palette=Palette()):
    from dettato import Dettato
    from dettato.drums import DrumTranscriber
    from dettato.evidence.repair import EvidenceRepairer, Repairer
    from dettato.grouper.core import INSTRUMENTS, Grouper, NoteNet
    from dettato.transcriber import Transcriber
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
    notes = Transcriber(net, cfg["thresholds"], device)
    cfg, net = load("evidence", Repairer)
    repair = EvidenceRepairer(net, cfg["keep_th"], cfg["insert_th"], device)
    cfg, net = load("grouper", NoteNet)
    if cfg["instruments"] != INSTRUMENTS:
        raise ValueError("Dettato 乐器表与运行环境不匹配，请检查分组模型配置。")
    grouper = Grouper(net, cfg, device)
    guide_dettato(grouper, palette)
    drums = DrumTranscriber(*load("drums"), device)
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

    def infer(device):
        log(f"    [Dettato] 整曲音符修复与声部归属 · {device}")
        return _load_pipeline(models_dir, device, palette).transcribe(str(audio_path))

    result = None
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        try:
            result = infer("cuda")
        except torch.cuda.OutOfMemoryError:
            log("    [Dettato] 显存不足，将使用 CPU 重新转写。")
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
