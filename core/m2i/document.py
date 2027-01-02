"""统一文档加载层：透明兼容运行中钢琴窗内存文档与离线 `.mid` 文件。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.m2i.registry import CommandContext
from core.m2i.session import LiveSessionClient, discover_live_session
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid


@dataclass
class LoadedScore:
    """供全部 `m2i` 分析命令消费的标准化乐谱上下文。"""

    source_mode: str  # "live" | "file"
    file_path: Optional[Path]
    file_name: str
    tracks: List[CanonicalTrack]
    tempo_grid: MasterTempoGrid
    note_id_map: Dict[Tuple[int, int], str] = field(default_factory=dict)
    ui_context: Dict[str, Any] = field(default_factory=dict)
    live_client: Optional[LiveSessionClient] = None
    document_version: str = ''
    review: dict = field(default_factory=dict)
    score_id: str = ""


def _doc_json_to_canonical(
    doc: Dict[str, Any],
) -> Tuple[List[CanonicalTrack], MasterTempoGrid, Dict[Tuple[int, int], str]]:
    """将前端编辑器 JSON 文档转换为 `(CanonicalTrack[], MasterTempoGrid, note_id_map)`。"""
    tg = doc.get("tempo_grid") if isinstance(doc.get("tempo_grid"), dict) else {}
    bpm = max(20.0, min(300.0, float(tg.get("bpm") or doc.get("bpm") or 120.0)))
    bpb = max(1, min(12, int(tg.get("beats_per_bar") or doc.get("beats_per_bar") or 4)))
    steady = bool(tg.get("steady", doc.get("steady", True)))
    raw_tc = tg.get("tempo_changes") or doc.get("tempo_changes") or []
    tempo_changes = tuple(
        (max(0.0, float(item[0])), max(20.0, min(300.0, float(item[1]))))
        for item in raw_tc
        if isinstance(item, (list, tuple)) and len(item) >= 2
    )
    grid = MasterTempoGrid(
        bpm=bpm,
        beats_per_bar=bpb,
        steady=steady if tempo_changes else True,
        tempo_changes=tempo_changes,
        source="live_editor",
        meters=tuple(map(tuple, tg.get("meters", []))),
    )

    tracks: List[CanonicalTrack] = []
    note_id_map: Dict[Tuple[int, int], str] = {}
    for t_idx, raw_tr in enumerate(doc.get("tracks") or []):
        is_drum = bool(raw_tr.get("is_drum", False))
        notes: List[CanonicalNote] = []
        for n_idx, rn in enumerate(raw_tr.get("notes") or []):
            start = max(0.0, float(rn.get("start") or 0.0))
            end = max(start + 0.01, float(rn.get("end") or (start + 0.25)))
            pitch = max(0, min(127, int(rn.get("pitch", 60))))
            vel = max(1, min(127, int(rn.get("velocity") or 80)))
            notes.append(CanonicalNote(pitch=pitch, start=start, end=end, velocity=vel))
            nid = str(rn.get("id") or f"t{t_idx}_n{n_idx}")
            note_id_map[(t_idx, n_idx)] = nid

        ccs: List[CanonicalCC] = []
        for rcc in raw_tr.get("control_changes") or []:
            ccs.append(
                CanonicalCC(
                    number=max(0, min(127, int(rcc.get("number", 64)))),
                    value=max(0, min(127, int(rcc.get("value") or 0))),
                    time=max(0.0, float(rcc.get("time") or 0.0)),
                )
            )

        tracks.append(
            CanonicalTrack(
                name=str(raw_tr.get("name") or f"Track {t_idx + 1}"),
                program=max(0, min(127, int(raw_tr.get("program") or 0))),
                is_drum=is_drum,
                notes=notes,
                control_changes=ccs,
                pitch_bends=list(map(tuple, raw_tr.get("pitch_bends", []))),
                role="drums" if is_drum else str(raw_tr.get("role") or "other"),
                default_muted=bool(raw_tr.get("muted", False)),
                aux_reason=str(raw_tr.get("aux_reason") or ""),
            )
        )

    return tracks, grid, note_id_map


def load_score(
    ctx: CommandContext,
    *,
    file_path: Optional[Path] = None,
    snapshot_id: Optional[str] = None,
) -> LoadedScore:
    """按优先级加载目标乐谱：显式 `--file` > 活跃钢琴窗实时会话 > 报错指引。"""
    explicit = file_path or ctx.file_override
    if explicit is not None:
        mp = Path(explicit).expanduser().resolve()
        if not mp.is_file():
            raise FileNotFoundError(f"找不到 MIDI 文件：{mp}")
        tracks, grid, review = read_midi_score(mp, default_label=mp.stem)
        grid = grid or MasterTempoGrid(
            bpm=120.0,
            beats_per_bar=4,
            steady=True,
            tempo_changes=((0.0, 120.0),),
            source="fallback",
        )
        return LoadedScore(
            source_mode="file",
            review=review,
            file_path=mp,
            file_name=mp.name,
            tracks=tracks,
            tempo_grid=grid,
        )

    client = discover_live_session(repo_root=ctx.repo_root, session_file=ctx.session_file)
    if client is not None:
        boot = client.get_bootstrap()
        ui_ctx = client.get_ui_context(snapshot_id=snapshot_id)
        if snapshot_id and ui_ctx.get("snapshot_id") != snapshot_id:
            raise ValueError("选区快照不存在，请重新读取当前选区")
        doc = boot.get("document") or {}
        tracks, grid, note_id_map = _doc_json_to_canonical(doc)
        fp_str = doc.get("file_path") or ""
        fp = Path(fp_str) if fp_str else None
        return LoadedScore(
            source_mode="live",
            review=doc.get("review") or {},
            score_id=boot.get("score_id", ""),
            file_path=fp,
            file_name=str(doc.get("file_name") or (fp.name if fp else "未命名乐谱")),
            tracks=tracks,
            tempo_grid=grid,
            note_id_map=note_id_map,
            ui_context=ui_ctx,
            live_client=client,
            document_version=str(doc.get("edit_version") or fp_str or doc.get("file_name") or ""),
        )

    raise RuntimeError(
        "未检测到运行中的 Music2Idea 钢琴窗会话，且未通过 `--file <path.mid>` 指定 MIDI 文件。\n"
        "请打开 Music2Idea 并进入「编曲台」，或在命令中追加 `--file 你的乐谱.mid`。"
    )


def parse_bar_range(spec: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    """解析小节范围字符串（支持 `'17'`、`'17-24'`、`'B17-B24'`）。"""
    if not spec:
        return None, None
    cleaned = spec.strip().upper().replace("B", "").replace("～", "-").replace("~", "-")
    if "-" in cleaned:
        left, right = cleaned.split("-", 1)
        a = int(left.strip()) if left.strip() else None
        b = int(right.strip()) if right.strip() else None
        if a is not None and b is not None and b < a:
            a, b = b, a
        return a, b
    val = int(cleaned)
    return val, val


def resolve_track_indices(tracks: Sequence[CanonicalTrack], selector: Optional[str]) -> List[int]:
    """根据轨道索引（如 `'0'` / `'0,2'`）或名称子串（如 `'piano'` / `'钢琴'`）匹配轨道索引列表。"""
    if selector is None or not str(selector).strip():
        return list(range(len(tracks)))

    matched: List[int] = []
    for raw_part in str(selector).split(","):
        part = raw_part.strip()
        if not part:
            continue
        if part.isdigit():
            idx = int(part)
            if 0 <= idx < len(tracks) and idx not in matched:
                matched.append(idx)
            continue
        needle = part.lower()
        for idx, tr in enumerate(tracks):
            if needle in tr.name.lower() or needle in (tr.role or "").lower():
                if idx not in matched:
                    matched.append(idx)
    return matched


def save_new_midi(tracks, destination, grid) -> Path:
    return write_new_midi(destination, lambda temp: export_canonical_tracks_to_midi(tracks, temp, tempo_grid=grid))


def write_new_midi(destination, write) -> Path:
    """先生成完整的 MIDI，再发布到新路径，避免覆盖同名文件。"""
    import os
    from tempfile import TemporaryDirectory

    path = Path(destination).expanduser().absolute()
    if path.exists() or path.suffix.lower() not in {".mid", ".midi"}:
        raise ValueError("请指定不存在的 MIDI 文件")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "score.mid"
        write(temp)
        if os.name == "nt":
            temp.rename(path)  # Windows 的 rename 在目标存在时失败。
        else:
            os.link(temp, path)
    return path


def reference_audio(score: LoadedScore, explicit: str | None) -> Path | None:
    """仅自动探测允许缺失。用户指定的对照不能静默跳过。"""
    from core.midi_editor_service import find_matching_reference_audio

    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"找不到指定的对照音频：{path}")
        return path
    if score.live_client:
        path = (score.live_client.get_bootstrap().get("audio") or {}).get("path")
        if path and Path(path).is_file():
            return Path(path)
    return find_matching_reference_audio(score.file_path) if score.file_path else None
