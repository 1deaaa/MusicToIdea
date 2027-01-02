"""MIDI 校谱试听台后端数据层与本地微 HTTP 服务（支持 COOP/COEP 隔离与原子保存）。

职责划分：
1. MIDI 文件 <-> 前端编辑 JSON 的双向无损映射（复用 core.midi.exporter 与 MasterTempoGrid）。
2. 自动匹配同目录/父目录对应的分轨或原始参考音频，支持音画 A/B 同步对比。
3. 提供仅监听 127.0.0.1 的轻量线程 HTTP 服务，附带 COOP/COEP 响应头，
   为 QWebEngineView 内的 SpessaSynth AudioWorklet 与 GPU Canvas 钢琴卷帘提供静态资产、
   SoundFont 音色库二进制流、参考音频流及原子回写接口。
"""

from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import secrets
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from core.midi.exporter import (
    export_canonical_tracks_to_midi,
    read_midi_score,
)
from core.midi.phrase_store import check_drafts, load_drafts, save_drafts
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid
from core.model_catalog import discover_soundfonts


# 补充现代前端模块与音频/音源 MIME 类型，防止 Windows 注册表缺失导致 ES Module 或 AudioWorklet 加载失败
_EXTRA_MIME_TYPES: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".sf2": "application/octet-stream",
    ".sf3": "application/octet-stream",
    ".dls": "application/octet-stream",
    ".mid": "audio/midi",
    ".midi": "audio/midi",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".opus": "audio/opus",
    ".aac": "audio/aac",
}

# 从 MIDI 文件名还原对应音频基名时的常见后缀模式
_MIDI_SUFFIX_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:_midi|\s*\(midi\))$", re.IGNORECASE),
    re.compile(r"(?:_\(full\s*score\)|_full_score|\s*\(full\s*score\)|_\(总谱\)|\s*\(总谱\))$", re.IGNORECASE),
)

# 浏览器原生 decodeAudioData 可直接解码的音频格式（其他罕见格式如 WMA/AIFF 亦可由后端提示或转码）
BROWSER_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aac"}


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME_TYPES:
        return _EXTRA_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def find_matching_reference_audio(midi_path: str | Path) -> Optional[Path]:
    """根据 MIDI 文件路径智能探测同目录或上级目录最匹配的原音频/分轨参考音频。"""
    mp = Path(midi_path)
    if not mp.exists():
        return None

    stem = mp.stem
    candidate_stems: List[str] = [stem]
    cleaned = stem
    for pat in _MIDI_SUFFIX_PATTERNS:
        stripped = pat.sub("", cleaned).strip(" _-")
        if stripped and stripped not in candidate_stems:
            candidate_stems.append(stripped)
            cleaned = stripped

    # 如果类似 "song_(Piano)"，也尝试取前缀 "song" 作为兜底全曲参考
    paren_idx = cleaned.find("_(")
    if paren_idx > 0:
        song_prefix = cleaned[:paren_idx].strip(" _-")
        if song_prefix and song_prefix not in candidate_stems:
            candidate_stems.append(song_prefix)

    search_dirs: List[Path] = [mp.parent]
    if mp.parent.name.lower() in ("midi", "midis", "scores") and mp.parent.parent.is_dir():
        search_dirs.append(mp.parent.parent)

    preferred_exts = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac")

    # 1. 精确基名匹配（优先无损 WAV/FLAC）
    for folder in search_dirs:
        for base in candidate_stems:
            for ext in preferred_exts:
                cand = folder / f"{base}{ext}"
                if cand.is_file():
                    return cand

    # 2. 若是总谱 MIDI，在同目录/父目录尝试匹配 Instrumental / 原音频或唯一音频文件
    for folder in search_dirs:
        try:
            audio_files = sorted(
                (
                    p
                    for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in BROWSER_AUDIO_EXTENSIONS
                ),
                key=lambda p: (
                    0 if p.suffix.lower() in (".wav", ".flac") else 1,
                    len(p.name),
                    p.name.lower(),
                ),
            )
        except OSError:
            continue
        if len(audio_files) == 1:
            return audio_files[0]
        # 按共享前缀匹配（例如曲名匹配原伴奏）
        for base in candidate_stems:
            base_low = base.lower()
            for af in audio_files:
                if af.stem.lower() == base_low:
                    return af
    return None


def create_blank_document(title: str = "新建乐谱（空白草稿）", bpm: float = 120.0) -> Dict[str, Any]:
    """构造一个可供即兴试听与快速录谱的空白标准 MIDI 文档。"""
    return {
        "file_path": "",
        "file_name": title,
        "ticks_per_beat": 480,
        "duration": 16.0,
        "tempo_grid": {
            "bpm": float(bpm),
            "beats_per_bar": 4,
            "first_downbeat": 0.0,
            "steady": True,
            "tempo_changes": [[0.0, float(bpm)]],
            "source": "blank",
        },
        "tracks": [
            {
                "id": "track-0",
                "name": "Grand Piano",
                "program": 0,
                "is_drum": False,
                "muted": False,
                "solo": False,
                "role": "piano",
                "notes": [],
                "control_changes": [],
            }
        ],
    }


def _round_half_up(value: float) -> int:
    """与前端 JS Math.round 一致的半入正无穷取整，确保 CC7 映射零偏差。"""
    return int(math.floor(value + 0.5))


def _cc7_to_volume_pct(cc7: int) -> int:
    """将标准 MIDI CC7（0–127，默认 100）无损还原为编辑器音量百分比（0–150）。"""
    val = max(0, min(127, int(cc7)))
    if val <= 100:
        return val
    return min(150, _round_half_up(100.0 + (val - 100) / 0.54))


def _extract_static_mix(ccs: List[Dict[str, Any]]) -> Tuple[int, int, List[Dict[str, Any]]]:
    """若轨道仅有位于 t=0 的静态 CC7/CC10，则提取到轨道音量/声像推子并移除基线事件，避免播放时二次缩放。

    含有 t>0 动态包络的轨道保持原样，推子维持默认值（100% / 0）。
    """
    cc7_events = [c for c in ccs if c["number"] == 7]
    cc10_events = [c for c in ccs if c["number"] == 10]
    static_cc7 = bool(cc7_events) and all(c["time"] == 0.0 for c in cc7_events)
    static_cc10 = bool(cc10_events) and all(c["time"] == 0.0 for c in cc10_events)

    volume = _cc7_to_volume_pct(cc7_events[-1]["value"]) if static_cc7 else 100
    pan = max(-64, min(63, int(cc10_events[-1]["value"]) - 64)) if static_cc10 else 0

    if not static_cc7 and not static_cc10:
        return volume, pan, ccs

    filtered = [
        c for c in ccs
        if not ((static_cc7 and c["number"] == 7) or (static_cc10 and c["number"] == 10))
    ]
    return volume, pan, filtered


def _bake_mix_to_ccs(ccs: List[CanonicalCC], volume: int, pan: int) -> List[CanonicalCC]:
    """将尚未烘焙的轨道音量/声像偏移按与前端 mix_state.js 一致的规则合入标准 MIDI CC7/CC10。"""
    vol = max(0, min(150, int(volume)))
    pan_offset = max(-64, min(63, int(pan)))
    if vol == 100 and pan_offset == 0:
        return ccs

    out = [CanonicalCC(number=c.number, value=c.value, time=c.time) for c in ccs]
    if vol != 100:
        if not any(c.number == 7 and c.time == 0.0 for c in out):
            out.append(CanonicalCC(number=7, value=100, time=0.0))
        scale = (vol if vol <= 100 else 100.0 + (vol - 100) * 0.54) / 100.0
        for idx, c in enumerate(out):
            if c.number == 7:
                scaled = max(0, min(127, _round_half_up(c.value * scale)))
                out[idx] = CanonicalCC(number=7, value=scaled, time=c.time)

    if pan_offset != 0:
        if not any(c.number == 10 and c.time == 0.0 for c in out):
            out.append(CanonicalCC(number=10, value=64, time=0.0))
        for idx, c in enumerate(out):
            if c.number == 10:
                shifted = max(0, min(127, c.value + pan_offset))
                out[idx] = CanonicalCC(number=10, value=shifted, time=c.time)

    out.sort(key=lambda c: (c.time, c.number))
    return out


def load_midi_document(midi_path: str | Path) -> Dict[str, Any]:
    """读取磁盘上的 .mid 文件并转换为前端校谱台所需的标准 JSON 文档结构。"""
    path = Path(midi_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 MIDI 文件: {path}")

    canonical_tracks, grid, review = read_midi_score(path, default_label=path.stem)
    grid = grid or MasterTempoGrid(
        bpm=120.0,
        beats_per_bar=4,
        steady=True,
        tempo_changes=((0.0, 120.0),),
        source="fallback",
    )

    if not canonical_tracks:
        canonical_tracks = [
            CanonicalTrack(name="Piano", program=0, is_drum=False, notes=[], control_changes=[], role="piano")
        ]

    next_note_id = 1
    max_time = 0.0
    tracks_json: List[Dict[str, Any]] = []

    for idx, tr in enumerate(canonical_tracks):
        notes_out: List[Dict[str, Any]] = []
        sorted_notes = sorted(tr.notes, key=lambda n: (n.start, n.pitch))
        for n in sorted_notes:
            start_s = round(max(0.0, float(n.start)), 4)
            end_s = round(max(start_s + 0.015, float(n.end)), 4)
            if end_s > max_time:
                max_time = end_s
            notes_out.append(
                {
                    "id": next_note_id,
                    "pitch": int(max(0, min(127, n.pitch))),
                    "start": start_s,
                    "end": end_s,
                    "velocity": int(max(1, min(127, n.velocity))),
                }
            )
            next_note_id += 1

        ccs_out: List[Dict[str, Any]] = []
        for cc in sorted(tr.control_changes, key=lambda c: (c.time, c.number)):
            t_s = round(max(0.0, float(cc.time)), 4)
            if t_s > max_time:
                max_time = t_s
            ccs_out.append(
                {
                    "number": int(max(0, min(127, cc.number))),
                    "value": int(max(0, min(127, cc.value))),
                    "time": t_s,
                }
            )

        volume_pct, pan_offset, ccs_out = _extract_static_mix(ccs_out)

        tracks_json.append(
            {
                "id": f"track-{idx}",
                "name": str(tr.name or f"Track {idx + 1}"),
                "program": int(max(0, min(127, tr.program))),
                "is_drum": bool(tr.is_drum),
                "muted": bool(tr.default_muted),
                "solo": False,
                "volume": volume_pct,
                "pan": pan_offset,
                "is_aux": bool(tr.default_muted),
                "aux_reason": str(tr.aux_reason or ""),
                "role": str(tr.role or "other"),
                "notes": notes_out,
                "control_changes": ccs_out,
                "pitch_bends": tr.pitch_bends,
            }
        )

    tempo_changes = (
        [[round(float(t), 4), round(float(b), 3)] for t, b in grid.tempo_changes]
        if grid.tempo_changes
        else [[0.0, round(float(grid.bpm), 3)]]
    )

    return {
        # 同路径重开后暂存编号可能已变，不能沿用上次打开时的恢复请求。
        "edit_version": secrets.token_hex(16),
        "file_path": str(path),
        "file_name": path.name,
        "ticks_per_beat": 480,
        "duration": round(max(8.0, max_time + 2.0), 3),
        "tempo_grid": {
            "bpm": round(float(grid.bpm), 2),
            "beats_per_bar": int(max(1, min(16, grid.beats_per_bar or 4))),
            "first_downbeat": round(float(grid.first_downbeat), 4),
            "steady": bool(grid.steady),
            "tempo_changes": tempo_changes,
            "meters": grid.meters,
            "source": str(grid.source or "inherited"),
        },
        "tracks": tracks_json,
        "review": review,
    }


def save_midi_document(doc: Dict[str, Any], out_midi_path: str | Path) -> Path:
    """将前端校谱台 JSON 文档原子导出为严格合规的 SMF Type-1 MIDI 文件。"""
    dest = Path(out_midi_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    tg_raw = doc.get("tempo_grid") or {}
    bpm = max(20.0, min(300.0, float(tg_raw.get("bpm", 120.0))))
    beats_per_bar = max(1, min(16, int(tg_raw.get("beats_per_bar", 4))))
    steady = bool(tg_raw.get("steady", True))
    raw_changes = tg_raw.get("tempo_changes") or []
    tempo_changes: List[Tuple[float, float]] = []
    for item in raw_changes:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            t_v = max(0.0, float(item[0]))
            b_v = max(20.0, min(300.0, float(item[1])))
            tempo_changes.append((t_v, b_v))
    if not tempo_changes or steady:
        tempo_changes = [(0.0, bpm)]

    tempo_grid = MasterTempoGrid(
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        first_downbeat=max(0.0, float(tg_raw.get("first_downbeat", 0.0))),
        steady=steady,
        tempo_changes=tuple(tempo_changes),
        meters=tuple(map(tuple, tg_raw.get("meters", []))),
        source=str(tg_raw.get("source", "edited")),
    )

    canonical_tracks: List[CanonicalTrack] = []
    for idx, tr_raw in enumerate(doc.get("tracks") or []):
        if not isinstance(tr_raw, dict):
            continue
        notes: List[CanonicalNote] = []
        for n_raw in tr_raw.get("notes") or []:
            if not isinstance(n_raw, dict):
                continue
            pitch = int(max(0, min(127, int(round(float(n_raw.get("pitch", 60)))))))
            start = max(0.0, float(n_raw.get("start", 0.0)))
            end = max(start + 0.01, float(n_raw.get("end", start + 0.25)))
            vel = int(max(1, min(127, int(round(float(n_raw.get("velocity", 80)))))))
            notes.append(CanonicalNote(pitch=pitch, start=start, end=end, velocity=vel))

        ccs: List[CanonicalCC] = []
        for c_raw in tr_raw.get("control_changes") or []:
            if not isinstance(c_raw, dict):
                continue
            num = int(max(0, min(127, int(c_raw.get("number", 64)))))
            val = int(max(0, min(127, int(c_raw.get("value", 0)))))
            t_s = max(0.0, float(c_raw.get("time", 0.0)))
            ccs.append(CanonicalCC(number=num, value=val, time=t_s))

        raw_vol = tr_raw.get("volume", 100)
        raw_pan = tr_raw.get("pan", 0)
        try:
            vol_pct = int(round(float(raw_vol)))
        except (TypeError, ValueError):
            vol_pct = 100
        try:
            pan_val = int(round(float(raw_pan)))
        except (TypeError, ValueError):
            pan_val = 0
        ccs = _bake_mix_to_ccs(ccs, vol_pct, pan_val)

        canonical_tracks.append(
            CanonicalTrack(
                name=str(tr_raw.get("name") or f"Track {idx + 1}"),
                program=int(max(0, min(127, int(tr_raw.get("program", 0))))),
                is_drum=bool(tr_raw.get("is_drum", False)),
                notes=notes,
                control_changes=ccs,
                pitch_bends=[(float(t), int(v)) for t, v in tr_raw.get("pitch_bends", [])],
                has_native_velocity=True,
                role=str(tr_raw.get("role") or "other"),
                default_muted=bool(tr_raw.get("muted", False)),
                aux_reason=str(tr_raw.get("aux_reason") or ""),
            )
        )

    tpb = max(96, min(1920, int(doc.get("ticks_per_beat", 480))))
    tmp_path = dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.tmp")
    try:
        export_canonical_tracks_to_midi(
            canonical_tracks,
            tmp_path,
            tempo_grid=tempo_grid,
            ticks_per_beat=tpb,
            review=doc.get("review"),
        )
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return dest


def _friendly_midi_role_label(midi_path: Path) -> str:
    """将 MIDI 文件名转化为面向音乐创作者的简洁轨道标签。"""
    stem = midi_path.stem
    low = stem.lower()
    if low.endswith("_(dettato)"):
        return "整曲速写"
    if "full_score" in low or "full score" in low or "总谱" in stem:
        return "多轨总谱"
    if "piano" in low or "钢琴" in stem:
        return "钢琴"
    if "drum" in low or "鼓" in stem:
        return "鼓组"
    if "lead" in low or "主唱" in stem:
        return "主唱"
    if "backing" in low or "和声" in stem:
        return "和声"
    if "vocal" in low or "人声" in stem:
        return "人声"
    if "guitar" in low or "吉他" in stem:
        return "吉他"
    if "bass" in low or "贝斯" in stem:
        return "贝斯"
    if "strings" in low or "弦乐" in stem:
        return "弓弦乐"
    if "wind" in low or "管乐" in stem:
        return "管乐"
    if "synth_misc" in low or "合成器" in stem:
        return "合成器/杂项"
    if "other" in low or "其他" in stem:
        return "其他乐器"
    return "乐谱"


def scan_workspace_midis(output_dir: str | Path, *, limit: int = 36) -> List[Dict[str, Any]]:
    """扫描输出目录最近生成的 MIDI 乐谱列表，供工作台成果区与校谱台快速切换。"""
    root = Path(output_dir)
    if not root.is_dir():
        return []

    candidates: List[Tuple[float, Path]] = []
    try:
        for fp in root.rglob("*"):
            if not fp.is_file():
                continue
            if fp.suffix.lower() not in (".mid", ".midi"):
                continue
            if fp.name.startswith("."):
                continue
            try:
                mtime = fp.stat().st_mtime
            except OSError:
                continue
            candidates.append((mtime, fp))
    except OSError:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    items: List[Dict[str, Any]] = []
    for mtime, fp in candidates[:limit]:
        # 推断所属曲目名（跳过 midi 子目录层级）
        folder = fp.parent.parent if fp.parent.name.lower() in ("midi", "midis", "scores") else fp.parent
        song_name = folder.name if folder != root else fp.stem
        role_label = _friendly_midi_role_label(fp)
        items.append(
            {
                "path": str(fp.resolve()),
                "name": fp.name,
                "song": song_name,
                "role": role_label,
                "label": f"{song_name} · {role_label}",
                "mtime": mtime,
            }
        )
    return items


class MidiEditorSessionState:
    """维护当前校谱台打开的 MIDI 文档、关联参考音频、成果目录与安全路径授权状态（线程安全）。"""

    def __init__(self, models_dir: Path, web_root: Path, output_dir: Optional[Path] = None) -> None:
        self.models_dir = Path(models_dir).resolve()
        self.web_root = Path(web_root).resolve()
        self.output_dir = Path(output_dir).resolve() if output_dir else (self.models_dir.parent / "output").resolve()
        self.token: str = secrets.token_urlsafe(24)
        self._lock = threading.RLock()
        self._document: Dict[str, Any] = create_blank_document()
        self._midi_path: Optional[Path] = None
        self._audio_path: Optional[Path] = None
        self._audio_version: int = 1
        self._revision: int = 1
        self._on_saved_cb: Optional[Callable[[Path], None]] = None
        self._recent_entries: List[Dict[str, Any]] = []
        # Music2Idea (`m2i`) 实时选区上下文、冻结快照与反向 UI 控制事件队列
        self.session_dir: Path = (self.models_dir.parent / ".music2idea").resolve()
        self._ui_context: Dict[str, Any] = {
            "active_track_index": 0,
            "selected_note_ids": [],
            "playhead_sec": 0.0,
            "loop": {"enabled": False, "start": 0.0, "end": 0.0},
            "updated_at": 0.0,
        }
        self._selection_snapshots: Dict[str, Dict[str, Any]] = {}
        self._score_id = secrets.token_hex(12)
        self._drafts = []
        self._snapshot_seq: int = 0
        self._ui_events: List[Dict[str, Any]] = []
        self._ui_event_seq: int = 0

    def set_output_dir(self, output_dir: str | Path) -> None:
        with self._lock:
            self.output_dir = Path(output_dir).resolve()

    def register_recent_midi(self, midi_path: str | Path, *, reference_audio: Optional[str | Path] = None) -> None:
        """将刚生成或打开的 MIDI 记入会话置顶列表，方便校谱台内部秒切。"""
        mp = Path(midi_path).resolve()
        if not mp.is_file():
            return
        folder = mp.parent.parent if mp.parent.name.lower() in ("midi", "midis", "scores") else mp.parent
        entry = {
            "path": str(mp),
            "name": mp.name,
            "song": folder.name or mp.stem,
            "role": _friendly_midi_role_label(mp),
            "label": f"{folder.name or mp.stem} · {_friendly_midi_role_label(mp)}",
            "ref_audio": str(Path(reference_audio).resolve()) if reference_audio and Path(reference_audio).is_file() else "",
            "mtime": mp.stat().st_mtime,
        }
        with self._lock:
            self._recent_entries = [e for e in self._recent_entries if e["path"] != entry["path"]]
            self._recent_entries.insert(0, entry)
            self._recent_entries = self._recent_entries[:24]

    def list_workspace_midis(self) -> List[Dict[str, Any]]:
        """合并当前会话置顶成果与输出目录扫描到的最近 MIDI 乐谱（去重）。"""
        with self._lock:
            recent = [e for e in self._recent_entries if Path(e["path"]).is_file()]
            out_dir = self.output_dir
        scanned = scan_workspace_midis(out_dir, limit=36)
        merged: List[Dict[str, Any]] = []
        seen = set()
        for item in recent + scanned:
            p = item["path"]
            if p not in seen:
                seen.add(p)
                merged.append(item)
        return merged[:36]

    def open_workspace_midi(self, target_path_str: str) -> Dict[str, Any]:
        """仅允许打开成果工作区白名单内的 MIDI 文件，保障本地安全。"""
        target = Path(target_path_str).resolve()
        allowed = {item["path"]: item for item in self.list_workspace_midis()}
        if str(target) not in allowed:
            raise PermissionError("目标文件不在当前成谱工作区列表内")
        ref = allowed[str(target)].get("ref_audio") or None
        return self.open_midi(target, reference_audio=ref)

    def set_on_saved_callback(self, cb: Optional[Callable[[Path], None]]) -> None:
        with self._lock:
            self._on_saved_cb = cb

    def open_midi(self, midi_path: str | Path, *, reference_audio: Optional[str | Path] = None) -> Dict[str, Any]:
        """载入指定 MIDI 文件，并自动或手动关联同源参考音频。"""
        mp = Path(midi_path).resolve()
        doc = load_midi_document(mp)

        ref_path: Optional[Path] = None
        if reference_audio is not None:
            from core.pipeline import SUPPORTED_AUDIO_EXTENSIONS

            cand = Path(reference_audio).resolve()
            if cand.is_file() and cand.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                ref_path = cand
        if ref_path is None:
            ref_path = find_matching_reference_audio(mp)

        with self._lock:
            self._document = doc
            self._clear_score_context()
            self._midi_path = mp
            self._drafts = load_drafts(self.session_dir, mp)
            self._audio_path = ref_path
            self._audio_version += 1
            self._revision += 1
        self.register_recent_midi(mp, reference_audio=ref_path)
        return self.get_bootstrap_payload()

    def set_reference_audio(self, audio_path: Optional[str | Path]) -> Dict[str, Any]:
        """切换或清除当前关联的参考音频文件。"""
        ref: Optional[Path] = None
        if audio_path:
            cand = Path(audio_path).resolve()
            if not cand.is_file():
                raise FileNotFoundError(f"找不到参考音频文件: {cand}")
            ref = cand
        with self._lock:
            self._audio_path = ref
            self._audio_version += 1
            self._revision += 1
            return self.get_bootstrap_payload()

    def _clear_score_context(self):
        """换谱时清空旧选区与预览，避免相同的音符编号指向新工程。"""
        self._score_id = secrets.token_hex(12)
        self._drafts = []
        self._selection_snapshots.clear()
        self._ui_context.pop("mixer", None)
        self._ui_context.pop("score_preview", None)
        self._ui_context.update(
            selected_note_ids=[], active_track_index=0, previews=[], playhead_sec=0.0,
            loop={"enabled": False, "start": 0.0, "end": 0.0},
        )

    def reset_blank(self) -> Dict[str, Any]:
        with self._lock:
            self._document = create_blank_document()
            self._clear_score_context()
            self._midi_path = None
            self._audio_path = None
            self._audio_version += 1
            self._revision += 1
            return self.get_bootstrap_payload()

    def save_document(self, doc_payload: Dict[str, Any], target_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """将前端传来的编辑后 JSON 保存到目标路径（默认覆盖当前已打开文件）。"""
        with self._lock:
            dest: Optional[Path] = Path(target_path).resolve() if target_path else self._midi_path
            if dest is None:
                raise ValueError("尚未指定保存路径，请使用“另存为”选择目标 .mid 文件。")
            saved = save_midi_document(doc_payload, dest)
            draft_error = False
            if self._drafts and self._midi_path != saved:
                try:
                    save_drafts(self.session_dir, saved, self._drafts)
                except OSError:
                    draft_error = True
            self._midi_path = saved
            doc_copy = dict(doc_payload)
            doc_copy["file_path"] = str(saved)
            doc_copy["file_name"] = saved.name
            self._document = doc_copy
            self._revision += 1
            cb = self._on_saved_cb

        if cb is not None:
            try:
                cb(saved)
            except Exception:
                pass

        return {
            "ok": True,
            "draft_error": draft_error,
            "file_path": str(saved),
            "file_name": saved.name,
            "saved_at": time.strftime("%H:%M:%S"),
            "size_bytes": saved.stat().st_size,
        }

    def get_current_midi_path(self) -> Optional[Path]:
        with self._lock:
            return self._midi_path

    def get_current_audio_path(self) -> Optional[Path]:
        with self._lock:
            return self._audio_path

    def update_ui_context(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """接收钢琴窗防抖上报的实时选区/激活轨/播放头状态，并原子同步 live_context.json。"""
        with self._lock:
            if payload.get("score_id", self._score_id) != self._score_id:
                raise ValueError("工程已切换，忽略过期的同步请求")
            draft_error = False
            if "drafts" in payload:
                self._drafts = check_drafts(payload["drafts"])
                try:
                    save_drafts(self.session_dir, self._midi_path, self._drafts)
                except OSError:
                    draft_error = True
            if "score_preview" in payload:
                self._ui_context["score_preview"] = payload["score_preview"]
            if isinstance(payload.get("previews"), list):
                self._ui_context["previews"] = payload["previews"]
            sel_raw = payload.get("selected_note_ids")
            if sel_raw is not None and isinstance(sel_raw, list):
                self._ui_context["selected_note_ids"] = [str(x) for x in sel_raw]
            if "active_track_index" in payload:
                self._ui_context["active_track_index"] = max(0, int(payload.get("active_track_index") or 0))
            if "playhead_sec" in payload:
                self._ui_context["playhead_sec"] = max(0.0, float(payload.get("playhead_sec") or 0.0))
            if isinstance(payload.get("loop"), dict):
                lp = payload["loop"]
                self._ui_context["loop"] = {
                    "enabled": bool(lp.get("enabled", False)),
                    "start": max(0.0, float(lp.get("start") or 0.0)),
                    "end": max(0.0, float(lp.get("end") or 0.0)),
                }
            # 若前端附带未保存的最新文档副本，同步更新内存文档以便 m2i 实时读取未落盘修改
            if isinstance(payload.get("document"), dict) and "tracks" in payload["document"]:
                self._document = payload["document"]
            if isinstance(payload.get("mixer"), dict):
                self._ui_context["mixer"] = payload["mixer"]
            self._ui_context["updated_at"] = round(time.time(), 3)
            snap = self._build_ui_context_view_locked()

        self._persist_live_context(snap)
        return dict(snap, draft_error=draft_error)

    def create_selection_snapshot(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """将当前钢琴窗选区冻结为具名快照（s01, s02...），返回可直接粘贴给外部 Agent 的锚点。"""
        if isinstance(payload, dict):
            self.update_ui_context(payload)
        with self._lock:
            self._snapshot_seq += 1
            sid = f"s{self._snapshot_seq:02d}"
            ctx_copy = {
                "snapshot_id": sid,
                "active_track_index": int(self._ui_context.get("active_track_index") or 0),
                "selected_note_ids": list(self._ui_context.get("selected_note_ids") or []),
                "playhead_sec": float(self._ui_context.get("playhead_sec") or 0.0),
                "loop": dict(self._ui_context.get("loop") or {}),
                "created_at": time.strftime("%H:%M:%S"),
            }
            self._selection_snapshots[sid] = ctx_copy
            # 最多保留最近 32 份选区快照
            if len(self._selection_snapshots) > 32:
                oldest = next(iter(self._selection_snapshots))
                self._selection_snapshots.pop(oldest, None)

            tracks = self._document.get("tracks") or []
            tr_idx = ctx_copy["active_track_index"]
            tr_name = str(tracks[tr_idx].get("name") or f"Track {tr_idx + 1}") if 0 <= tr_idx < len(tracks) else "Unknown"
            tg = self._document.get("tempo_grid") or {}
            bpm = max(20.0, float(tg.get("bpm") or 120.0))
            bpb = max(1, int(tg.get("beats_per_bar") or 4))
            sel_set = set(ctx_copy["selected_note_ids"])
            sel_starts: List[float] = []
            for tr in tracks:
                for n in tr.get("notes") or []:
                    if str(n.get("id")) in sel_set:
                        sel_starts.append(float(n.get("start") or 0.0))
            if sel_starts:
                b_min = int((min(sel_starts) * (bpm / 60.0)) // bpb) + 1
                b_max = int((max(sel_starts) * (bpm / 60.0)) // bpb) + 1
                bars_str = f"{b_min}" if b_min == b_max else f"{b_min}-{b_max}"
            else:
                b_ph = int((ctx_copy["playhead_sec"] * (bpm / 60.0)) // bpb) + 1
                bars_str = f"{b_ph}"

            anchor = f'@m2i(sel={sid}, track="{tr_name}", bars={bars_str}, notes={len(sel_set)})'
            return {
                "ok": True,
                "snapshot_id": sid,
                "anchor": anchor,
                "note_count": len(sel_set),
                "track": tr_name,
                "bars": bars_str,
            }

    def _build_ui_context_view_locked(self, snapshot_id: Optional[str] = None) -> Dict[str, Any]:
        base = (
            self._selection_snapshots.get(snapshot_id)
            if snapshot_id and snapshot_id in self._selection_snapshots
            else self._ui_context
        )
        return {
            "ok": True,
            "file_name": str(self._document.get("file_name") or ""),
            "file_path": str(self._midi_path) if self._midi_path else "",
            "active_track_index": int(base.get("active_track_index") or 0),
            "selected_note_ids": list(base.get("selected_note_ids") or []),
            "previews": list(base.get("previews") or []),
            "score_preview": base.get("score_preview"),
            "mixer": base.get("mixer"),
            "playhead_sec": float(base.get("playhead_sec") or 0.0),
            "loop": dict(base.get("loop") or {"enabled": False, "start": 0.0, "end": 0.0}),
            "snapshot_id": snapshot_id if (snapshot_id and snapshot_id in self._selection_snapshots) else None,
            "available_snapshots": list(self._selection_snapshots.keys()),
            "updated_at": float(self._ui_context.get("updated_at") or 0.0),
        }

    def get_ui_context(self, *, snapshot_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            return self._build_ui_context_view_locked(snapshot_id=snapshot_id)

    def enqueue_ui_command(self, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """入队一条来自外部 m2i CLI 的反向 UI 控制指令（高亮定位、插入 AI 灵感草稿轨等）。"""
        with self._lock:
            self._ui_event_seq += 1
            ev = {
                "seq": self._ui_event_seq,
                "action": str(action),
                "params": dict(params or {}),
                "created_at": round(time.time(), 3),
            }
            self._ui_events.append(ev)
            if len(self._ui_events) > 64:
                self._ui_events = self._ui_events[-64:]
            return {"ok": True, "event": ev}

    def poll_ui_events(self, *, since_seq: int = 0) -> Dict[str, Any]:
        """供前端钢琴窗按序号增量拉取外部 Agent 下发的反向控制指令。"""
        with self._lock:
            events = [ev for ev in self._ui_events if int(ev["seq"]) > int(since_seq)]
            return {"ok": True, "latest_seq": self._ui_event_seq, "events": events}

    def _persist_live_context(self, snapshot: Dict[str, Any]) -> None:
        try:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            target = self.session_dir / "live_context.json"
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, target)
        except Exception:
            pass

    def get_draft(self, preview_id):
        with self._lock:
            summaries = self._ui_context.get("previews", [])
            if not preview_id:
                preview_id = next((d["id"] for d in summaries if d.get("active")), None)
            row = next((d for d in self._drafts if d["preview_id"] == preview_id), None)
            picked = next((d.get("picked") for d in summaries if d.get("id") == preview_id), None)
            return {"score_id": self._score_id, "draft": row, "picked": picked}

    def get_bootstrap_payload(self, *, include_drafts=True) -> Dict[str, Any]:
        with self._lock:
            audio_info: Optional[Dict[str, Any]] = None
            if self._audio_path is not None and self._audio_path.is_file():
                audio_info = {
                    "path": str(self._audio_path),
                    "name": self._audio_path.name,
                    "url": f"/api/audio?token={self.token}&v={self._audio_version}",
                    "browser_supported": self._audio_path.suffix.lower() in BROWSER_AUDIO_EXTENSIONS,
                }
            soundfonts = discover_soundfonts(self.models_dir)
            for sf in soundfonts:
                sf["url"] = f"/api/soundfonts/{sf['filename']}?token={self.token}"

            return {
                "token": self.token,
                "revision": self._revision,
                "ui_event_seq": self._ui_event_seq,
                "score_id": self._score_id,
                "drafts": self._drafts if include_drafts else [],
                "document": self._document,
                "audio": audio_info,
                "soundfonts": soundfonts,
                "workspace_midis": self.list_workspace_midis(),
            }


class MidiEditorHttpServer:
    """面向本地 QWebEngineView 的轻量线程 HTTP 服务器（附带 COOP/COEP 响应头）。"""

    def __init__(self, state: MidiEditorSessionState) -> None:
        self.state = state
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._port: int = 0

    @property
    def base_url(self) -> str:
        if not self._port:
            raise RuntimeError("MidiEditorHttpServer 尚未启动。")
        return f"http://127.0.0.1:{self._port}"

    @property
    def entry_url(self) -> str:
        return f"{self.base_url}/?token={self.state.token}"

    def start(self) -> str:
        if self._server is not None:
            return self.entry_url

        state = self.state

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # 静默标准访问日志，避免污染 GUI 终端
                return

            def _send_security_headers(self) -> None:
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.send_header("Cache-Control", "no-store")

            def _check_token(self, parsed_query: Dict[str, List[str]]) -> bool:
                q_tok = (parsed_query.get("token") or [""])[0]
                h_tok = self.headers.get("X-Editor-Token", "")
                return secrets.compare_digest(q_tok, state.token) or secrets.compare_digest(h_tok, state.token)

            def _send_json(self, status: int, data: Any) -> None:
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self._send_security_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_file(self, file_path: Path, *, head_only: bool = False) -> None:
                if not file_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "File Not Found")
                    return
                size = file_path.stat().st_size
                mime = _guess_mime(file_path)
                range_header = self.headers.get("Range")

                start = 0
                end = size - 1
                status = HTTPStatus.OK

                if range_header and range_header.startswith("bytes="):
                    try:
                        spec = range_header[6:].split(",")[0].strip()
                        s_part, e_part = spec.split("-", 1)
                        if s_part:
                            start = int(s_part)
                            end = int(e_part) if e_part else size - 1
                        else:
                            suffix = int(e_part)
                            start = max(0, size - suffix)
                            end = size - 1
                        if start < 0 or end >= size or start > end:
                            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                            self._send_security_headers()
                            self.send_header("Content-Range", f"bytes */{size}")
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        status = HTTPStatus.PARTIAL_CONTENT
                    except ValueError:
                        start, end, status = 0, size - 1, HTTPStatus.OK

                length = max(0, end - start + 1) if size > 0 else 0
                self.send_response(status)
                self._send_security_headers()
                self.send_header("Content-Type", mime)
                self.send_header("Accept-Ranges", "bytes")
                if status == HTTPStatus.PARTIAL_CONTENT:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()

                if head_only or length == 0:
                    return

                with open(file_path, "rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(131_072, remaining))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                            break
                        remaining -= len(chunk)

            def _resolve_static(self, rel_path: str) -> Optional[Path]:
                clean = unquote(rel_path).lstrip("/")
                if not clean:
                    clean = "index.html"
                cand = (state.web_root / clean).resolve()
                try:
                    cand.relative_to(state.web_root)
                except ValueError:
                    return None
                return cand if cand.is_file() else None

            def do_HEAD(self) -> None:  # noqa: N802
                self._handle_get(head_only=True)

            def do_GET(self) -> None:  # noqa: N802
                self._handle_get(head_only=False)

            def _handle_get(self, *, head_only: bool) -> None:
                parsed = urlparse(self.path)
                route = parsed.path
                query = parse_qs(parsed.query)

                if route == "/api/bootstrap":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    self._send_json(HTTPStatus.OK, state.get_bootstrap_payload(include_drafts="compact" not in query))
                    return

                if route == "/api/draft":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    self._send_json(HTTPStatus.OK, state.get_draft((query.get("id") or [""])[0]))
                    return

                if route == "/api/soundfonts":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    sfs = discover_soundfonts(state.models_dir)
                    for sf in sfs:
                        sf["url"] = f"/api/soundfonts/{sf['filename']}?token={state.token}"
                    self._send_json(HTTPStatus.OK, {"soundfonts": sfs})
                    return

                if route == "/api/workspace_midis":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    self._send_json(HTTPStatus.OK, {"workspace_midis": state.list_workspace_midis()})
                    return

                if route == "/api/ui-context":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    snap_id = (query.get("snapshot_id") or [None])[0]
                    self._send_json(HTTPStatus.OK, state.get_ui_context(snapshot_id=snap_id))
                    return

                if route == "/api/ui-events":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    try:
                        since = int((query.get("since") or ["0"])[0])
                    except ValueError:
                        since = 0
                    self._send_json(HTTPStatus.OK, state.poll_ui_events(since_seq=since))
                    return

                if route.startswith("/api/soundfonts/"):
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    fname = unquote(route[len("/api/soundfonts/") :]).strip("/")
                    if "/" in fname or "\\" in fname or ".." in fname or not fname:
                        self.send_error(HTTPStatus.BAD_REQUEST, "Invalid SoundFont name")
                        return
                    sf_root = (state.models_dir / "soundfonts").resolve()
                    target = (sf_root / fname).resolve()
                    try:
                        target.relative_to(sf_root)
                    except ValueError:
                        self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                        return
                    self._send_file(target, head_only=head_only)
                    return

                if route == "/api/audio":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    audio_path = state.get_current_audio_path()
                    if audio_path is None or not audio_path.is_file():
                        self.send_error(HTTPStatus.NOT_FOUND, "No reference audio")
                        return
                    self._send_file(audio_path, head_only=head_only)
                    return

                static_file = self._resolve_static(route)
                if static_file is not None:
                    self._send_file(static_file, head_only=head_only)
                    return
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                route = parsed.path
                query = parse_qs(parsed.query)

                if route == "/api/save":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    try:
                        content_len = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        content_len = 0
                    if content_len <= 0 or content_len > 64 * 1024 * 1024:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid payload size"})
                        return
                    try:
                        raw = self.rfile.read(content_len)
                        body = json.loads(raw.decode("utf-8"))
                        doc = body.get("document") if isinstance(body, dict) and "document" in body else body
                        target = body.get("target_path") if isinstance(body, dict) else None
                        result = state.save_document(doc, target_path=target)
                        self._send_json(HTTPStatus.OK, result)
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if route == "/api/open_workspace_midi":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    try:
                        content_len = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(max(0, min(content_len, 16384)))
                        body = json.loads(raw.decode("utf-8"))
                        target_path = str(body.get("path") or "")
                        payload = state.open_workspace_midi(target_path)
                        self._send_json(HTTPStatus.OK, {"ok": True, "bootstrap": payload})
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if route == "/api/ui-context":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    try:
                        content_len = int(self.headers.get("Content-Length", "0"))
                        if content_len <= 0 or content_len > 32 * 1024 * 1024:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid payload size"})
                            return
                        body = json.loads(self.rfile.read(content_len).decode("utf-8"))
                        snap = state.update_ui_context(body if isinstance(body, dict) else {})
                        self._send_json(HTTPStatus.OK, snap)
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if route == "/api/ui-snapshot":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    try:
                        content_len = int(self.headers.get("Content-Length", "0"))
                        body = json.loads(self.rfile.read(max(0, min(content_len, 32 * 1024 * 1024))).decode("utf-8")) if content_len > 0 else {}
                        snap = state.create_selection_snapshot(body if isinstance(body, dict) else None)
                        self._send_json(HTTPStatus.OK, snap)
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if route == "/api/ui-command":
                    if not self._check_token(query):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                        return
                    try:
                        content_len = int(self.headers.get("Content-Length", "0"))
                        body = json.loads(self.rfile.read(max(0, min(content_len, 8 * 1024 * 1024))).decode("utf-8"))
                        action = str(body.get("action") or "")
                        params = body.get("params") if isinstance(body.get("params"), dict) else {}
                        if not action:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing action"})
                            return
                        res = state.enqueue_ui_command(action, params)
                        self._send_json(HTTPStatus.OK, res)
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API route"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="MidiEditorHttpServer",
            daemon=True,
        )
        self._thread.start()
        self._write_session_discovery_file()
        return self.entry_url

    def _write_session_discovery_file(self) -> None:
        """将当前活跃本地服务连接信息原子写入 `.music2idea/session.json`，供外部 `m2i` CLI 自动发现。"""
        try:
            self.state.session_dir.mkdir(parents=True, exist_ok=True)
            sess_file = self.state.session_dir / "session.json"
            payload = {
                "base_url": self.base_url,
                "token": self.state.token,
                "pid": os.getpid(),
                "repo_root": str(self.state.models_dir.parent),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            tmp = sess_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, sess_file)
            self._session_file: Optional[Path] = sess_file
        except Exception:
            self._session_file = None

    def stop(self) -> None:
        sess_file = getattr(self, "_session_file", None)
        if sess_file is not None:
            try:
                if sess_file.is_file():
                    sess_file.unlink()
            except Exception:
                pass
            self._session_file = None
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._port = 0
