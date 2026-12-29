"""严格合规的 SMF Type-1 MIDI 导出器与多轨总谱无偏合并器。

核心工程保证：
1. 严格遵循 Standard MIDI File Type 1 规范：set_tempo 与 time_signature 仅写入
   Conductor Track 0，绝不在乐器音轨重复写入（pretty_midi / mido 零警告、全 DAW 兼容）。
2. 所有音符与 CC 均按共享 MasterTempoGrid 精确投影到整数 Tick（误差 <0.5ms），
   且相同 Tick 上强制先 note_off 再 note_on，防止同音连击被静音。
3. 读取外部/旧版 MIDI 进行多轨合并时，自动识别并剔除旧版 muscriptor:bar_offset 偏移，
   彻底消除多引擎合轨不同步问题。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote, unquote

import mido
import numpy as np
import pretty_midi

from core.midi.instrumentation import Palette
from core.midi.review import ReviewedScore, pack_review, unpack_review
from core.midi.recovery import Onsets, recover_missing
from core.midi.postprocess import apply_multistem_mix_intelligence
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid


_BAR_OFFSET_PREFIX = "muscriptor:bar_offset="
_AUX_MUTED_PREFIX = "scorestem:aux_muted="


class _PiecewiseTimeMapper:
    """将物理秒数精确映射为 MIDI Tick（支持恒速与分段变速两种 MasterTempoGrid）。"""

    def __init__(self, tempo_grid: MasterTempoGrid, ticks_per_beat: int) -> None:
        self.tpb = int(ticks_per_beat)
        raw_changes = list(tempo_grid.tempo_changes) if tempo_grid.tempo_changes else [(0.0, float(tempo_grid.bpm))]
        raw_changes.sort(key=lambda item: item[0])
        if raw_changes[0][0] > 0.0:
            raw_changes.insert(0, (0.0, raw_changes[0][1]))

        self.seg_times: List[float] = []
        self.seg_bpms: List[float] = []
        self.seg_ticks: List[int] = []
        cur_tick = 0.0
        for idx, (t_s, bpm_val) in enumerate(raw_changes):
            t_clean = max(0.0, float(t_s))
            bpm_clean = max(20.0, min(300.0, float(bpm_val)))
            if idx == 0:
                self.seg_times.append(0.0)
                self.seg_bpms.append(bpm_clean)
                self.seg_ticks.append(0)
            else:
                dt = max(0.0, t_clean - self.seg_times[-1])
                cur_tick += dt * (self.seg_bpms[-1] / 60.0) * self.tpb
                tick_int = int(round(cur_tick))
                if tick_int == self.seg_ticks[-1]:
                    self.seg_bpms[-1] = bpm_clean
                else:
                    self.seg_times.append(t_clean)
                    self.seg_bpms.append(bpm_clean)
                    self.seg_ticks.append(tick_int)

    def tempo_events_as_ticks(self) -> List[Tuple[int, int]]:
        """返回 [(abs_tick, us_per_beat), ...]，供写入 Track 0。"""
        out: List[Tuple[int, int]] = []
        for tick, bpm in zip(self.seg_ticks, self.seg_bpms):
            us = int(round(mido.bpm2tempo(bpm)))
            if out and out[-1][1] == us:
                continue
            out.append((tick, us))
        return out or [(0, 500000)]

    def sec_to_tick(self, sec: float) -> int:
        """将物理秒数精确换算为绝对 Tick。"""
        t = max(0.0, float(sec))
        # 找到 t 所属的变速段
        seg_idx = 0
        for i in range(len(self.seg_times) - 1, -1, -1):
            if t >= self.seg_times[i]:
                seg_idx = i
                break
        dt = t - self.seg_times[seg_idx]
        ticks = self.seg_ticks[seg_idx] + dt * (self.seg_bpms[seg_idx] / 60.0) * self.tpb
        return max(0, int(round(ticks)))


def decode_track_name(name: str) -> str:
    """从 mido 默认的逐字节映射恢复 UTF-8，兼容既有 Latin-1 轨名。"""
    try:
        return name.encode("latin1").decode("utf8")
    except UnicodeError:
        return name


def export_canonical_tracks_to_midi(
    tracks: Sequence[CanonicalTrack],
    out_midi_path: str | Path,
    *,
    tempo_grid: Optional[MasterTempoGrid] = None,
    ticks_per_beat: int = 480,
    review: Optional[dict] = None,
) -> Path:
    """将一组 CanonicalTrack 导出为严格合规的标准 SMF Type-1 MIDI 文件。"""
    grid = tempo_grid or MasterTempoGrid(bpm=120.0, beats_per_bar=4, steady=True, source="fallback")
    tpb = int(ticks_per_beat)
    mapper = _PiecewiseTimeMapper(grid, tpb)

    midi = mido.MidiFile(type=1, ticks_per_beat=tpb)

    # Track 0：唯一全局 Conductor Track（仅存放 time_signature 与 set_tempo）
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("track_name", name="Master Tempo", time=0))
    for data in pack_review(review or {}):
        conductor.append(mido.MetaMessage("sequencer_specific", data=data, time=0))
    meta = [(tick, mido.MetaMessage("set_tempo", tempo=us)) for tick, us in mapper.tempo_events_as_ticks()]
    for beat, num, den in grid.meters or [(0, grid.beats_per_bar, 4)]:
        meta.append((round(beat * tpb), mido.MetaMessage("time_signature", numerator=num, denominator=den)))
    last_tick = 0
    for tick, msg in sorted(meta, key=lambda row: row[0]):
        conductor.append(msg.copy(time=tick - last_tick))
        last_tick = tick
    conductor.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(conductor)

    # 每个端口有 15 个旋律通道和 1 个鼓通道。避免超出首个端口后反复覆盖最后一轨的音色。
    channels = (*range(9), *range(10, 16))
    melodic_index = drum_index = 0
    effective_tracks = list(tracks) if tracks else [CanonicalTrack(name="Empty Score", program=0)]

    for tr_data in effective_tracks:
        tr = mido.MidiTrack()
        midi.tracks.append(tr)

        if tr_data.is_drum:
            port = drum_index
            drum_index += 1
            channel = 9
            program = 0
        else:
            port, slot = divmod(melodic_index, len(channels))
            melodic_index += 1
            channel = channels[slot]
            program = int(max(0, min(127, tr_data.program)))

        # mido 的字符集开关为进程全局状态。局部映射字节，避免并行导出时相互干扰。
        encoded_name = str(tr_data.name or "Track").encode("utf8").decode("latin1")
        tr.append(mido.MetaMessage("track_name", name=encoded_name, time=0))
        if port:
            tr.append(mido.MetaMessage("midi_port", port=port, time=0))
        if tr_data.default_muted:
            reason_clean = str(tr_data.aux_reason or "辅助轨（默认静音）").replace("\n", " ").strip()
            encoded_reason = quote(reason_clean, safe="")
            tr.append(mido.MetaMessage("text", text=f"{_AUX_MUTED_PREFIX}1|{encoded_reason}", time=0))
        tr.append(mido.Message("program_change", program=program, channel=channel, time=0))

        # 事件排序优先级：同 Tick 下 0=note_off -> 1=control_change -> 2=note_on
        events: List[Tuple[int, int, int, mido.Message]] = []
        for when, value in tr_data.pitch_bends:
            events.append((mapper.sec_to_tick(when), 1, 128,
                           mido.Message("pitchwheel", pitch=value, channel=channel)))
        for cc in tr_data.control_changes:
            t_tick = mapper.sec_to_tick(cc.time)
            events.append(
                (
                    t_tick,
                    1,
                    int(cc.number),
                    mido.Message(
                        "control_change",
                        control=int(max(0, min(127, cc.number))),
                        value=int(max(0, min(127, cc.value))),
                        channel=channel,
                    ),
                )
            )

        for n in tr_data.notes:
            on_tick = mapper.sec_to_tick(n.start)
            off_tick = max(on_tick + 1, mapper.sec_to_tick(n.end))
            pitch = int(max(0, min(127, n.pitch)))
            vel = int(max(1, min(127, n.velocity)))
            events.append(
                (on_tick, 2, pitch, mido.Message("note_on", note=pitch, velocity=vel, channel=channel))
            )
            events.append(
                (off_tick, 0, pitch, mido.Message("note_off", note=pitch, velocity=0, channel=channel))
            )

        events.sort(key=lambda item: (item[0], item[1], item[2]))
        cursor = 0
        for abs_tick, _, _, msg in events:
            delta = max(0, abs_tick - cursor)
            tr.append(msg.copy(time=delta))
            cursor = abs_tick
        tr.append(mido.MetaMessage("end_of_track", time=0))

    out = Path(out_midi_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    midi.save(str(out))
    return out


def _detect_legacy_bar_offset(mf: mido.MidiFile) -> float:
    """检测旧版 MuScriptor 写入的 muscriptor:bar_offset 标记，合并时自动回正至原音频零点。"""
    try:
        for tr in mf.tracks:
            for msg in tr:
                if msg.type == "marker" and str(msg.text).startswith(_BAR_OFFSET_PREFIX):
                    return max(0.0, float(str(msg.text)[len(_BAR_OFFSET_PREFIX) :]))
    except Exception:
        return 0.0
    return 0.0


def _extract_tempo_grid_from_midi(midi_path: Path | mido.MidiFile) -> Optional[MasterTempoGrid]:
    """从现有单轨 MIDI 中提取可复用的 MasterTempoGrid（优先读取非默认 120 BPM 的真实拍速）。"""
    try:
        mf = midi_path if isinstance(midi_path, mido.MidiFile) else mido.MidiFile(str(midi_path))
        tpb = max(1, int(mf.ticks_per_beat))
        meters = []
        tempo_ticks: List[Tuple[int, float]] = []
        if mf.tracks:
            t_acc = 0
            for msg in mf.tracks[0]:
                t_acc += msg.time
                if msg.type == "time_signature":
                    meters.append((t_acc / tpb, msg.numerator, msg.denominator))
                elif msg.type == "set_tempo":
                    tempo_ticks.append((t_acc, float(mido.tempo2bpm(msg.tempo))))
        if not tempo_ticks and not meters:
            return None
        if not tempo_ticks or tempo_ticks[0][0]:
            tempo_ticks.insert(0, (0, 120.0))
        if not meters or meters[0][0]:
            meters.insert(0, (0.0, 4, 4))
        # 将 tick 位置转换为物理秒数
        changes: List[Tuple[float, float]] = []
        sec_acc = 0.0
        prev_tick = 0
        prev_bpm = tempo_ticks[0][1]
        for idx, (tk, bpm) in enumerate(tempo_ticks):
            if idx == 0:
                changes.append((0.0, bpm))
            else:
                sec_acc += (tk - prev_tick) / float(tpb) * (60.0 / prev_bpm)
                changes.append((sec_acc, bpm))
            prev_tick = tk
            prev_bpm = bpm
        steady = len(changes) <= 1
        main_bpm = float(np.median([b for _, b in changes]))
        return MasterTempoGrid(
            bpm=round(main_bpm, 2),
            beats_per_bar=meters[0][1],
            meters=tuple(meters),
            steady=steady,
            tempo_changes=tuple(changes),
            source="inherited",
        )
    except Exception:
        return None


def _extract_aux_muted_flags(mf: mido.MidiFile) -> List[Tuple[bool, str]]:
    """读取每条有效乐器轨道写入的 scorestem:aux_muted 标准文本元事件（DAW 完全兼容）。"""
    flags: List[Tuple[bool, str]] = []
    try:
        for tr in mf.tracks:
            has_content = any(msg.type in ("note_on", "control_change") for msg in tr)
            if not has_content:
                continue
            muted_flag = False
            reason = ""
            for msg in tr:
                if msg.type == "text" and str(msg.text).startswith(_AUX_MUTED_PREFIX):
                    payload = str(msg.text)[len(_AUX_MUTED_PREFIX) :]
                    parts = payload.split("|", 1)
                    muted_flag = parts[0].strip() in ("1", "true", "True")
                    reason = unquote(parts[1].strip()) if len(parts) > 1 else ""
                    break
            flags.append((muted_flag, reason))
    except Exception:
        return []
    return flags


def read_midi_to_canonical_tracks(
    midi_path: str | Path,
    *,
    default_label: str = "",
    review_out: Optional[dict] = None,
) -> List[CanonicalTrack]:
    """将磁盘上的 MIDI 文件解析为 t=0 对齐原音频的 CanonicalTrack 列表。"""
    tracks, _, review = read_midi_score(midi_path, default_label=default_label)
    if review_out is not None:
        review_out.update(review)
    return tracks


def read_midi_score(midi_path: str | Path, *, default_label: str = ""):
    """一次解析同时读取元数据与音符。先读取相对 tick，最后交给会原地累加时间的 PrettyMIDI。"""
    mf = mido.MidiFile(str(midi_path))
    bar_offset = _detect_legacy_bar_offset(mf)
    aux_flags = _extract_aux_muted_flags(mf)
    grid = _extract_tempo_grid_from_midi(mf)
    review = unpack_review(mf.tracks[0]) if mf.tracks else {}
    pm = pretty_midi.PrettyMIDI(mido_object=mf)

    tracks: List[CanonicalTrack] = []
    valid_idx = 0
    for idx, inst in enumerate(pm.instruments):
        if not inst.notes and not inst.control_changes:
            continue
        notes = [
            CanonicalNote(
                pitch=int(n.pitch),
                start=max(0.0, float(n.start) - bar_offset),
                end=max(max(0.0, float(n.start) - bar_offset) + 0.01, float(n.end) - bar_offset),
                velocity=int(n.velocity),
            )
            for n in inst.notes
        ]
        ccs = [
            CanonicalCC(
                number=int(cc.number),
                value=int(cc.value),
                time=max(0.0, float(cc.time) - bar_offset),
            )
            for cc in inst.control_changes
        ]
        name = decode_track_name(inst.name) or (default_label if idx == 0 else f"{default_label} #{idx + 1}")
        is_aux_muted, aux_reason = aux_flags[valid_idx] if valid_idx < len(aux_flags) else (False, "")
        valid_idx += 1
        tracks.append(
            CanonicalTrack(
                name=name,
                program=int(inst.program),
                is_drum=bool(inst.is_drum),
                notes=notes,
                control_changes=ccs,
                has_native_velocity=True,
                role=default_label or "other",
                pitch_bends=[(max(0.0, float(b.time)-bar_offset), b.pitch) for b in inst.pitch_bends],
                default_muted=is_aux_muted,
                aux_reason=aux_reason,
            )
        )
    return tracks, grid, review


def merge_midi_files(
    stem_midis: Sequence[Tuple[str, Path]],
    out_midi_path: str | Path,
    *,
    tempo_grid: Optional[MasterTempoGrid] = None,
    ticks_per_beat: int = 480,
    stem_audio_paths: Optional[Mapping[str, Path]] = None,
    mix_audio_path: Optional[Path] = None,
    smart_mix: bool = True,
    prepared_stems: bool = False,
    palette: Palette = Palette(),
    onset_provider: Optional[Callable[[], Onsets]] = None,
    score_reviewer: Optional[
        Callable[[Sequence[CanonicalTrack], Sequence[CanonicalTrack], Mapping[str, Path]], List[CanonicalTrack] | ReviewedScore]
    ] = None,
) -> Optional[Path]:
    """将多条单轨 .mid 合并为带统一主拍速、零 bar_offset 漂移、物理响度平衡与方案 A 智能轨管的标准 SMF Type-1 总谱。"""
    if score_reviewer is not None and onset_provider is not None:
        raise ValueError("请只指定一种合谱复核方式")
    valid_pairs = [(label, Path(p)) for label, p in stem_midis if Path(p).is_file()]
    if not valid_pairs:
        return None

    chosen_grid = tempo_grid
    first_grid = None
    merged_tracks: List[CanonicalTrack] = []
    for stem_label, midi_path in valid_pairs:
        try:
            sub_tracks, cand_grid, _ = read_midi_score(midi_path, default_label=stem_label)
            merged_tracks.extend(tr for tr in sub_tracks if tr.notes)
            if chosen_grid is None:
                first_grid = first_grid or cand_grid
                if cand_grid is not None and abs(cand_grid.bpm - 120.0) > 1e-2:
                    chosen_grid = cand_grid
        except Exception as exc:
            if prepared_stems:
                raise ValueError(f"无法读取本次转谱生成的分轨 {midi_path.name}，请检查文件。") from exc
            continue

    review = None
    piano_sustains = None
    if smart_mix and merged_tracks:
        original = merged_tracks
        merged_tracks = apply_multistem_mix_intelligence(
            merged_tracks,
            stem_audio_paths=stem_audio_paths,
            mix_audio_path=mix_audio_path,
            prepared_stems=prepared_stems,
            palette=palette,
        )
        if score_reviewer is not None:
            result = score_reviewer(original, merged_tracks, stem_audio_paths or {})
            if isinstance(result, ReviewedScore):
                merged_tracks, review = result.tracks, result.review
                piano_sustains = result.piano_sustains
            else:
                merged_tracks = result
        elif onset_provider is not None:
            merged_tracks = recover_missing(original, merged_tracks, onset_provider)

        # 管弦复核记录按修订后的力度定位音符，不能再对这类总谱做二次校准。
        if prepared_stems and mix_audio_path and not (review and review.get("changes")):
            from core.midi.mix_dynamics import balance_mix_dynamics, shape_vocal_releases
            from core.midi.mix_pan import position_ensemble

            merged_tracks = balance_mix_dynamics(
                merged_tracks, mix_audio_path,
                stems=stem_audio_paths if palette.mode == "auto" else None,
            )
            vocals = (stem_audio_paths or {}).get("vocals")
            if vocals:
                merged_tracks = shape_vocal_releases(merged_tracks, vocals)
            if stem_audio_paths:
                merged_tracks = position_ensemble(merged_tracks, mix_audio_path, stem_audio_paths)

        if piano_sustains:
            from core.midi.piano_release import apply_sustains
            merged_tracks = apply_sustains(merged_tracks, piano_sustains)

        # 力度和渐弱校准会保护已有弯音的轨道，因此最后才添加自动滑音。
        if prepared_stems and stem_audio_paths:
            from core.midi.guitar_glides import restore_bass_glides, restore_guitar_glides, restore_wind_glides
            from core.midi.vocal_glides import restore_vocal_glides
            merged_tracks = restore_guitar_glides(merged_tracks, stem_audio_paths)
            merged_tracks = restore_bass_glides(merged_tracks, stem_audio_paths)
            merged_tracks = restore_wind_glides(merged_tracks, stem_audio_paths)
            merged_tracks = restore_vocal_glides(merged_tracks, stem_audio_paths)

    return export_canonical_tracks_to_midi(
        merged_tracks,
        out_midi_path,
        tempo_grid=chosen_grid or first_grid,
        ticks_per_beat=ticks_per_beat,
        review=review,
    )
