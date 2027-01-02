"""确定性音乐工程体检（Linter）、织体/律动指标与段落对比分析引擎。

用途：
1. `lint_midi_project` 提供可复核的谱面线索，无法判定演奏意图或实际听感。
2. `summarize_track_texture`: 计算每轨音域、密度、切分率、力度动态与常见织体特征提示；
3. `diff_bar_ranges`: 对比同一首歌的两个段落（如主歌 1 vs 主歌 2、副歌 1 vs 副歌 2）的乐器进退场、
   密度变化、音域抬升与和弦走向差异。
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.m2i.theory import (
    KeyEstimate,
    SemanticNote,
    analyze_harmony,
    bar_beat_to_time,
    compile_semantic_notes,
    compute_pedal_intervals,
    estimate_key,
    format_bar_beat,
    pitch_to_name,
    time_to_bar_beat,
)
from core.midi.schema import CanonicalTrack, MasterTempoGrid

# 常见乐器舒适音域参考（MIDI 音高上下限）
_COMFORT_RANGES: Dict[str, Tuple[int, int, str]] = {
    "vocal": (48, 84, "人声常规演唱音域 (C3–C6)"),
    "bass": (28, 60, "电贝斯常规音域 (E1–C4)"),
    "guitar": (40, 84, "吉他常规音域 (E2–C6)"),
    "piano": (21, 108, "88 键标准钢琴音域 (A0–C8)"),
}


@dataclass(frozen=True)
class LintIssue:
    """单条确定性工程体检问题。"""

    severity: str  # "warning" | "info"
    code: str
    track_name: str
    location: str
    message: str


def _infer_role_key(track: CanonicalTrack) -> str:
    text = f"{track.role} {track.name}".lower()
    if track.is_drum or "drum" in text or "鼓" in text:
        return "drums"
    if "vocal" in text or "人声" in text:
        return "vocal"
    # lead 和 bass 也可以是声部名称。先看明确乐器与 GM 音色，再用泛称。
    if "贝斯" in text or "electric bass" in text or track.role.lower() == "bass":
        return "bass"
    if "guitar" in text or "吉他" in text:
        return "guitar"
    if "piano" in text or "钢琴" in text or 0 <= track.program <= 7:
        return "piano"
    if "bass" in text or 32 <= track.program <= 39:
        return "bass"
    return "other"


def lint_midi_project(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    *,
    bar_start: Optional[int] = None,
    bar_end: Optional[int] = None,
) -> Dict[str, Any]:
    """执行确定性 MIDI 工程体检，输出结构化问题列表与汇总统计。"""
    key = estimate_key(tracks)
    sem_notes = compile_semantic_notes(tracks, grid, key)
    # 起音统计按小节筛选，碰撞还要计入从前面延续进来的低音（含踏板）。
    sounding = sem_notes
    if bar_start is not None:
        sem_notes = [n for n in sem_notes if n.bar >= bar_start]
    if bar_end is not None:
        sem_notes = [n for n in sem_notes if n.bar <= bar_end]

    left = bar_beat_to_time(bar_start, 1, grid) if bar_start else 0
    right = bar_beat_to_time(bar_end+1, 1, grid) if bar_end else float("inf")
    issues: List[LintIssue] = []

    # 1. 按轨检查：扒谱鬼音、音域越界、机械等力度、过长延音踏板
    by_track: Dict[int, List[SemanticNote]] = {}
    for sn in sem_notes:
        by_track.setdefault(sn.track_index, []).append(sn)

    for t_idx, tr in enumerate(tracks):
        notes = by_track.get(t_idx, [])
        if not notes:
            continue
        role_key = _infer_role_key(tr)

        # 1a. 疑似扒谱伪影统计
        artifacts = [n for n in notes if n.artifact_flags]
        if artifacts:
            sample_locs = ", ".join(
                f"{format_bar_beat(n.bar, n.beat)} {n.pitch_name}" for n in artifacts[:4]
            )
            issues.append(
                LintIssue(
                    severity="warning",
                    code="transcription_artifacts",
                    track_name=tr.name,
                    location=sample_locs,
                    message=f"{len(artifacts)} 个音符合短音、弱音或疑似泛音条件。先对照装饰音、幽灵音和有意加倍。",
                )
            )

        # 1b. 音域越界检查
        if role_key in _COMFORT_RANGES:
            lo, hi, desc = _COMFORT_RANGES[role_key]
            out_notes = [n for n in notes if n.pitch < lo or n.pitch > hi]
            if out_notes:
                worst = out_notes[0]
                issues.append(
                    LintIssue(
                        severity="warning",
                        code="register_out_of_range",
                        track_name=tr.name,
                        location=format_bar_beat(worst.bar, worst.beat),
                        message=f"有 {len(out_notes)} 个音符超出{desc}（例如 {worst.pitch_name}）。",
                    )
                )

        # 保留旧的机器可读代码，力度分布不能判断创作来源。
        if len(notes) >= 12:
            vels = [n.velocity for n in notes]
            vel_std = statistics.pstdev(vels)
            if vel_std < 2.2:
                issues.append(
                    LintIssue(
                        severity="info",
                        code="flat_velocity_ai_tell",
                        track_name=tr.name,
                        location="全段",
                        message=f"触键力度均值 {statistics.mean(vels):.1f}，标准差 {vel_std:.1f}。固定采样、循环或控制器塑形可有意保持等力度。",
                    )
                )

        # 仅报告实测的踩下和松开。悬空踏板的估算尾长不能当作实测时值。
        pedal_ivs = compute_pedal_intervals(tr.control_changes)
        releases = {c.time for c in tr.control_changes if c.number == 64 and c.value < 64}
        long_pedals = [(s, e) for s, e in pedal_ivs if e in releases and e-s >= 3.2 and s < right and e > left]
        if long_pedals:
            b0, bt0 = time_to_bar_beat(long_pedals[0][0], grid)
            issues.append(
                LintIssue(
                    severity="info",
                    code="muddy_long_pedal",
                    track_name=tr.name,
                    location=format_bar_beat(b0, bt0),
                    message=f"{len(long_pedals)} 段 CC64 持续至少 3.2 秒，与查询范围相交。复核换和声时的余响，长踏板也可用于共鸣。",
                )
            )

    # 2. 跨轨低频碰撞检查（两个以上非鼓轨在 C3=48 以下同时发声且音程为小二度/大二度）
    low_notes = [n for n in sounding if not n.is_drum and n.pitch < 48 and not n.artifact_flags
                 and (bar_end is None or n.bar <= bar_end)]
    low_clashes: List[Tuple[str, str]] = []
    for i in range(len(low_notes)):
        a = low_notes[i]
        for j in range(i + 1, len(low_notes)):
            b = low_notes[j]
            if b.start_sec >= a.effective_end_sec:
                break
            if min(a.effective_end_sec, b.effective_end_sec) <= left:
                continue
            if a.track_index == b.track_index:
                continue
            iv = abs(a.pitch - b.pitch)
            if iv in (1, 2):
                loc = format_bar_beat(*time_to_bar_beat(max(left, b.start_sec), grid))
                low_clashes.append((loc, f"{a.track_name}({a.pitch_name}) × {b.track_name}({b.pitch_name})"))
                if len(low_clashes) >= 5:
                    break
        if len(low_clashes) >= 5:
            break

    if low_clashes:
        sample = "; ".join(f"{loc} {desc}" for loc, desc in low_clashes[:3])
        issues.append(
            LintIssue(
                severity="warning",
                code="low_end_masking_clash",
                track_name="多轨低频",
                location=low_clashes[0][0],
                message=f"C3 以下跨轨二度重叠。结合音色、重音和后续走向判断是否保留。{sample}",
            )
        )

    # 3. 跨轨近同步同音只表明声部重合，无法区分刻意加倍和转谱串音。
    non_drum_indices = [i for i, tr in enumerate(tracks) if not tr.is_drum and len(by_track.get(i, [])) >= 20]
    if len(non_drum_indices) >= 3:
        # 仅将主力轨（非 synth_misc/other 或音符数排前）纳入参照集
        sorted_by_cnt = sorted(non_drum_indices, key=lambda i: len(by_track[i]), reverse=True)
        for ti in non_drum_indices:
            tr = tracks[ti]
            t_notes = [n for n in by_track[ti] if not n.artifact_flags]
            if len(t_notes) < 20:
                continue
            # 构造其他更主力或核心分轨的音高起始索引
            ref_by_pitch: Dict[int, List[float]] = {}
            ref_names: List[str] = []
            for rj in sorted_by_cnt:
                if rj == ti:
                    continue
                rtr = tracks[rj]
                # 只对比核心轨或音符量更大的同级轨，避免双向互报
                is_stronger = (len(by_track[rj]) > len(by_track[ti])) or (
                    tr.role in ("synth_misc", "other") and rtr.role not in ("synth_misc", "other")
                )
                if not is_stronger:
                    continue
                ref_names.append(rtr.name)
                for rn in by_track[rj]:
                    if not rn.artifact_flags:
                        ref_by_pitch.setdefault(rn.pitch, []).append(rn.start_sec)
            if not ref_by_pitch:
                continue
            for arr in ref_by_pitch.values():
                arr.sort()
            dup_hits = 0
            for tn in t_notes:
                cands = ref_by_pitch.get(tn.pitch)
                if not cands:
                    continue
                # 二分检查 ±0.11s 同起音重复
                lo_i, hi_i = 0, len(cands) - 1
                found = False
                while lo_i <= hi_i:
                    mid = (lo_i + hi_i) // 2
                    diff = cands[mid] - tn.start_sec
                    if abs(diff) <= 0.11:
                        found = True
                        break
                    if diff < 0:
                        lo_i = mid + 1
                    else:
                        hi_i = mid - 1
                if found:
                    dup_hits += 1
            dup_ratio = dup_hits / float(len(t_notes))
            if dup_hits >= 15 and dup_ratio >= 0.30:
                issues.append(
                    LintIssue(
                    severity="info",
                        code="cross_track_bleed_duplicates",
                        track_name=tr.name,
                        location="全段",
                        message=(
                            f"{dup_hits}/{len(t_notes)} 音（{dup_ratio * 100:.0f}%）与其他轨同音高且起音相差不超过 110 毫秒。"
                            "可能是齐奏、音色加倍或转谱串音。比较撤掉一层前后的音头与主体厚度。"
                        ),
                    )
                )

    # 4. 弦乐/管乐异常截断短音提示（区分真实短断奏与过比例 <80ms 暴力截断）
    sustained_progs = set(range(40, 44)) | {48, 49} | set(range(56, 76))
    for ti, tr in enumerate(tracks):
        if tr.is_drum or tr.program not in sustained_progs:
            continue
        t_notes = [n for n in by_track.get(ti, []) if not n.artifact_flags]
        if len(t_notes) < 25:
            continue
        clipped = [n for n in t_notes if (n.end_sec - n.start_sec) < 0.08]
        clip_ratio = len(clipped) / float(len(t_notes))
        if len(clipped) >= 10 and clip_ratio >= 0.22:
            issues.append(
                LintIssue(
                    severity="info",
                    code="clipped_sustained_durations",
                    track_name=tr.name,
                    location=format_bar_beat(clipped[0].bar, clipped[0].beat),
                    message=(
                        f"有 {len(clipped)}/{len(t_notes)} 音（{clip_ratio * 100:.0f}%）时值短于 80ms，"
                        "对照邻句的断奏、跳弓、吐音与音源实际释放。"
                    ),
                )
            )

    return {
        "key": key.name,
        "issue_count": len(issues),
        "warnings": sum(1 for x in issues if x.severity == "warning"),
        "infos": sum(1 for x in issues if x.severity == "info"),
        "issues": [
            {
                "severity": x.severity,
                "code": x.code,
                "track": x.track_name,
                "location": x.location,
                "message": x.message,
            }
            for x in issues
        ],
    }


def summarize_track_texture(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    key: Optional[KeyEstimate] = None,
    *,
    bar_start: Optional[int] = None,
    bar_end: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """计算各轨在指定小节区间内的音域、密度、复音数、切分比与织体画像。"""
    resolved_key = key or estimate_key(tracks)
    sem_notes = compile_semantic_notes(tracks, grid, resolved_key)
    if bar_start is not None:
        sem_notes = [n for n in sem_notes if n.bar >= bar_start]
    if bar_end is not None:
        sem_notes = [n for n in sem_notes if n.bar <= bar_end]

    by_track: Dict[int, List[SemanticNote]] = {}
    for sn in sem_notes:
        if not sn.artifact_flags:
            by_track.setdefault(sn.track_index, []).append(sn)

    summaries: List[Dict[str, Any]] = []
    for t_idx, tr in enumerate(tracks):
        notes = by_track.get(t_idx, [])
        if not notes:
            summaries.append(
                {
                    "track_index": t_idx,
                    "name": tr.name,
                    "is_drum": tr.is_drum,
                    "note_count": 0,
                    "active_bars": 0,
                    "notes_per_bar": 0.0,
                }
            )
            continue

        bars_hit = sorted({n.bar for n in notes})
        span_bars = max(1, (bar_end - bar_start + 1) if (bar_start and bar_end) else (bars_hit[-1] - bars_hit[0] + 1))
        pitches = [n.pitch for n in notes]
        vels = [n.velocity for n in notes]
        sync_ratio = sum(1 for n in notes if n.is_syncopated) / len(notes)
        pedal_ratio = sum(1 for n in notes if n.pedal_sustained) / len(notes)

        # 估算同时发声平均复音数（按 0.05s 起音聚类判断柱式 vs 分解/单音）
        clusters: List[int] = []
        idx = 0
        while idx < len(notes):
            t0 = notes[idx].start_sec
            cnt = 1
            j = idx + 1
            while j < len(notes) and abs(notes[j].start_sec - t0) <= 0.045:
                cnt += 1
                j += 1
            clusters.append(cnt)
            idx = j
        avg_simultaneous = sum(clusters) / max(1, len(clusters))

        if tr.is_drum:
            texture_hint = "打击乐律动层"
        elif avg_simultaneous >= 2.3:
            texture_hint = "偏柱式和弦/厚重多声部"
        elif avg_simultaneous >= 1.35:
            texture_hint = "混合和弦与分解织体"
        elif (len(notes) / span_bars) >= 6.0:
            texture_hint = "高密度单音流动/琶音线"
        else:
            texture_hint = "单音旋律或低音线条"

        summaries.append(
            {
                "track_index": t_idx,
                "name": tr.name,
                "is_drum": tr.is_drum,
                "note_count": len(notes),
                "active_bars": len(bars_hit),
                "notes_per_bar": round(len(notes) / span_bars, 2),
                "pitch_min": pitch_to_name(min(pitches), prefer_flats=resolved_key.prefer_flats, is_drum=tr.is_drum),
                "pitch_max": pitch_to_name(max(pitches), prefer_flats=resolved_key.prefer_flats, is_drum=tr.is_drum),
                "avg_velocity": round(sum(vels) / len(vels), 1),
                "velocity_std": round(statistics.pstdev(vels) if len(vels) > 1 else 0.0, 1),
                "syncopation_ratio": round(sync_ratio, 3),
                "pedal_ratio": round(pedal_ratio, 3),
                "avg_chord_size": round(avg_simultaneous, 2),
                "texture_hint": texture_hint,
            }
        )
    return summaries


def diff_bar_ranges(
    tracks: Sequence[CanonicalTrack],
    grid: MasterTempoGrid,
    *,
    a_start: int,
    a_end: int,
    b_start: int,
    b_end: int,
) -> Dict[str, Any]:
    """对比同一首曲目两个小节区间（如主歌 1 vs 主歌 2）的编曲层次与和声差异。"""
    key = estimate_key(tracks)
    tex_a = {item["track_index"]: item for item in summarize_track_texture(tracks, grid, key, bar_start=a_start, bar_end=a_end)}
    tex_b = {item["track_index"]: item for item in summarize_track_texture(tracks, grid, key, bar_start=b_start, bar_end=b_end)}
    _, harm_a = analyze_harmony(tracks, grid, key, bar_start=a_start, bar_end=a_end, step_beats=2.0)
    _, harm_b = analyze_harmony(tracks, grid, key, bar_start=b_start, bar_end=b_end, step_beats=2.0)

    entered: List[str] = []
    exited: List[str] = []
    track_deltas: List[Dict[str, Any]] = []

    for idx, tr in enumerate(tracks):
        a = tex_a[idx]
        b = tex_b[idx]
        if a["note_count"] == 0 and b["note_count"] > 0:
            entered.append(tr.name)
        elif a["note_count"] > 0 and b["note_count"] == 0:
            exited.append(tr.name)

        if a["note_count"] > 0 or b["note_count"] > 0:
            track_deltas.append(
                {
                    "track": tr.name,
                    "notes_per_bar_a": a["notes_per_bar"],
                    "notes_per_bar_b": b["notes_per_bar"],
                    "density_delta": round(b["notes_per_bar"] - a["notes_per_bar"], 2),
                    "vel_a": a.get("avg_velocity", 0.0),
                    "vel_b": b.get("avg_velocity", 0.0),
                    "range_a": f"{a.get('pitch_min', '-')}~{a.get('pitch_max', '-')}",
                    "range_b": f"{b.get('pitch_min', '-')}~{b.get('pitch_max', '-')}",
                }
            )

    chords_a = [c.symbol for c in harm_a if c.symbol != "N.C."]
    chords_b = [c.symbol for c in harm_b if c.symbol != "N.C."]
    return {
        "key": key.name,
        "range_a": f"B{a_start}-B{a_end}",
        "range_b": f"B{b_start}-B{b_end}",
        "entered_tracks": entered,
        "exited_tracks": exited,
        "track_deltas": track_deltas,
        "chords_a": chords_a,
        "chords_b": chords_b,
        "harmony_changed": chords_a != chords_b,
    }
