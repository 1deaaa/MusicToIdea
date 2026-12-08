"""`m2i audit` — 文本大模型「代理听觉」声学质量审计命令（原声 vs MIDI 逐小节保真对照 + 心理声学粗糙度）。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from core.m2i.acoustic_audit import audit_midi_against_audio
from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.registry import CommandContext, CommandResult, register_command
from core.midi_editor_service import find_matching_reference_audio


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--audio", default=None, help="显式指定原曲或对应分轨音频路径（缺省自动探测关联原声）")
    parser.add_argument("--no-audio", action="store_true", help="跳过原声对照，仅执行纯符号心理声学粗糙度自检（适合全新原创草稿）")
    parser.add_argument("--bars", default=None, help="审计小节区间，例如 `1-16` 或 `17-24`")
    parser.add_argument("--track", default=None, help="仅审计指定轨道（如 `Piano`），推荐配合同轨分轨音频使用")
    parser.add_argument(
        "--scope",
        choices=("auto", "full_mix", "matched_stem"),
        default="auto",
        help="对照模式：auto(自动识别) / full_mix(对照整曲混音) / matched_stem(同轨分轨精准对照)",
    )
    parser.add_argument(
        "--include-muted",
        action="store_true",
        help="审计全总谱时一并计入方案 A 默认静音的辅助/串音轨（默认跳过已静音轨，使质检与真实听感一致）",
    )


@register_command(
    "audit",
    summary="代理听觉质检：将 MIDI 与原曲/分轨音频逐小节做色度、起音、包络、频段与粗糙度声学对照",
    category="02_analysis",
    configure_parser=_configure,
)
def handle_audit(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    score = load_score(ctx)
    bar_start, bar_end = parse_bar_range(args.bars)
    track_indices = resolve_track_indices(score.tracks, args.track)
    tracks = [score.tracks[i] for i in track_indices]
    skipped_muted = 0
    if not args.track and not args.include_muted:
        active_tracks = [t for t in tracks if not t.default_muted]
        if active_tracks:
            skipped_muted = len(tracks) - len(active_tracks)
            tracks = active_tracks

    audio_path: Optional[Path] = None
    if not args.no_audio:
        audio_path = Path(args.audio).expanduser().resolve() if args.audio else None
        if audio_path is None and score.live_client is not None:
            boot = score.live_client.get_bootstrap()
            a_meta = boot.get("audio") or {}
            if a_meta.get("path"):
                cand = Path(str(a_meta["path"]))
                if cand.is_file():
                    audio_path = cand
        if audio_path is None and score.file_path is not None:
            audio_path = find_matching_reference_audio(score.file_path)

    report = audit_midi_against_audio(
        tracks,
        score.tempo_grid,
        audio_path=audio_path,
        bar_start=bar_start,
        bar_end=bar_end,
        compare_scope=args.scope,
    )
    report["file_name"] = score.file_name
    report["skipped_muted_tracks"] = skipped_muted

    if report["mode"] == "symbolic_psychoacoustic_only":
        ov = report["overall"]
        lines = [
            f"## 代理听觉体检（纯符号心理声学模式）— `{score.file_name}` ({report['bar_range']})",
            f"- **说明**：{report['notes']}"
            + (f"（已跳过 {skipped_muted} 条静音辅助轨）" if skipped_muted else ""),
            f"- **平均粗糙度（Plomp-Levelt）**：`{ov['avg_roughness']}`（<0.25 清澈，>=0.35 易浑浊刺耳）",
        ]
        if report["worst_bars"]:
            lines.append("- **粗糙度偏高小节**：" + ", ".join(f"B{x['bar']}({x['roughness']})" for x in report["worst_bars"]))
        return CommandResult(ok=True, data=report, text="\n".join(lines))

    ov = report["overall"]
    scope_label = {
        "matched_stem": "同轨分轨精准对照",
        "full_score_vs_full_mix": "全总谱 vs 整曲混音",
        "single_track_vs_full_mix": "单轨 MIDI vs 整曲混音（侧重 Precision 与色度覆盖）",
    }.get(report["compare_scope"], report["compare_scope"])

    lines: List[str] = [
        f"## 代理听觉声学质检 — `{score.file_name}` vs `{report['audio_name']}` ({report['bar_range']})",
        f"- **对照模式**：{scope_label} · **估算调性**：{report['key']}"
        + (f" · 已跳过 {skipped_muted} 条静音辅助轨" if skipped_muted else ""),
        f"- **综合保真分**：**{ov['fidelity_score']} / 100**",
        f"- **和声色度相似度 (CQT Chroma)**：`{ov['chroma_similarity']:.3f}`（>=0.78 优秀，0.60–0.77 可用，<0.55 存明显错音/漏音）",
        f"- **瞬态起音对齐 (±55ms)**：F1=`{ov['onset_f1']:.3f}` · Precision=`{ov['onset_precision']:.3f}` · Recall=`{ov['onset_recall']:.3f}`"
        + (f" · 中位时偏 `{ov['median_timing_offset_ms']:+.1f} ms`" if ov["median_timing_offset_ms"] is not None else ""),
        f"- **动态能量包络相关度**：`{ov['energy_correlation']:.3f}` · **心理声学粗糙度**：`{ov['avg_roughness']:.3f}`",
    ]

    sb = report["spectral_bands"]
    band_pairs = " | ".join(
        f"{lbl}: 音频 {a*100:.0f}% vs MIDI {m*100:.0f}%"
        for lbl, a, m in zip(sb["labels"], sb["audio"], sb["midi"])
    )
    lines.append(f"- **四频段能量分布**：{band_pairs}")

    if ov["dropout_bars"]:
        lines.append(f"- ⚠️ **疑似漏空小节（原声响但 MIDI 空白）**：{', '.join(f'B{b}' for b in ov['dropout_bars'])}")
    if ov["bleed_bars"]:
        lines.append(f"- ⚠️ **疑似静音鬼音小节（原声静音但 MIDI 发声）**：{', '.join(f'B{b}' for b in ov['bleed_bars'])}")

    if report["worst_bars"]:
        lines.append("\n### 最需复核的异常小节（建议先用 `m2i focus` 联动人耳 A/B 试听）")
        lines.append("| 小节 | 评级 | 色度相似 | 起音F1 | 音频含但MIDI漏 | MIDI含但音频弱 | 异常标记 |")
        lines.append("| :--- | :---: | :---: | :---: | :--- | :--- | :--- |")
        for w in report["worst_bars"]:
            cs = f"{w['chroma_sim']:.2f}" if w["chroma_sim"] is not None else "-"
            ao = ",".join(w["audio_only_pcs"]) or "-"
            mo = ",".join(w["midi_only_pcs"]) or "-"
            fl = ",".join(w["flags"]) or "-"
            lines.append(f"| **B{w['bar']}** | `{w['grade']}` | {cs} | {w['onset_f1']:.2f} | {ao} | {mo} | `{fl}` |")
    else:
        lines.append("\n- ✓ 所有审计小节均达到 A/B 级保真，未检出明显漏空、鬼音或和声失配。")

    return CommandResult(ok=True, data=report, text="\n".join(lines))
