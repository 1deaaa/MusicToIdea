"""按原声的起奏和持续证据定位待听音符，复用 inspect 的版本和短编号。"""

import json
from pathlib import Path

import numpy as np

from core.m2i.document import load_score, parse_bar_range, resolve_track_indices
from core.m2i.registry import CommandResult, register_command
from core.m2i.theory import bar_beat_to_time
from core.m2i.views import note_index
from core.midi.note_support import weak_pair


def configure(parser):
    parser.add_argument(
        "--audio", type=Path, required=True, help="与工程起点和速度一致的原曲或分轨"
    )
    parser.add_argument(
        "--stem",
        type=Path,
        help="同时核对与当前轨对应的同时间轴分轨，显示两路均弱的短音",
    )
    area = parser.add_mutually_exclusive_group(required=True)
    area.add_argument(
        "--selection", action="store_true", help="批量检查钢琴窗框选的音符"
    )
    area.add_argument("--bars", help="按起音小节限定范围，例如 1-8")
    parser.add_argument("--track", help="轨道索引或名称关键词")
    parser.add_argument(
        "--limit", type=int, default=24, help="按原音证据从弱到强返回，默认 24"
    )


def selected_notes(score, args):
    tracks = set(resolve_track_indices(score.tracks, args.track))
    selection = set(score.ui_context.get("selected_note_ids") or [])
    if args.selection and not selection:
        raise ValueError("当前未选中音符，请在钢琴窗框选或指定 --bars。")
    if args.bars is not None:
        lo, hi = parse_bar_range(args.bars)
        if not lo or not hi or lo < 1:
            raise ValueError("请指定从 1 开始的完整小节范围。")
        start = bar_beat_to_time(lo, 1, score.tempo_grid)
        end = bar_beat_to_time(hi + 1, 1, score.tempo_grid)
    number = 0
    for i, t in enumerate(score.tracks):
        for j, n in enumerate(t.notes):
            number += 1
            if i not in tracks or t.is_drum:
                continue
            if args.selection:
                if score.note_id_map.get((i, j)) not in selection:
                    continue
            elif t.default_muted or not start <= n.start < end:
                continue
            yield f"n{number}", i, n


def analyze(root, path, notes, stem=None):
    from core.midi.mix_evidence import load_detector
    from core.midi.note_support import measure_notes
    from core.midi_pipeline import get_model_status, load_audio_resampled

    if stem and path.resolve() == stem.resolve():
        raise ValueError("原曲和分轨须为不同文件。")
    status = get_model_status("dettato_notes", root / "models")
    if not status.is_ready:
        raise ValueError("请先在模型管理中下载 Dettato Notes。")
    detector = load_detector(status.ckpt_path)
    pairs = [(n.start, n.pitch) for _, _, n in notes]
    ends = [n.end for _, _, n in notes] if stem else None

    def measure(file):
        wave = load_audio_resampled(file, target_sr=16000, mono=True)
        if not wave.size or not np.isfinite(wave).all() or np.max(abs(wave)) < 1e-5:
            raise ValueError(f"{file.name} 为空、静音或含无效数据。")
        return measure_notes(wave, detector, pairs, ends=ends), len(wave)

    mix, size = measure(path)
    if not stem:
        return mix
    values, length = measure(stem)
    if abs(size - length) > 1600:
        raise ValueError("原曲与分轨长度相差超过 100 毫秒，请核对起点和时间轴。")
    return mix, values


def pair(row):
    if not np.isfinite(row[0]):
        return None
    return [round(float(row[j]), 4) for j in (0, 1)]


@register_command(
    "support",
    summary="批量复核原音和上下八度的起奏与持续证据",
    category="02_analysis",
    configure_parser=configure,
)
def handle(ctx, args):
    if args.limit < 1:
        raise ValueError("--limit 必须为正数。")
    score = load_score(ctx)
    notes = list(selected_notes(score, args))
    if not notes:
        raise ValueError("范围内未找到可复核的有调音符。")
    view, _ = note_index(score)

    stem = getattr(args, "stem", None)
    if stem and not args.track and len({i for _, i, _ in notes}) > 1:
        raise ValueError("请用 --track 限定来自同一分轨的轨道，或仅框选一轨。")
    result = analyze(ctx.repo_root, args.audio, notes, stem)
    values, other = result if stem else (result, None)
    rows = []
    for index, ((key, i, n), v) in enumerate(zip(notes, values, strict=True)):
        if not np.isfinite(v[0, 0]) or (
            other is not None and not np.isfinite(other[index, 0, 0])
        ):
            continue

        before = round(float(v[0, 3]), 4) if n.start >= 0.14 else None
        rows.append(
            [
                key,
                i,
                round(n.start, 4),
                n.pitch,
                pair(v[0]),
                before,
                pair(v[1]),
                pair(v[2]),
                round(float(v[0, :6].max()), 5),
            ]
        )
        if other is not None:
            w = other[index, 0]
            rows[-1].extend(
                [
                    pair(w),
                    round(float(v[0, :8].max()), 5),
                    round(float(w[:8].max()), 5),
                    bool(weak_pair(n.start, n.end, v[0], w)),
                ]
            )
    if stem:
        rows.sort(key=lambda r: (not r[-1], r[-3], r[-2]))
    else:
        rows.sort(key=lambda row: row[-1])
    data = {
        "view": view,
        "columns": [
            "id",
            "track",
            "start",
            "pitch",
            "original",
            "before",
            "down12",
            "up12",
            "support_max",
        ],
        "pair": ["onset", "sustain"],
        "tracks": {i: score.tracks[i].name for _, i, _ in notes},
        "measured": len(rows),
        "out_of_range": len(notes) - len(rows),
        "rows": rows[: args.limit],
        "note": "每对数值为起音与随后约 160 毫秒的持续分数，before 为起音前持续分数。support_max 还考虑原音第二声部及持续峰值。弱证据需试听，齐奏和八度可同时成立。",
    }
    if stem:
        data["columns"].extend(["stem", "mix_peak", "stem_peak", "weak_both"])
        data["weak_count"] = sum(row[-1] for row in rows)
        data["note"] += (
            " 双源模式还检查音符前两秒内的持续峰值，weak_both 为优先试听提示，不能单独据此删音或改配器。"
        )
    return CommandResult(
        data=data, text=json.dumps(data, ensure_ascii=False, allow_nan=False)
    )
