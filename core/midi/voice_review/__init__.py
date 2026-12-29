"""联合转谱声部复核。没有本地权重时只核对已有的乐句证据。"""

from pathlib import Path


def review(tracks, mix, sketch, original, stems, models_dir, log, cancel=None, *, guitar_cues=()):
    weights = Path(models_dir) / "midi" / "voice-review-v1.npz"
    roles = ("piano", "guitar", "bass", "other")
    if not sketch:
        return tracks
    from .refine import refine

    if not weights.is_file():
        return refine(tracks, mix, sketch, paths=None, model=None, log=log, cancel=cancel)
    if not all(stems.get(r) for r in roles):
        return tracks
    paths = [original, *[stems[r] for r in roles]]
    if not all(Path(p).is_file() for p in paths):
        return tracks
    log("    [联合转谱] 正在复核乐句音色、起音与音尾…")
    try:
        from .model import Reviewer

        model = Reviewer(weights)
    except (ImportError, OSError, RuntimeError, KeyError, ValueError) as exc:
        log(f"    [联合转谱] 声部模型加载失败，保留原结果。{exc}")
        return tracks
    return refine(
        tracks,
        mix,
        sketch,
        paths,
        model,
        log,
        cancel,
        orchestra=weights.with_name("voice-orchestra-v1.npz"),
        guitar_cues=guitar_cues,
    )
