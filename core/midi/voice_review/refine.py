"""声部决策只使用推理结果。原始轨道不可变，所有片段成功后才返回新谱。"""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from ..schema import CanonicalNote
from .features import acoustic, align, candidates


def _events(tracks):
    return np.array(
        sorted(
            (n.start, n.pitch, n.end, t.program, i, n.velocity)
            for i, t in enumerate(tracks)
            if not t.is_drum and not t.default_muted
            for n in t.notes
        ),
        dtype=float,
    ).reshape(-1, 6)


def _slice(events, offset):
    part = events[(events[:, 0] >= offset) & (events[:, 0] < offset + 30)]
    part[:, [0, 2]] -= offset
    return part


def _programs(b, g, p, t):
    """整轨改色必须同时满足声学优势和速写投票。禁止在短窗边界换音色。"""
    link = align(b, g)
    result = {}
    for track in np.unique(b[:, 4]):
        ids = np.flatnonzero(b[:, 4] == track)
        if len(ids) < 12:
            continue
        family = int(b[ids[0], 3] // 8)
        if family == 4:
            continue
        avg = (0.75 * p[ids] + 0.25 * t[ids]).mean(0)
        target = avg.argmax()
        if target == family or avg[target] < 0.55 or avg[target] - avg[family] < 0.30:
            continue
        votes = Counter(
            int(g[link[j], 3])
            for j in ids
            if j in link and g[link[j], 3] // 8 == target
        )
        if sum(votes.values()) >= max(6, len(ids) * 0.30):
            result[int(track)] = votes.most_common(1)[0][0]
    return result


def _shifts(b, timing, families):
    # 吉他和贝斯按 4 ms 网格校时，和弦成员一起移动。
    shifts = (timing[: len(families)] @ np.arange(-19, 20) / 250).clip(-0.032, 0.032)
    shifts[~np.isin(families, [3, 4])] = 0
    groups = defaultdict(list)
    for i, row in enumerate(b):
        groups[row[4], row[0]].append(i)
    for ids in groups.values():
        if len(ids) > 1:
            shifts[ids] = np.median(shifts[ids])
    # 同轨快速重复的先后次序不能因独立校时反转。
    previous = {}
    for i, row in enumerate(b):
        key = row[4], row[1]
        if key in previous:
            j = previous[key]
            if row[0] + shifts[i] < b[j, 0] + shifts[j] + 0.01:
                for ix in (i, j):
                    shifts[groups[row[4], b[ix, 0]]] = 0
        previous[key] = i
    return shifts


def _additions(b, c, confidence, shifts, conservative):
    """只给已有乐器补音。优先沿用附近的音色，避免在速写切换音色时开新轨。"""
    accepted = defaultdict(list)
    for j in np.argsort(-confidence):
        if confidence[j] < (0.45 if conservative else 0.4):
            break
        start, pitch, end, program, _, vel = c[j]
        family = program // 8
        active = b[b[:, 3] // 8 == family]
        if not len(active):
            continue
        nearest = active[np.argmin(abs(active[:, 0] - start))]
        if conservative and (
            family not in (0, 3, 8, 9) or abs(nearest[0] - start) >= 2
        ):
            continue
        near = b[b[:, 1] == pitch]
        if np.any(abs(near[:, 0] - start) <= 0.08):
            continue
        start = max(0, start + shifts[j])
        if np.any((near[:, 3] // 8 == family) & (np.abs(near[:, 0] - start) < 0.065)):
            continue
        if any(abs(t - start) < 0.065 for t in accepted[pitch]):
            continue
        accepted[pitch].append(start)
        yield start, pitch, max(start + 0.025, end), int(nearest[4]), vel


def _block(v, model, conservative):
    b, c = v["b"], v["c"]
    n = len(b)
    p, t, timing, (alt, q) = model.predict(v)
    f = v["u"][: n + len(c), 3].astype(int) // 8
    confidence = (p * 0.7 + t * 0.3)[np.arange(len(f)), f]
    changed = _programs(b, v["g"], p, t) if not conservative else {}
    out = b.copy()
    shifts = np.zeros(len(f)) if conservative else _shifts(b, timing, f)
    hidden = np.zeros(n, dtype=bool)
    if not conservative:
        ix = (q - [0, 0.24, 0.24]).argmax(1)
        out[:, 2] = alt[np.arange(n), ix]
        out[:, 0] = np.maximum(0, b[:, 0] + shifts[:n])
        out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 0.01)
        hidden = (
            (p[:n].max(1) < 0.2)
            & (t[np.arange(n), f[:n]] < 0.25)
            & (f[:n] != 4)
            & ~np.isin(b[:, 4], list(changed))
        )
        # 模型可能不认识整个音色。即将静音过半时，保留原声确认的演奏。
        for track in np.unique(b[:, 4]):
            ids = b[:, 4] == track
            if hidden[ids].mean() > 0.5:
                hidden[ids] &= v["x"][:n, 21][ids] == 0
    additions = list(_additions(b, c, confidence[n:], shifts[n:], conservative))
    return out, hidden, changed, additions


def _note(row, offset):
    return CanonicalNote(
        int(row[1]), float(row[0] + offset), float(row[2] + offset), int(row[-1])
    )


def _ordered(notes):
    """避免音尾跨越同轨同音的下一次触键，包括跨块边界。"""
    notes.sort(key=lambda n: (n.start, n.pitch))
    next_hit = {}
    for n in reversed(notes):
        if n.pitch in next_hit and n.end > next_hit[n.pitch]:
            n.end = max(n.start + 0.001, next_hit[n.pitch] - 0.005)
        next_hit[n.pitch] = n.start
    return notes


def _expressive(t):
    return bool(
        t.control_changes
        or t.pitch_bends
        or t.role in ("vocals", "vocal")
        or "vocal" in t.name.lower()
        or "game" in t.name.lower()
    )


def refine(tracks, mix, sketch, paths, model, log, cancel):
    baseline = _events(tracks)
    guide = _events(sketch)
    raw = np.asarray(
        [(n.start, n.pitch, n.end, n.confidence) for n in mix], float
    ).reshape(-1, 4)
    if not len(baseline) or not len(guide):
        return tracks
    conservative = any(
        _expressive(t)
        for t in tracks
        if not t.is_drum and not t.default_muted and t.notes
    )
    kept = defaultdict(list)
    hidden = defaultdict(list)
    extra = defaultdict(list)
    decisions = defaultdict(set)
    for offset in range(0, int(baseline[-1, 0]) + 1, 30):
        if cancel:
            cancel()
        b = _slice(baseline, offset)
        if not len(b):
            continue
        g = _slice(guide, offset)
        m = _slice(raw, offset)
        # 特征包含局部两两关系。超密集或损坏的输入保留原谱，限制峰值内存。
        if len(b) + len(g) + len(m) > 4000:
            log("    [声部复核] 候选过密，保留原谱")
            return tracks
        v = candidates(b, g, m)
        try:
            acoustic(v, paths, offset)
            out, mask, programs, added = _block(v, model, conservative)
        except (ValueError, RuntimeError, OSError, IndexError) as exc:
            log(f"    [声部复核] 第 {offset} 秒处理失败，保留原谱。{exc}")
            return tracks
        for idx, row in enumerate(out):
            tr = int(row[4])
            if mask[idx]:
                hidden[tr].append(_note(b[idx], offset))
            else:
                kept[tr].append(_note(row, offset))
            decisions[tr].add(programs.get(tr))
        for row in added:
            tr = row[3]
            if not _expressive(tracks[tr]):
                extra[tr].append(_note(row, offset))
    # 只有所有含音符的窗口都同意同一个新音色，才整轨改色。
    changed = {
        i: next(iter(votes))
        for i, votes in decisions.items()
        if len(votes) == 1 and None not in votes
    }
    result = list(tracks)
    for i in sorted(decisions):
        t = tracks[i]
        if not conservative:
            result[i] = replace(t, notes=_ordered(kept[i]))
            if i in changed:
                result[i] = replace(
                    result[i], program=changed[i], name=f"声部复核 GM {changed[i] + 1}"
                )
        if hidden[i]:
            result.append(
                replace(
                    t,
                    name=t.name + " · 待复核",
                    notes=hidden[i],
                    default_muted=True,
                    aux_reason="声部与原声证据弱，保留原演奏",
                )
            )
        if extra[i]:
            result.append(
                replace(
                    result[i], name=result[i].name + " · 补音", notes=_ordered(extra[i])
                )
            )
    log(
        f"    [声部复核] 补入 {sum(map(len, extra.values()))} 音，移至静音辅助轨 {sum(map(len, hidden.values()))} 音，整轨归位 {len(changed)} 轨"
    )
    return result
