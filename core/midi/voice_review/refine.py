"""声部决策只使用推理结果。原始轨道不可变，所有片段成功后才返回新谱。"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from ..accompaniment import pair_onsets
from ..piano_release import reviewable_piano, supported_release
from ..recovery import PitchTimeline, has_onset, recovered_velocity
from ..schema import CanonicalNote, CanonicalTrack
from .continuity import connect_wind_chords, reconnect
from .features import WINDOW_SECONDS, acoustic, align, candidates
from .phrases import fragment_programs, phrase_programs, protect_wind_lines
from .repeats import repeated_brass, sync_repeats
from .strings import complete_strings, reconnect_strings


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
    part = events[(events[:, 0] >= offset) & (events[:, 0] < offset + WINDOW_SECONDS)]
    part[:, [0, 2]] -= offset
    return part


def _programs(b, g, p, t, *, winds_only=False):
    """整轨改色必须同时满足声学优势和速写投票。禁止在短窗边界换音色。"""
    link = align(b, g)
    result = {}
    for track in np.unique(b[:, 4]):
        ids = np.flatnonzero(b[:, 4] == track)
        if len(ids) < 12:
            continue
        family = int(b[ids[0], 3] // 8)
        if family == 4 or (winds_only and family not in (7, 8)):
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


def _supported_winds(source, targets, tracks, sketch):
    """主谱已有目标音色、速写认领过半，且没有原音色或同度齐奏的反证。"""
    family = source.program // 8
    targets = {p for p in targets if {family, p // 8} == {7, 8}}
    if not targets:
        return set()
    guide = [t for t in sketch if not t.default_muted and not t.is_drum]
    original = [n for t in guide if t.program // 8 == family for n in t.notes]
    if pair_onsets(source.notes, original, .07):
        return set()
    supported = set()
    for target in targets:
        existing = [n for t in tracks if not t.default_muted and not t.is_drum
                    and t.program == target for n in t.notes]
        if not existing or pair_onsets(source.notes, existing, .07):
            continue
        support = [n for t in guide if t.program == target for n in t.notes]
        if len(pair_onsets(source.notes, support, .07)) > len(source.notes) / 2:
            supported.add(target)
    return supported


def _resolve_programs(decisions, tracks, sketch, *, conservative=False):
    """窗口有分歧就保留原音色。管乐允许用整曲一致的起音证据补足弃权窗。"""
    changed = {}
    for i, votes in decisions.items():
        targets = votes - {None}
        if len(targets) != 1:
            continue
        target, = targets
        if not conservative and None not in votes:
            changed[i] = target
            continue
        source = tracks[i]
        # 其他轨有表情时，即使所有窗口一致，也只复核无表情的伴奏管乐。
        if conservative and (source.role != "other" or _expressive(source)):
            continue
        if _supported_winds(source, targets, tracks, sketch):
            changed[i] = target
    return changed


def _timing_offsets(timing):
    """起音模型在前后各 19 格、每格 4 ms 上的期望偏移。"""
    return timing @ np.arange(-19, 20) / 250


def _shifts(b, timing, families):
    # 吉他和贝斯按 4 ms 网格校时，和弦成员一起移动。
    shifts = _timing_offsets(timing[: len(families)]).clip(-0.032, 0.032)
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


def _attack_key(pitch, start):
    # 消除转成窗内时间再还原时的浮点尾差，不把后来补入的邻音算成原音。
    return int(pitch), round(float(start), 6)


def _align_slow_attacks(track, offsets):
    """只在一段内多个独立起音都偏晚时前移。和弦整组平移，不抢前音的时值。"""
    notes = sorted(track.notes, key=lambda n: n.start)
    groups = []
    for note in notes:
        if not groups or note.start - groups[-1][0].start > .025:
            groups.append([])
        groups[-1].append(note)
    attacks = [group[0].start for group in groups]
    shifts = [np.median([offsets.get(_attack_key(n.pitch, n.start), 0.) for n in group])
              for group in groups]
    windows = defaultdict(list)
    for start, shift in zip(attacks, shifts):
        windows[int(start // WINDOW_SECONDS)].append(shift)
    late = {i for i, votes in windows.items() if len(votes) >= 4 and np.median(votes) <= -.015}
    if not late:
        return track

    previous = {}
    last = None
    result = []
    for group, start, shift in zip(groups, attacks, shifts):
        advance = 0.
        if int(start // WINDOW_SECONDS) in late and shift <= -.01:
            advance = min(-shift, .045, start)
            if last is not None:
                advance = min(advance, (start - last) / 2)
            for n in group:
                if n.pitch in previous:
                    advance = min(advance, n.start - previous[n.pitch])
            # 合奏弦乐从弱到强有一段渐入。只取一半，避免清晰音头反过来抢拍。
            if track.program == 48:
                advance *= .5
        for n in group:
            previous[n.pitch] = max(previous.get(n.pitch, 0.), n.end)
            result.append(replace(n, start=n.start - advance) if advance > 0 else n)
        last = group[-1].start
    return replace(track, notes=result)


def _protect_sustains(original, revised, hidden):
    """防止降噪和提前收尾共同挖掉整段伴奏。按时间覆盖统计，和弦只算一次。"""
    edges = np.unique(np.concatenate((original[:, [0, 2]], revised[:, [0, 2]])).ravel())

    def coverage(notes):
        delta = np.zeros(len(edges), dtype=int)
        np.add.at(delta, np.searchsorted(edges, notes[:, 0]), 1)
        np.add.at(delta, np.searchsorted(edges, notes[:, 2]), -1)
        return np.cumsum(delta)[:-1] > 0

    gaps = coverage(original) & ~coverage(revised[~hidden])
    boundaries = np.flatnonzero(np.diff(np.r_[False, gaps, False]))
    for start, end in edges[boundaries].reshape(-1, 2):
        if end - start < 0.25:
            continue
        sounding = (original[:, 0] < end) & (original[:, 2] > start)
        hidden[sounding] = False
        revised[sounding, 2] = np.maximum(revised[sounding, 2], original[sounding, 2])


@dataclass(frozen=True)
class _Addition:
    track: int
    note: CanonicalNote
    confirmed: bool
    distant: bool


def _additions(b, c, confidence, shifts, conservative, *, protect_lines=False,
               confirmed=(), offset=0):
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
        # 小号和长号常同拍齐奏，单按时间最近会把同一句拆到不同音色。
        # 有人声或表情轨时，只补已有的小号和长号。圆号容易和低音簧管或弦乐混淆。
        if protect_lines and family == 7:
            same = active[active[:, 3] == program]
            if conservative:
                if program not in (56, 57) or not len(same) or confidence[j] < 0.55:
                    continue
                reeds = b[b[:, 3] // 8 == 8]
                if np.any((abs(reeds[:, 0] - start) < 0.25) & (abs(reeds[:, 1] - pitch) < 12)):
                    continue
            if len(same):
                active = same
        elif conservative and family not in (0, 3, 8, 9):
            continue
        nearest = active[np.argmin(abs(active[:, 0] - start))]
        distant = conservative and abs(nearest[0] - start) >= 2
        # 乐句中断后只能接回同一种吉他或铜管，不能借用同族其他乐器的音色。
        if distant and (j not in confirmed or family not in (3, 7) or nearest[3] != program):
            continue
        near = b[b[:, 1] == pitch]
        if np.any(abs(near[:, 0] - start) <= 0.08):
            continue
        if protect_lines:
            # 另一声部刚弹下并仍在保持同音时，不能仅凭速写再叠一层音色。
            recent = near[(near[:, 0] < start) & (near[:, 0] > start - 0.42)]
            if np.any(recent[:, 2] > start + 0.05) and not np.any(
                recent[:, 3] // 8 == family
            ):
                continue
        start = max(0, start + shifts[j])
        if np.any((near[:, 3] // 8 == family) & (np.abs(near[:, 0] - start) < 0.065)):
            continue
        if any(abs(t - start) < 0.065 for t in accepted[pitch]):
            continue
        accepted[pitch].append(start)
        note = CanonicalNote(int(pitch), start + offset, max(start + .025, end) + offset, int(vel))
        yield _Addition(int(nearest[4]), note, j in confirmed, distant)


def _fill_gaps(pending, kept, extra, tracks):
    """按整曲复查候选，避免越过切窗边界后与已有长音、连击或常规补音重叠。"""
    if not pending:
        return
    occupied = PitchTimeline(n for group in (kept, extra) for notes in group.values() for n in notes)
    last = {}
    for item in sorted(pending, key=lambda item: item.note.start):
        n = item.note
        if n.start < last.get(n.pitch, 0) or occupied.gap_end(n) < n.end:
            continue
        # 速写力度与分轨不在同一尺度。沿用有原声起音支持的补音增益。
        velocity = recovered_velocity(n, tracks[item.track].program, direct=True)
        extra[item.track].append(replace(n, velocity=velocity))
        last[n.pitch] = max(n.start + .08, n.end + .01)


def _balance_guitar_additions(anchor, notes, sketch):
    """用两路同时识别的吉他音校准力度差，保持补音内部的相对强弱。"""
    if (anchor.role != "guitar" or anchor.program // 8 != 3
            or len(anchor.notes) < 12 or len(notes) < 6):
        return notes
    source = np.median([n.velocity for n in anchor.notes])
    guide = np.median([n.velocity for n in notes])
    if guide <= source:
        return notes
    guitar = [n for t in sketch if t.program // 8 == 3 and not t.is_drum
              and not t.default_muted for n in t.notes]
    pairs = pair_onsets(anchor.notes, guitar, .07)
    if len(pairs) < 12:
        return notes
    ratios = [anchor.notes[i].velocity / max(1, n.velocity) for i, n in pairs.items()]
    # 取两种估计中较轻的修正，避免把本来就强奏的段落压成背景。
    scale = max(source / guide, np.median(ratios))
    if scale >= 1:
        return notes
    return [replace(n, velocity=max(1, round(n.velocity * scale))) for n in notes]


def _bass_unisons(v, piano, bass_tracks, offset):
    """找出两路均支持贝斯、钢琴只有弱短音的同音起奏。"""
    if piano is None or not bass_tracks:
        return
    track, pedals = piano
    b, guide = v["b"], v["g"]
    keys = np.flatnonzero(b[:, 4] == track)
    bass = np.flatnonzero(np.isin(b[:, 4], bass_tracks) & (b[:, 3] // 8 == 4))
    if min(len(keys), len(bass)) < 6:
        return
    pairs = align(b[keys], b[bass], 0.065)
    supported = align(b[keys], guide[guide[:, 3] // 8 == 4])
    doubled = align(b[keys], guide[guide[:, 3] < 8])
    ids = [i for i in pairs if i in supported and i not in doubled]
    if len(ids) < 6:
        return
    # 起音后 20–90 毫秒。先要求整组钢琴分轨弱约 6 dB，再核实单音和基频。
    levels = v["a"][keys[ids], :, 3:6].mean(axis=2, dtype=float)
    gap = levels[:, 1] - levels[:, 3]
    if np.median(gap[:, -1]) >= -np.log(2):
        return
    for i, diff in zip(ids, gap):
        key, low = keys[i], bass[pairs[i]]
        start, _, end = b[key, :3]
        if diff[-1] >= -0.5 or diff[1] >= -1:
            continue
        if end - start >= min(0.4, b[low, 2] - b[low, 0]):
            continue
        if not any(start + offset < z and end + offset > a for a, z in pedals):
            yield key, low


_WEAK_TRACK_RATIO = .62


def _unsupported_layers(v, weak, other_tracks):
    """伴奏中的合唱和铺底音色常成批误触。先核实整组，再逐音保护长音与叠奏。"""
    b, guide, raw = v["b"], v["g"], v["raw"]
    for track in other_tracks:
        ids = np.flatnonzero(b[:, 4] == track)
        if len(ids) < 6 or weak[ids].mean() <= _WEAK_TRACK_RATIO:
            continue
        gm = int(b[ids[0], 3])
        if not (52 <= gm <= 54 or gm // 8 == 11):
            continue
        if np.any(guide[:, 3] // 8 == gm // 8):
            continue
        unsupported = []
        for i in ids[weak[ids]]:
            start, pitch, end = b[i, :3]
            # 持续的同音即使起音不齐也算支持。保留独奏和没有伴奏接替的空隙。
            if any(np.any((lane[:, 1] == pitch) & (lane[:, 0] < max(end + .02, start + .10))
                          & (lane[:, 2] > start - .10)) for lane in (guide, raw)):
                continue
            if np.any(~weak & (b[:, 4] != track) & (b[:, 0] <= start) & (b[:, 2] > start)):
                unsupported.append(i)
        # 单一持续音被拆成多次触键时，两个转谱器都可能漏掉中间的起音。
        if len(unsupported) >= 6 and max(Counter(b[unsupported, 1]).values()) * 2 <= len(unsupported):
            yield from unsupported


def _extend_piano(out, ends, wave, piano, offset):
    """只延长模型选中、且钢琴分轨直到新音尾仍有谐波支撑的专轨音符。"""
    track, pedals = piano
    for i in np.flatnonzero((out[:, 4] == track) & (ends - out[:, 2] >= .04)):
        note = _note(out[i], 0)
        if any(note.start + offset < stop and ends[i] + offset > start for start, stop in pedals):
            continue
        # 候选音尾已受同音连击约束。跨窗时缺少末尾采样，保留原音。
        if supported_release(wave, note, ends[i]):
            out[i, 2] = ends[i]


def _block(v, model, conservative, piano_tracks, other_tracks=(), piano=None, offset=0):
    b, c = v["b"], v["c"]
    n = len(b)
    p, t, timing, (alt, q), phrase = model.predict(v)
    f = v["u"][: n + len(c), 3].astype(int) // 8
    confidence = (p * 0.7 + t * 0.3)[np.arange(len(f)), f]
    changed = {}
    if not conservative or (phrase is not None and np.isin(f[:n], [7, 8]).any()):
        changed = _programs(b, v["g"], p, t, winds_only=conservative)
    out = b.copy()
    shifts = np.zeros(len(f)) if conservative else _shifts(b, timing, f)
    hidden = np.zeros(n, dtype=bool)
    ix = (q - [0, 0.24, 0.24]).argmax(1)
    ends = alt[np.arange(n), ix]
    if conservative and piano is not None and phrase is not None:
        _extend_piano(out, ends, v["piano_wave"], piano, offset)
    if not conservative:
        if phrase is not None:
            candidates_by_note = phrase_programs(b, v["g"], p, t, phrase)
            local = ~np.isin(b[:, 4], list(changed))
            # 整句延展不能覆盖速写明确分给另一声部的起音。
            for i, j in align(b, v["g"], 0.065).items():
                if v["g"][j, 3] // 8 != candidates_by_note[i] // 8:
                    local[i] = False
            if np.count_nonzero(f[:n] == 3) <= 20:
                local &= candidates_by_note // 8 != 3
            out[local, 3] = candidates_by_note[local]
        out[:, 2] = ends
        out[:, 0] = np.maximum(0, b[:, 0] + shifts[:n])
        out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 0.01)
        weak = (
            (p[:n].max(1) < 0.2)
            & (t[np.arange(n), f[:n]] < 0.25)
            & (f[:n] != 4)
            & ~np.isin(b[:, 4], list(changed))
        )
        if phrase is None:
            hidden = weak
        else:
            # 音色样本较少的乐器不做自动静音。换色与静音互斥。
            weak &= out[:, 3] == b[:, 3]
            hidden = weak & np.isin(f[:n], [0, 3, 6])
            # 专用钢琴分轨与其他伴奏中的钢琴不能共用同一静音策略。
            piano_count = np.count_nonzero(v["g"][:, 3] // 8 == 0)
            for track in piano_tracks:
                ids = b[:, 4] == track
                count = ids.sum()
                if (
                    count
                    and piano_count > 0.3 * count
                    and (b[ids, 2] - b[ids, 0] > 0.08).mean() > 0.4
                ):
                    hidden[ids] = False
            sync_repeats(b, out, hidden, v["raw"], v["g"], p, t)
        # 模型可能不认识整个音色。即将静音过半时，保留原声确认的演奏。
        for track in np.unique(b[:, 4]):
            ids = b[:, 4] == track
            if phrase is not None and hidden[ids].mean() > _WEAK_TRACK_RATIO:
                hidden[ids] = False
            elif phrase is None and hidden[ids].mean() > 0.5:
                hidden[ids] &= v["x"][:n, 21][ids] == 0
        if phrase is not None:
            hidden[list(_unsupported_layers(v, weak, other_tracks))] = True
            _protect_sustains(b, out, hidden)
    confirmed = set()
    if conservative and phrase is not None:
        # 事件模型、音色模型都要支持该声部，原声中还须有同音高起音。
        ids = np.arange(n, n + len(c))
        supported = np.minimum(p[ids, f[n:]], t[ids, f[n:]]) >= .5
        confirmed = set(np.flatnonzero(supported & (confidence[n:] >= .7) & (v["x"][ids, 21] > 0)))
    additions = list(
        _additions(
            b,
            c,
            confidence[n:],
            shifts[n:],
            conservative,
            protect_lines=phrase is not None,
            confirmed=confirmed,
            offset=offset,
        )
    )
    return out, hidden, changed, additions, confidence[n:], timing[:n]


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


def _missing_winds(result, blocks):
    """速写和混音支持一组独立起音时，才给缺失的管乐声部开轨。"""
    if not blocks:
        return []
    active = [n for t in result if not t.is_drum and not t.default_muted for n in t.notes]
    occupied = PitchTimeline(active)
    restored = defaultdict(list)
    for offset, rows, scores, raw in blocks:
        for track in np.unique(rows[:, 4]):
            ids = np.flatnonzero(rows[:, 4] == track)
            if len(ids) < 6:
                continue
            program = int(rows[ids[0], 3])
            if program // 8 == 9 and program != 73:
                continue
            strong = rows[ids[scores[ids] >= .4]]
            part = []
            for i, j in align(strong, raw, .06).items():
                if raw[j, 3] < .5:
                    continue
                n = _note(strong[i], offset)
                if has_onset(occupied.starts, n, .09) or occupied.overlaps(
                    n.pitch, n.start - .025, n.end + .025
                ):
                    continue
                n.velocity = recovered_velocity(n, program, direct=False)
                part.append(n)
            # 零星缺音不能证明整条声部缺失。反复的单音也可能来自泛音。
            if len(part) < max(6, len(ids) / 3) or len({n.pitch for n in part}) < 3:
                continue
            # 速写也会把更高的陶笛或短笛整轨标成长笛，换音源后尤其容易刺耳。
            if program == 73 and np.median([n.pitch for n in part]) > 96:
                continue
            restored[program].extend(part)
            active.extend(part)
            occupied = PitchTimeline(active)
    return [CanonicalTrack(f"管乐补音 GM {gm + 1}", gm, role="recovered", notes=_ordered(part))
            for gm, part in restored.items()]


def _expressive(t):
    return bool(
        t.control_changes
        or t.pitch_bends
        or t.role in ("vocals", "vocal")
        or "vocal" in t.name.lower()
        or "game" in t.name.lower()
    )


def _join_fragments(tracks, guide, cancel):
    """只接受各窗口一致的整轨建议。真实同音齐奏保留两个音色。"""
    notes = _events(tracks)
    if not len(notes):
        return 0
    decisions = defaultdict(set)
    for offset in range(0, int(notes[-1, 0]) + 1, WINDOW_SECONDS):
        if cancel:
            cancel()
        b = _slice(notes, offset)
        suggestions = fragment_programs(b, _slice(guide, offset))
        for i in np.unique(b[:, 4]).astype(int):
            decisions[i].add(suggestions.get(i))
    changes = {}
    for i, votes in decisions.items():
        if len(votes) == 1 and None not in votes:
            changes[i] = next(iter(votes))
    if not changes:
        return 0
    # 同时检查两轨一起被归入第三种音色，以及跨窗口的齐奏。
    previous = defaultdict(list)
    conflicts = set()
    for start, pitch, _, program, index, _ in notes:
        i = int(index)
        key = pitch, changes.get(i, int(program)) // 8
        recent = [(t, j) for t, j in previous[key] if start - t <= 0.05]
        for _, j in recent:
            if tracks[j].program // 8 != program // 8:
                conflicts.update((i, j))
        previous[key] = [*recent, (start, i)]
    for i in changes.keys() - conflicts:
        tracks[i] = replace(
            tracks[i], program=changes[i], name=f"声部衔接 GM {changes[i] + 1}"
        )
    return len(changes.keys() - conflicts)


def _guitar_support(b, tracks, cues):
    """整曲一次配对，防止相邻窗口复用同一次拨弦。"""
    indices = [i for i, row in enumerate(b)
               if 24 <= row[3] < 32 and tracks[int(row[4])].role == "guitar"]
    notes = [_note(b[i], 0) for i in indices]
    supported = np.zeros(len(b), dtype=bool)
    for j, cue in pair_onsets(notes, cues, .05).items():
        supported[indices[j]] = cue.confidence >= .5
    return supported


def _protect_guitar_phrase(b, hidden, supported):
    """同轨须有多个不同音高作证，避免放回反复出现的单音串音。"""
    confirmed = hidden & supported
    for track in np.unique(b[confirmed, 4]):
        group = confirmed & (b[:, 4] == track)
        if len(np.unique(b[group, 1])) >= 3:
            hidden[group] = False


def refine(tracks, mix, sketch, paths, model, log, cancel, *, orchestra=None, guitar_cues=()):
    baseline = _events(tracks)
    guide = _events(sketch)
    raw = np.asarray(
        [(n.start, n.pitch, n.end, n.confidence) for n in mix], float
    ).reshape(-1, 4)
    if not len(baseline) or not len(guide):
        return tracks

    def finish(result):
        # 弦键二重奏、管弦复核和常规复核均在最终定轨后补缺。
        if model is None or model.phrase is not None:
            moved = reconnect_strings(result, guide, _expressive, cancel)
            if moved:
                log(f"    [声部复核] 沿弦键合奏乐句归位 {moved} 音")
            added = complete_strings(result, guide, raw, _expressive, cancel)
            if added:
                log(f"    [声部复核] 沿已有弦乐声部接回 {added} 音")
            revised = repeated_brass(result, mix, sketch, cancel)
            if revised is not result:
                log("    [声部复核] 根据同曲反复乐句复核铜管和弦与高声部")
                return revised
        return result

    if model is None:
        # 无权重时只用整轨交叉验证，不推断单音归属、静音或起止时间。
        result = list(tracks)
        programs = {t.program for t in sketch if not t.is_drum and not t.default_muted
                    and t.notes and 56 <= t.program < 72}
        changed = []
        for i, source in enumerate(tracks):
            if (source.is_drum or source.default_muted or source.role != "other"
                    or len(source.notes) < 12 or _expressive(source)):
                continue
            targets = _supported_winds(source, programs, tracks, sketch)
            if len(targets) == 1:
                target, = targets
                result[i] = replace(source, program=target, name=f"声部复核 GM {target + 1}")
                changed.append(i)
        if changed:
            protect_wind_lines(result, tracks, changed)
            log(f"    [声部复核] 根据整曲速写与已有管乐声部复核 {len(changed)} 轨")
        return finish(result)

    conservative = any(
        _expressive(t)
        for t in tracks
        if not t.is_drum and not t.default_muted and t.notes
    )
    use_orchestra = (
        not conservative and orchestra is not None and model.phrase is not None
    )
    if use_orchestra:
        from .orchestral import review_orchestra, split_duet

        try:
            # 只有所有窗口的弦键证据都充分，才允许整曲采用这个分组。
            direct = list(tracks)
            resolved = split_duet(
                direct, guide, paths[0], orchestra, cancel, complete=True
            )
            if resolved:
                log(f"    [声部复核] 沿已确认的弦乐和键盘乐句归位 {resolved} 音")
                return finish(direct)
            result = review_orchestra(
                tracks, baseline, guide, paths[0], orchestra, log, cancel
            )
        except (KeyError, ValueError, OSError, IndexError) as exc:
            log(f"    [管弦声部] 无法复核，改用常规声部模型。{exc}")
        else:
            if result is not None:
                return finish(result)
    kept = defaultdict(list)
    hidden = defaultdict(list)
    extra = defaultdict(list)
    pending = []
    moved = defaultdict(list)
    piano_tracks = [i for i, track in enumerate(tracks) if track.role == "piano"]
    other_tracks = [i for i, track in enumerate(tracks) if track.role == "other"]
    piano = reviewable_piano(tracks)
    bass_tracks = [i for i, t in enumerate(tracks)
                   if t.role == "bass" and not t.is_drum and not _expressive(t)]
    revised_tracks = set()
    guitar = (_guitar_support(baseline, tracks, guitar_cues)
              if guitar_cues and model.phrase is not None and not conservative else None)
    decisions = defaultdict(set)
    missing_winds = {7, 8, 9} - {t.program // 8 for t in tracks if not t.is_drum}
    wind_blocks = []
    slow_attacks = defaultdict(dict)
    for offset in range(0, int(baseline[-1, 0]) + 1, WINDOW_SECONDS):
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
            out, mask, programs, added, scores, timing = _block(
                v, model, conservative, piano_tracks, other_tracks, piano, offset
            )
            # 合奏弦乐和长笛有成段偏晚的证据。先保留预测，等跨窗同键重奏和归属确定再校时。
            if model.phrase is not None:
                ids = np.flatnonzero(np.isin(b[:, 3], (48, 73)))
                for j, shift in zip(ids, _timing_offsets(timing[ids])):
                    track = int(b[j, 4])
                    slow_attacks[track][_attack_key(b[j, 1], b[j, 0] + offset)] = shift
            if missing_winds and not conservative and model.phrase is not None:
                c = v["c"]
                missing = np.isin(c[:, 3] // 8, list(missing_winds))
                if missing.any():
                    wind_blocks.append((offset, c[missing], scores[missing], m))
            for key, low in _bass_unisons(v, piano, bass_tracks, offset):
                if any(mask[i] or b[i, 4] in programs or out[i, 3] != b[i, 3] for i in (key, low)):
                    continue
                # 与合奏功率估计一致，最多补偿约 3 dB，避免把贝斯弱拍推成重拍。
                velocity = out[low, 5]
                power = velocity**4 + min(velocity, b[key, 5])**4
                out[low, 5] = min(127, round(power**0.25))
                mask[key] = True
                revised_tracks.update((int(b[key, 4]), int(b[low, 4])))
            if conservative:
                revised_tracks.update(out[out[:, 2] != b[:, 2], 4].astype(int))
            if guitar is not None and mask.any():
                start = np.searchsorted(baseline[:, 0], offset)
                _protect_guitar_phrase(b, mask, guitar[start:start + len(b)])
        except (ValueError, RuntimeError, OSError, IndexError) as exc:
            log(f"    [声部复核] 第 {offset} 秒处理失败，保留原谱。{exc}")
            return tracks
        for idx, row in enumerate(out):
            tr = int(row[4])
            if mask[idx]:
                hidden[tr].append(_note(b[idx], offset))
            elif row[3] != b[idx, 3]:
                moved[tr, int(row[3])].append(_note(row, offset))
            else:
                kept[tr].append(_note(row, offset))
            decisions[tr].add(programs.get(tr))
        for item in added:
            if _expressive(tracks[item.track]):
                # 专轨仅有弱音踏板时，踏板外的普通触键仍可复核。
                if not item.confirmed or piano is None or item.track != piano[0]:
                    continue
                if any(item.note.start < z and item.note.end > a for a, z in piano[1]):
                    continue
                pending.append(item)
            elif item.distant:
                pending.append(item)
            else:
                extra[item.track].append(item.note)
    _fill_gaps(pending, kept, extra, tracks)
    changed = _resolve_programs(decisions, tracks, sketch, conservative=conservative)
    result = list(tracks)
    for i in sorted(decisions):
        t = tracks[i]
        if conservative and i in revised_tracks:
            result[i] = replace(t, notes=kept[i])
        elif not conservative:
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
            # 保守模式下补音另有速写音色证据，不能随主轨一起改色。
            anchor = t if conservative else result[i]
            additions = _balance_guitar_additions(anchor, extra[i], sketch)
            result.append(
                replace(
                    anchor, name=anchor.name + " · 补音", notes=_ordered(additions)
                )
            )
    for (i, program), notes in moved.items():
        revised = replace(
            tracks[i],
            notes=_ordered(notes),
            program=program,
            name=f"乐句归位 GM {program + 1}",
        )
        if len(notes) == len(tracks[i].notes):
            result[i] = revised
        else:
            result.append(revised)
    if not conservative and model.phrase is not None:
        joined = _join_fragments(result, guide, cancel)
        if joined:
            log(f"    [声部复核] 根据速写与主谱共同支持的音色衔接 {joined} 条碎轨")
    # 跨窗补票可能只改到八度齐奏的一侧。先合碎轨，否则保护的短句会再被合回。
    if model.phrase is not None and changed:
        checked = [i for i in changed if conservative or None in decisions[i]]
        protect_wind_lines(result, tracks, checked)
    if not conservative and model.phrase is not None:
        restored = reconnect(result, guide, cancel)
        if restored:
            log(f"    [声部复核] 按连续声部归位 {restored} 音")
    if use_orchestra:
        try:
            split = split_duet(result, guide, paths[0], orchestra, cancel)
        except (KeyError, ValueError, OSError, IndexError) as exc:
            log(f"    [声部复核] 无法区分弦乐与键盘，保留现有分轨。{exc}")
        else:
            if split:
                log(f"    [声部复核] 从混合轨分出 {split} 个弦乐或键盘音")
    winds = _missing_winds(result, wind_blocks)
    result.extend(winds)
    connected = connect_wind_chords(result, guide, winds)
    if connected:
        log(f"    [声部复核] 接回管乐和弦 {connected} 音")
    for i, offsets in slow_attacks.items():
        if tracks[i].program == result[i].program and not _expressive(result[i]):
            result[i] = _align_slow_attacks(result[i], offsets)
    added_count = sum(map(len, extra.values())) + sum(len(t.notes) for t in winds)
    log(
        f"    [声部复核] 补入 {added_count} 音，移至静音辅助轨 {sum(map(len, hidden.values()))} 音，整轨归位 {len(changed)} 轨，乐句归位 {sum(map(len, moved.values()))} 音"
    )
    return finish(result)
