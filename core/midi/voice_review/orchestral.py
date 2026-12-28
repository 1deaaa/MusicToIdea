"""管弦专用声部复核。先用含流行反例的网络判断适用范围，再用管弦网络核对音色。"""

from collections import Counter, defaultdict
from zipfile import BadZipFile

import numpy as np
import soundfile as sf
import torch

from ..recovery import PitchTimeline, has_onset, recovered_velocity
from ..schema import CanonicalNote, CanonicalTrack
from .continuity import indexed_events, reassign
from .features import align, candidates, stereo_view
from .model import PhraseTone, pitch_duration

_DEFAULT = {5: 40, 6: 48, 7: 60, 8: 68, 9: 73}
_FAMILIES = tuple(_DEFAULT)
_PROTECTED = ("piano", "bass", "guitar")


def _load(weights, prefix):
    with torch.device("meta"):
        net = PhraseTone()
    net.load_state_dict(
        {k: torch.from_numpy(weights[prefix + k]) for k in net.state_dict()},
        assign=True,
    )
    return net.eval()


def _duet_keyboard(notes, guide):
    """在同一段里同时找到小提琴和键盘，确定是否需要分辨轨内音色。"""
    if len(guide) < 30 or not len(notes):
        return None
    family = notes[:, 3] // 8
    if (
        (guide[:, 3] == 40).mean() > 0.15
        and (guide[:, 3] == 6).mean() > 0.095
        and (guide[:, 3] // 8 == 5).mean() > 0.18
        and np.isin(family, [7, 8, 9]).mean() < 0.12
        and np.isin(family, [0, 3, 5, 6]).mean() > 0.75
    ):
        return 6
    keyboard = (guide[:, 3] // 8 == 0) & (guide[:, 3] != 6)
    if (
        np.count_nonzero(keyboard) >= max(20, len(guide) * 0.1)
        and np.count_nonzero(guide[:, 3] == 40) >= 12
        and (guide[:, 3] // 8 == 5).mean() > 0.12
        and (keyboard | np.isin(guide[:, 3], [40, 41, 42, 43])).mean() >= 0.90
        and np.isin(family, [0, 3, 5, 6]).mean() > 0.80
    ):
        return 0
    return None


def _single_attack(events, i):
    return np.count_nonzero(
        (events[:, 1] == events[i, 1]) & (abs(events[:, 0] - events[i, 0]) < .07)
    ) == 1


def _piano_strings(net, events, guide, features):
    """分辨键盘中的小提琴线和被拆出的弦乐轨，保留同音齐奏。"""
    pairs = align(events, guide, 0.068)
    h = net(features, torch.from_numpy(pitch_duration(events)))
    p = net.tag(h)[:, [0, 5]].sigmoid().numpy()
    confidence = p[:, 1]
    selected = {}
    doubled = set()
    for track in np.unique(events[:, 4]):
        ids = np.flatnonzero(events[:, 4] == track)
        if events[ids[0], 3] == 0:
            # 混合轨按整组判断，逐个音筛掉较弱的弓弦音会在句中切回钢琴。
            line = [i for i in ids if i in pairs and guide[pairs[i], 3] == 40
                    and _single_attack(events, i)]
            if (len(line) >= max(12, .3 * len(ids))
                    and (confidence[line] - p[line, 0]).mean() > .6):
                selected.update(dict.fromkeys(line, 40))
                # 两个独立的输出都很强时，保留同音键盘，不以较高的一方覆盖。
                doubled.update(i for i in line if min(p[i]) >= .85)
            continue
        if len(ids) < 4 or events[ids[0], 3] // 8 not in (3, 6):
            continue
        matches = [pairs[j] for j in ids if j in pairs]
        if len(matches) < 0.35 * len(ids) or confidence[ids].mean() < 0.45:
            continue
        if (guide[matches, 3] // 8 == 5).mean() <= 0.65:
            continue
        if any(
            np.any(
                (abs(events[:, 0] - events[i, 0]) < 0.07)
                & (events[:, 1] == events[i, 1])
                & (events[:, 3] // 8 == 5)
            )
            for i in ids
        ):
            continue
        selected.update(dict.fromkeys(ids, 40))
    return selected, doubled


def _duet_labels(net, events, guide, features):
    pairs = align(events, guide)
    keys = [i for i, j in pairs.items() if guide[j, 3] == 6]
    if len(keys) < 12:
        return {}
    h = net(features, torch.from_numpy(pitch_duration(events)))
    p = net.tag(h)[:, [0, 5]].sigmoid()
    evidence = p[:, 1] - p[:, 0]
    if evidence[keys].mean() > -0.22:
        return {}
    # 音符级余弦相似度投票。分批计算，避免把整首曲子的两两相似度放进内存。
    vectors = torch.nn.functional.normalize(h, dim=1)
    score = evidence.clone()
    for ids in torch.arange(len(events)).split(256):
        similarity = vectors[ids] @ vectors.T
        similarity[torch.arange(len(ids)), ids] = 0
        score[ids] = (evidence[ids] + (similarity / 0.14).softmax(1) @ evidence) / 2
    # 速写可能也叫错乐器。只复用其分组，实际乐器由组内声学证据决定。
    groups = defaultdict(list)
    for i, j in pairs.items():
        groups[guide[j, 4]].append(i)
    for ids in groups.values():
        if len(ids) >= 5:
            mean = score[ids].mean()
            if abs(mean) > 0.25:
                score[ids] += mean.sign() * 0.85
    return {i: 40 if s > 0 else 6 for i, s in enumerate(score.tolist())}


def _matched_lines(net, events, guide, features):
    """两种乐器都已确认时，优先保持完整乐句，避免大提琴的低音被反复分给键盘。"""
    pairs = align(events, guide)
    if len(pairs) < 0.85 * len(events):
        return {}
    keys = [i for i, j in pairs.items() if guide[j, 3] == 6]
    violin = [i for i, j in pairs.items() if guide[j, 3] == 40]
    if min(len(keys), len(violin)) < 12:
        return {}
    h = net(features, torch.from_numpy(pitch_duration(events)))
    p = net.tag(h)[:, [0, 5]].sigmoid().numpy()
    score = p[:, 1] - p[:, 0]
    if score[keys].mean() > -0.50 or score[violin].mean() < 0.45:
        return {}

    groups = defaultdict(list)
    for i, j in pairs.items():
        groups[guide[j, 4]].append(i)
    labels = {}
    for indices in groups.values():
        program = int(guide[pairs[indices[0]], 3])
        support = score[indices].mean()
        if program != 6 and not (40 <= program <= 43 and support > 0):
            if abs(support) < 0.60:
                continue
            program = 40 if support > 0 else 6
        labels.update(dict.fromkeys(indices, program))
    # 邻近音只使用已经配对的主谱音，推断不能逐个向外传播。
    anchors = np.array(list(labels), dtype=int)
    for i in range(len(events)):
        if i in pairs:
            continue
        nearby = anchors[
            (abs(events[anchors, 0] - events[i, 0]) <= 0.6)
            & (abs(events[anchors, 1] - events[i, 1]) <= 6)
        ]
        programs = Counter(labels[j] for j in nearby)
        if len({program // 8 for program in programs}) == 1:
            labels[i] = programs.most_common(1)[0][0]
        else:
            labels[i] = 40 if score[i] > 0 else 6
    return labels


@torch.inference_mode()
def split_duet(tracks, guide, original, path, cancel, *, complete=False):
    """仅分开同一轨中的弦乐和键盘。保留所有音符及其演奏参数。"""
    if not path.is_file() or not np.any(guide[:, 3] == 40):
        return 0
    if complete and np.any((guide[:, 3] < 8) & (guide[:, 3] != 6)):
        return 0
    indexed = indexed_events(tracks)
    if not indexed:
        return 0
    notes = np.asarray(indexed, float)
    chosen = {}
    keyboard_doubles = set()
    net = None
    for start in range(0, int(notes[-1, 0]) + 1, 30):
        if cancel:
            cancel()
        lo, hi = np.searchsorted(notes[:, 0], [start, start + 30])
        b = notes[lo:hi].copy()
        if not len(b):
            continue
        g = guide[(guide[:, 0] >= start) & (guide[:, 0] < start + 30)]
        if len(b) + len(g) > 4000:
            if complete:
                return 0
            continue
        if complete:
            if not np.any(g[:, 3] == 6):
                return 0
            keyboard = 6
        else:
            keyboard = _duet_keyboard(b, g)
        if keyboard is None:
            continue
        if net is None:
            try:
                with np.load(path, allow_pickle=False) as weights:
                    if int(weights["version"]) != 1 or "duet.tag.weight" not in weights:
                        return 0
                    net = _load(weights, "duet.")
            except (BadZipFile, RuntimeError, TypeError, EOFError) as exc:
                raise ValueError(f"弦键模型读取失败 {path}，{exc}") from exc
        rate = sf.info(original).samplerate
        audio, _ = sf.read(
            original,
            start=start * rate,
            frames=30 * rate,
            dtype="float32",
            always_2d=True,
        )
        if not len(audio):
            return 0
        b[:, [0, 2]] -= start
        g[:, [0, 2]] -= start
        features = (
            torch.tensor(stereo_view(audio, rate, b), dtype=torch.float32) - 4
        ) / 3
        if complete:
            labels = _matched_lines(net, b, g, features)
            if not labels:
                return 0
        elif keyboard == 6:
            labels = _duet_labels(net, b, g, features)
        else:
            labels, doubled = _piano_strings(net, b, g, features)
            keyboard_doubles.update(lo + i for i in doubled)
        for i, program in labels.items():
            if tracks[int(b[i, 4])].role in _PROTECTED:
                continue
            # 整谱只确认一种键盘时，避免伴奏中的同一句在钢琴与羽管键琴间轮换。
            if b[i, 3] // 8 == program // 8 and not (
                complete and program == 6 and b[i, 3] == 0
            ):
                continue
            if keyboard == 0 or _single_attack(b, i):
                chosen[lo + i] = program
    moved = reassign(tracks, indexed, chosen)
    # reassign 会排除跨窗同音冲突，只给实际移走的音保留轻声键盘。
    retained = []
    for i in sorted(keyboard_doubles & chosen.keys()):
        start, pitch, end, _, _, velocity, _ = indexed[i]
        note = CanonicalNote(pitch, start, end, velocity)
        note.velocity = recovered_velocity(note, 0, direct=False)
        retained.append(note)
    if retained:
        tracks.append(CanonicalTrack("键盘齐奏", 0, notes=retained, role="recovered"))
    return moved


def _eligible(notes, guide, roles):
    return (
        len(guide) >= 20
        # 训练配器包含弦乐。纯管乐合奏容易被误分出并不存在的弦乐。
        and (
            np.any(notes[:, 3] // 8 == 5)
            or np.any(guide[:, 3] // 8 == 5)
            or np.any(np.isin(notes[:, 3], [48, 49]))
        )
        and np.isin(guide[:, 3] // 8, _FAMILIES).mean() > 0.30
        and np.isin(notes[:, 3] // 8, _FAMILIES).mean() > 0.18
        and np.isin(roles[notes[:, 4].astype(int)], _PROTECTED).mean() <= 0.2
    )


def _program(family, notes, guide):
    # 网络只预测乐器族，具体音色优先沿用本谱已有的乐器。
    for source in (notes, guide):
        votes = Counter(int(p) for p in source[:, 3] if p // 8 == family)
        if votes:
            return votes.most_common(1)[0][0]
    return _DEFAULT[family]


def _supplement(notes, candidates, confidence, families):
    """只恢复落在连续声部内的片段。不以零散高分音填补不同声部之间的空隙。"""
    for track in np.unique(candidates[:, 4]):
        ids = np.flatnonzero(candidates[:, 4] == track)
        if len(ids) < 6:
            continue
        p = confidence[ids].mean(0)
        family = int(p.argmax())
        if family not in _DEFAULT or p[family] < 0.72:
            continue
        if np.count_nonzero(families == family) < max(15, len(notes) * 0.25):
            continue
        for j in ids:
            if confidence[j, family] < 0.8:
                continue
            start, pitch, end, _, _, velocity = candidates[j]
            dt = abs(notes[:, 0] - start)
            dp = abs(notes[:, 1] - pitch)
            if np.any((dp == 0) & (dt < 0.08)):
                continue
            if np.any((dt < 0.5) & (dp < 8) & (families != family)):
                continue
            yield family, CanonicalNote(int(pitch), start, end, int(velocity))


def _guide_gaps(notes, guide, candidates, confidence, occupied):
    """速写与管弦模型都认同的声部，可以补入主谱没有覆盖的音区。"""
    for track in np.unique(candidates[:, 4]):
        ids = np.flatnonzero(candidates[:, 4] == track)
        if len(ids) < 6:
            continue
        program = int(candidates[ids[0], 3])
        family = program // 8
        if family not in _DEFAULT or confidence[ids].mean(0).argmax() != family:
            continue
        line = guide[guide[:, 4] == track]
        # 附近已有同一条旋律归到别的乐器时，避免在乐句中途插入新音色。
        conflicts = [i for i, j in align(line, notes, .075).items()
                     if notes[j, 3] // 8 != family]
        part = []
        for i in ids:
            if confidence[i].argmax() != family or confidence[i, family] < .70:
                continue
            start, pitch, end, _, _, velocity = candidates[i]
            if any(abs(line[j, 0] - start) < 1 and abs(line[j, 1] - pitch) < 12
                   for j in conflicts):
                continue
            note = CanonicalNote(int(pitch), start, end, int(velocity))
            if (not occupied.overlaps(note.pitch, start - .025, end + .025)
                    and not has_onset(occupied.starts, note, .09)):
                part.append(note)
        # 反复出现的同一个泛音可能被两路同时认成缺音。
        counts = Counter(n.pitch for n in part)
        if len(counts) < 2:
            continue
        for n in part:
            if counts[n.pitch] < 3 or counts[n.pitch] <= len(part) / 2:
                # 原专轨没有独立起音作证，沿用补音的伴奏力度。
                n.velocity = recovered_velocity(n, program, direct=False)
                yield family, n


@torch.inference_mode()
def review_orchestra(tracks, notes, guide, original, path, log, cancel):
    """返回新谱。配器证据不足时交回常规复核器。"""
    roles = np.array([track.role for track in tracks])
    if not path.is_file() or not _eligible(notes, guide, roles):
        return None
    try:
        with np.load(path, allow_pickle=False) as weights:
            if int(weights["version"]) != 1:
                raise ValueError("管弦复核权重版本不兼容")
            general = _load(weights, "general.")
            expert = _load(weights, "expert.")
    except (BadZipFile, RuntimeError, TypeError, EOFError) as exc:
        raise ValueError(f"管弦模型读取失败 {path}，{exc}") from exc

    blocks = []
    votes = defaultdict(list)
    count = 0
    rate = sf.info(original).samplerate
    for start in range(0, int(notes[-1, 0]) + 1, 30):
        if cancel:
            cancel()
        lo, hi = np.searchsorted(notes[:, 0], [start, start + 30])
        b = notes[lo:hi]
        if not len(b):
            continue
        g = guide[(guide[:, 0] >= start) & (guide[:, 0] < start + 30)]
        if len(b) + len(g) > 4000:
            return None
        c = candidates(b, g, np.empty((0, 4)))["c"]
        events = np.vstack((b, c))
        events[:, [0, 2]] -= start
        x, _ = sf.read(
            original,
            start=start * rate,
            frames=30 * rate,
            dtype="float32",
            always_2d=True,
        )
        if not len(x):
            return None
        a = (torch.tensor(stereo_view(x, rate, events), dtype=torch.float32) - 4) / 3
        meta = torch.from_numpy(pitch_duration(events))
        n = len(b)
        score = general.tag(general(a[:n], meta[:n])).sigmoid().numpy()
        count += np.count_nonzero(
            np.isin(score.argmax(1), _FAMILIES) & (score.max(1) > 0.60)
        )
        q = expert.tag(expert(a, meta)).sigmoid().numpy()
        blocks.append((start, c, q[n:]))
        for i in np.unique(b[:, 4]).astype(int):
            if roles[i] not in _PROTECTED:
                votes[i].append(q[:n][b[:, 4] == i])
    if count < 0.68 * len(notes):
        return None

    # 按整轨汇总，避免跨过分块边界就换乐器。
    programs = {f: _program(f, notes, guide) for f in _FAMILIES}
    changes = {}
    for i, parts in votes.items():
        evidence = np.vstack(parts)
        if len(evidence) < 4:
            continue
        p = evidence.mean(0)
        target = int(p.argmax())
        old = tracks[i].program // 8
        if target in programs and p[target] > 0.62 and p[target] - p[old] > 0.25:
            changes[i] = programs[target]
    result = list(tracks)
    events = indexed_events(tracks)
    chosen = {i: changes[e[4]] for i, e in enumerate(events) if e[4] in changes}
    moved = reassign(result, events, chosen)
    families = notes[:, 3].astype(int) // 8
    for i, program in chosen.items():
        families[i] = program // 8
    extra = defaultdict(list)
    for start, c, confidence in blocks:
        if cancel:
            cancel()
        # 相邻窗口的尾音也要参与冲突检查。
        left, right = np.searchsorted(notes[:, 0], [start - 0.5, start + 30.5])
        for family, note in _supplement(
            notes[left:right], c, confidence, families[left:right]
        ):
            extra[family].append(note)
    # 先保留原有补音。按整曲检查同音占用，跨过窗口的长音也不重复补。
    existing = [n for t in result if not t.is_drum and not t.default_muted for n in t.notes]
    occupied = PitchTimeline(existing + [n for part in extra.values() for n in part])
    resolved = np.asarray(indexed_events(result), dtype=float)
    for start, c, confidence in blocks:
        if cancel:
            cancel()
        left, right = np.searchsorted(resolved[:, 0], [start - 1, start + 31])
        local = guide[(guide[:, 0] >= start - 1) & (guide[:, 0] < start + 31)]
        for family, note in _guide_gaps(resolved[left:right], local, c, confidence, occupied):
            extra[family].append(note)
    for family, part in extra.items():
        # 不同速写乐器归到同一族后，同音重复不得互相截断。
        last = {}
        kept = []
        for note in sorted(part, key=lambda n: (n.start, n.pitch, -n.velocity)):
            previous = last.get(note.pitch)
            if previous is not None:
                if note.start - previous.start < 0.065:
                    continue
                previous.end = min(previous.end, note.start - 0.005)
            last[note.pitch] = note
            kept.append(note)
        program = programs[family]
        result.append(
            CanonicalTrack(
                f"管弦补音 GM {program + 1}", program, notes=kept, role="recovered"
            )
        )
        extra[family] = kept
    log(f"    [管弦声部] 归位 {moved} 音，补回 {sum(map(len, extra.values()))} 音")
    return result
