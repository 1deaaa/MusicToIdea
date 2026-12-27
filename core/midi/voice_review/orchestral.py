"""管弦专用声部复核。先用含流行反例的网络判断适用范围，再用管弦网络核对音色。"""

from collections import Counter, defaultdict
from zipfile import BadZipFile

import numpy as np
import soundfile as sf
import torch

from ..schema import CanonicalNote, CanonicalTrack
from .continuity import indexed_events, reassign
from .features import candidates, stereo_view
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


def _eligible(notes, guide, roles):
    return (
        len(guide) >= 20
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
