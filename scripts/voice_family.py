"""用速写细类补充分轨粗类，比较同族、邻音及整句方案。"""
from collections import defaultdict
from dataclasses import replace

from core.m2i.parts import _index
from core.midi.schema import CanonicalTrack
from scripts.palette_metrics import aligned, inputs, links, labels, compare, measures, root, songs, read_midi_score


def phrases(notes):
    """相邻粗类音符间隔超过半秒时断句。"""
    group = []
    end = 0
    for n in sorted(notes, key=lambda n: n.start):
        if group and n.start > end + .5:
            yield group
            group = []
        group.append(n)
        end = max(end, n.end)
    if group:
        yield group


def propose(base, guide, mode):
    active = _index(base, float, 0, float("inf"))[1]
    evidence = _index(guide, float, 0, float("inf"))[1]
    moves = defaultdict(set)
    for gm in evidence.keys() - active.keys():
        coarse = gm // 8 * 8
        if coarse not in active or len(active[coarse] & evidence[gm]) < 40:
            continue
        anchors = []
        nearby = []
        originals = []
        for track in base:
            if track.is_drum or track.default_muted:
                continue
            for n in track.notes:
                if track.program == coarse:
                    originals.append(n)
                ticks = range(round(n.start * 20), round(n.end * 20))
                if not ticks or sum((n.pitch, t) in evidence[gm] for t in ticks) < len(ticks) / 3:
                    continue
                if track.program == coarse:
                    anchors.append(n)
                elif mode != "同族":
                    nearby.append(n)
        if mode == "整句":
            matched = {id(n) for n in anchors}
            anchors = [n for group in phrases(originals)
                       if sum(id(k) in matched for k in group) >= max(2, len(group) / 3)
                       for n in group]
        for n in anchors:
            moves[id(n)].add(gm)
        for n in nearby:
            if any(a.pitch == n.pitch and a.start < n.end and n.start < a.end for a in anchors):
                continue
            if any(abs(n.pitch - a.pitch) <= 5 and
                   -.05 <= max(n.start - a.end, a.start - n.end) <= .15 for a in anchors):
                moves[id(n)].add(gm)
                # 防止多个邻音在新轨上形成同音重叠，不把邻音当作新的乐句依据。
                # 其余冲突在收集候选后统一检查。
    additions = defaultdict(list)
    out = []
    for tr in base:
        kept = []
        for n in tr.notes:
            options = moves.get(id(n), ())
            if len(options) == 1 and not any(
                a.pitch == n.pitch and a.start < n.end and n.start < a.end
                for a in additions[next(iter(options))]
            ):
                additions[next(iter(options))].append(n)
            else:
                kept.append(n)
        out.append(replace(tr, notes=kept))
    for gm, notes in sorted(additions.items()):
        out.append(CanonicalTrack(str(gm), gm, notes=sorted(notes, key=lambda n: n.start)))
    return out, {gm: len(ns) for gm, ns in additions.items()}


def load(song, route):
    folder = root / route / song / "自动"
    return read_midi_score(folder / (folder / "完成.txt").read_text(encoding="utf8"))[0]


def run():
    for song in songs:
        base, guide = load(song, "分轨"), load(song, "速写")
        audio, truth = inputs(song)
        warp = aligned(song, audio, truth)
        pairs = links(truth, warp)
        before = labels(pairs, base)
        for mode in ("同族", "邻音", "整句"):
            out, counts = propose(base, guide, mode)
            assert sorted(id(n) for t in base for n in t.notes) == sorted(id(n) for t in out for n in t.notes)
            print(song, mode, counts, measures(truth, warp, out)["同音色帧F1"],
                  compare(pairs, before, labels(pairs, out)))


if __name__ == "__main__":
    run()
