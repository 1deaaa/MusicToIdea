"""在两份独立自动转谱间尝试局部换轨。候选生成完全不读参考谱。"""
from collections import defaultdict
from copy import deepcopy

from core.midi.exporter import export_canonical_tracks_to_midi
from scripts.palette_metrics import aligned, inputs, links, labels, compare, measures, root, songs, read_midi_score


def propose(tracks, guide):
    # 只有另一版在同一音高上给出唯一且连续的乐句时，才允许移动中间音。
    result = deepcopy(tracks)
    destinations = defaultdict(list)
    seen = defaultdict(list)
    for i, t in enumerate(tracks):
        if t.default_muted or t.is_drum:
            continue
        destinations[t.program].append(i)
        for n in t.notes:
            seen[n.pitch].append((i, n))
    moves = defaultdict(list)
    for t in guide:
        if t.default_muted or t.is_drum or len(destinations[t.program]) != 1:
            continue
        dest = destinations[t.program][0]
        ordered = sorted(t.notes, key=lambda n: n.start)
        for left, mid, right in zip(ordered, ordered[1:], ordered[2:]):
            if not (.08 <= mid.end-mid.start <= 1.5 and
                    all(-.08 <= y.start-x.end <= .4 and abs(x.pitch-y.pitch) <= 7
                        for x,y in ((left,mid),(mid,right)))):
                continue
            matched = []
            for n in (left,mid,right):
                options = [(i,k) for i,k in seen[n.pitch] if abs(n.start-k.start) <= .08 and
                           min(k.end,n.end)-max(k.start,n.start) >= .5 * max(k.end-k.start,n.end-n.start)]
                if len(options) != 1:
                    break
                matched.append(options[0])
            if len(matched) != 3:
                continue
            src, note = matched[1]
            if src == dest or dest not in (matched[0][0],matched[2][0]):
                continue
            if any(i == dest and k.start < note.end and k.end > note.start for i,k in seen[note.pitch]):
                continue
            moves[id(note)].append(dest)
    count = 0
    for i, t in enumerate(tracks):
        for note, clone in zip(t.notes, result[i].notes[:len(t.notes)]):
            options = moves.get(id(note), [])
            if len(options) != 1:
                continue
            dest = result[options[0]]
            if any(n.pitch == note.pitch and n.start < note.end and n.end > note.start for n in dest.notes):
                continue
            result[i].notes.remove(clone)
            dest.notes.append(clone)
            count += 1
    for t in result:
        t.notes.sort(key=lambda n: n.start)
    return result, count


def run():
    for song in songs:
        scores = []
        for route in ("速写","分轨"):
            folder = root / route / song / "自动"
            scores.append(read_midi_score(folder / (folder / "完成.txt").read_text(encoding="utf8")))
        for route, (base,grid,review), (guide,_,_) in [("速写",*scores),("分轨",*scores[::-1])]:
            out, count = propose(base,guide)
            assert sorted((n.start,n.pitch,n.end,n.velocity) for t in out for n in t.notes) == sorted(
                (n.start,n.pitch,n.end,n.velocity) for t in base for n in t.notes)
            export_canonical_tracks_to_midi(out, root / (song+route+"局部实验.mid"),tempo_grid=grid,review=review)
            audio, truth = inputs(song)
            warp = aligned(song,audio,truth)
            pairs = links(truth,warp)
            print(song,route,count,measures(truth,warp,out)["同音色帧F1"],
                  compare(pairs,labels(pairs,base),labels(pairs,out)))


if __name__ == "__main__":
    run()
