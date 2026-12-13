"""按小节观测编曲织体，起音与持续发声分开统计。"""

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations

from .theory import bar_beat_to_time


def _doublings(attacks):
    """按轨对统计近同时、同音或相隔一个八度的起音，和弦内每对轨只计一次。"""
    counts = Counter()
    start = None
    voices = defaultdict(set)

    def flush():
        for a,b in combinations(sorted(voices),2):
            if voices[a] & voices[b]:
                counts[a,b,0] += 1
            elif any(p+12 in voices[b] or p-12 in voices[b] for p in voices[a]):
                counts[a,b,12] += 1

    for t,idx,pitch in sorted(attacks):
        if start is None or t-start > .035:
            flush()
            voices.clear()
            start = t
        voices[idx].add(pitch)
    flush()
    return [dict(tracks=[a,b],interval=interval,hits=n)
            for (a,b,interval),n in counts.most_common(5)]


def texture(tracks, grid, first, last, *, include_muted=False):
    if first is None or last is None or not 1 <= first <= last or last-first >= 512:
        raise ValueError("请指定连续的 1 至 512 小节")
    begin = max(1, first-1)
    edges = [bar_beat_to_time(i,1,grid) for i in range(begin,last+2)]
    windows = [[] for _ in edges[:-1]]
    names = {}
    for idx,tr in enumerate(tracks):
        if tr.default_muted and not include_muted:
            continue
        for note in tr.notes:
            if note.end <= edges[0] or note.start >= edges[-1]:
                continue
            names[idx] = tr.name
            i = max(0, bisect_right(edges,note.start)-1)
            while i < len(windows) and note.end > edges[i]:
                windows[i].append((idx,note))
                i += 1
    previous = set()
    rows = []
    attacks = []
    for i,events in enumerate(windows):
        bar = begin+i
        active = {idx for idx,_ in events}
        if bar >= first:
            left,right = edges[i:i+2]
            pitched = [(idx,n) for idx,n in events if not tracks[idx].is_drum]
            onsets = [(idx,n) for idx,n in events if n.start >= left]
            attacks.extend((n.start,idx,n.pitch) for idx,n in onsets if not tracks[idx].is_drum)
            span = sum(min(n.end,right)-max(n.start,left) for _,n in pitched)
            pitches = [n.pitch for _,n in pitched]
            rows.append(dict(bar=bar, tracks=sorted(active), entered=sorted(active-previous),
                             exited=sorted(previous-active), onsets=len(onsets),
                             drum_hits=sum(int(tracks[j].is_drum) for j,_ in onsets),
                             mean_voices=round(span/(right-left),2),
                             register=[min(pitches),max(pitches)] if pitches else None,
                             mean_velocity=round(sum(n.velocity for _,n in onsets)/len(onsets),1)
                             if onsets else None))
        previous = active
    # 仅标位置和观测量，不根据密度猜测主歌、副歌。
    shifts = []
    for a,b in zip(rows,rows[1:]):
        change = dict(bar=b["bar"], entered=b["entered"], exited=b["exited"],
                      voices_delta=round(b["mean_voices"]-a["mean_voices"],2),
                      onsets_delta=b["onsets"]-a["onsets"], drums_delta=b["drum_hits"]-a["drum_hits"])
        if (change["entered"] or change["exited"] or abs(change["voices_delta"]) >= 1
                or abs(change["onsets_delta"]) >= 4):
            shifts.append(change)
    shifts.sort(key=lambda r:(len(r["entered"])+len(r["exited"]),abs(r["voices_delta"]),
                              abs(r["onsets_delta"])), reverse=True)
    return dict(tracks=names, bars=rows, change_candidates=shifts[:6],
                doubling_candidates=_doublings(attacks),
                mean_voices=round(sum(r["mean_voices"] for r in rows)/len(rows),2),
                onsets_per_bar=round(sum(r["onsets"] for r in rows)/len(rows),2))
