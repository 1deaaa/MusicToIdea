"""复用合谱检测窗口，暂存缺少声学依据的短音与可疑高音加倍。"""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from .ensemble import section
from .note_support import duration_features, weak_sources
from .ownership import BRASS


class HeldReview:
    def __init__(self, tracks):
        self.doubles = set()
        self.notes = defaultdict(set)
        self.peaks = defaultdict(dict)
        for track in tracks:
            role = section(track)
            if role and not track.control_changes and not track.pitch_bends:
                self.notes[role].update(
                    (n.start, n.end, n.pitch)
                    for n in track.notes
                    if 0.14 <= n.start < n.end < n.start + 1.5
                )
        self.notes["mix"] = self.notes["wind"] | self.notes["strings"]

    def observer(self, role):
        if not self.notes[role]:
            return None

        def collect(maps, hop, origin, start, end, duration):
            keys = [
                k
                for k in self.notes[role]
                if start <= k[0] < end and k[1] <= duration and 21 <= k[2] <= 108
            ]
            if not keys:
                return
            local = np.array(keys, dtype=float)
            local[:, :2] -= origin
            values = duration_features(maps, hop, local)
            for key, row in zip(keys, values):
                self.peaks[role][key] = row[:8].copy()

        return collect

    def observe_double(self, track, note):
        """联合复核可能插入或移除轨道，沿用暂存恢复时的唯一轨名和音色。"""
        self.doubles.add((track.name, track.program, note.start, note.end, note.pitch))

    def apply(self, tracks):
        # 名称和 GM 必须能在再次打开时唯一定位，整轨移空也会使原轨消失。
        names = Counter((t.name, t.program) for t in tracks if not t.is_drum)
        output = list(tracks)
        records = []
        # 先处理非铜管，只有最终仍在发声的同音才可作为高音加倍的依据。
        sounding = None
        order = sorted(range(len(tracks)), key=lambda i: tracks[i].program in BRASS)
        for i in order:
            tr = tracks[i]
            if self.doubles and tr.program in BRASS and sounding is None:
                sounding = defaultdict(list)
                for other in output:
                    if (
                        other.program not in BRASS
                        and not other.default_muted
                        and not other.is_drum
                    ):
                        for n in other.notes:
                            sounding[n.pitch].append(n)
            role = section(tr)
            if (
                not role
                or not tr.name
                or len(tr.name) > 256
                or names[tr.name, tr.program] != 1
                or tr.control_changes
                or tr.pitch_bends
            ):
                continue
            keep = []
            held = []
            # 同轨同键交叠在 MIDI 中无法可靠配对，跳过这类音，确保原样可恢复。
            collisions = set()
            last = {}
            for n in sorted(tr.notes, key=lambda note: note.start):
                prev = last.get(n.pitch)
                if prev and prev.end > n.start + 0.001:
                    collisions.update((id(prev), id(n)))
                if not prev or n.end > prev.end:
                    last[n.pitch] = n
            for n in tr.notes:
                key = n.start, n.end, n.pitch
                mix = self.peaks["mix"].get(key)
                stem = self.peaks[role].get(key)
                if id(n) in collisions or mix is None or stem is None:
                    keep.append(n)
                    continue
                if not (0 <= mix.max() <= 1 and 0 <= stem.max() <= 1):
                    keep.append(n)
                    continue
                mix_weak, stem_weak = weak_sources(n.start, n.end, mix, stem)
                doubled = (
                    sounding is not None
                    and (tr.name, tr.program, *key) in self.doubles
                    and any(
                        min(m.end, n.end) - max(m.start, n.start)
                        >= 0.5 * (n.end - n.start)
                        for m in sounding[n.pitch]
                    )
                )
                if not stem_weak or not (mix_weak or doubled):
                    keep.append(n)
                    continue
                held.append(
                    {
                        "source": tr.name,
                        "program": tr.program,
                        "pitch": n.pitch,
                        "start": n.start,
                        "end": n.end,
                        "velocity": n.velocity,
                        "mix": round(float(mix.max()), 6),
                        "stem": round(float(stem.max()), 6),
                        **({} if mix_weak else {"reason": "upper_double"}),
                    }
                )
            if held and keep:
                output[i] = replace(tr, notes=keep)
                records.extend(held)
        return output, records
