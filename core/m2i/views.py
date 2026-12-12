"""紧凑视图与绑定乐谱内容的短编号。"""

import hashlib
import json

from .note_edits import edit_key
from .registry import CommandResult


def note_index(score):
    return track_index(score.tracks, score.note_id_map)


def track_index(tracks, note_id_map):
    keys = [
        edit_key(
            i,
            tr,
            note_id_map.get((i, j), f"t{i}_n{j}"),
            n.pitch,
            n.start,
            n.end,
            n.velocity,
        )
        for i, tr in enumerate(tracks)
        for j, n in enumerate(tr.notes)
    ]
    view = hashlib.sha256("".join(keys).encode()).hexdigest()[:16]
    return view, {f"n{i}": key for i, key in enumerate(keys, 1)}


def compact(data, mode, score, indices, lo, hi, offset, limit):
    view, mapping = note_index(score)
    ids = {value: key for key, value in mapping.items()}
    fields = {
        "melody": "name dur_beats",
        "rhythm": "pitch dur_beats vel",
        "velocity": "pitch vel",
        "vertical": "name vel",
        "events": "pitch start end vel",
        "compact": "name dur_beats vel",
    }[mode].split()
    columns = ["track_index", "bar", "beat", *fields]
    notes = data["notes"]
    if mode == "vertical":
        notes.sort(key=lambda n: (n["bar"], n["beat"], n["track_index"]))
    else:
        notes.sort(key=lambda n: (n["track_index"], n["start"]))
    rows = [[ids[n["key"]], *[n[k] for k in columns]] for n in notes]
    result = dict(
        view=view,
        tracks={i: score.tracks[i].name for i in sorted(indices)},
        columns=["id", *columns],
        rows=rows,
        total=data["total_matched_notes"],
        next_offset=data["next_offset"],
        meters=data["meters"],
    )
    if mode == "events":
        from .theory import bar_beat_to_time

        start = bar_beat_to_time(lo, 1, score.tempo_grid) if lo else 0
        end = bar_beat_to_time(hi + 1, 1, score.tempo_grid) if hi else float("inf")
        events = []
        for i in sorted(indices):
            tr = score.tracks[i]
            events.extend(
                [t, i, "bend", v] for t, v in tr.pitch_bends if start <= t < end
            )
            events.extend(
                [c.time, i, f"cc{c.number}", c.value]
                for c in tr.control_changes
                if start <= c.time < end
            )
        result["automation"] = sorted(events, key=lambda row: row[0])[
            offset : offset + limit
        ]
        result["automation_total"] = len(events)
        if len(events) > offset + limit:
            result["next_offset"] = offset + limit
    text = json.dumps(
        {k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False
    )
    return CommandResult(
        data=result, text=text + "\n" + "\n".join(" ".join(map(str, r)) for r in rows)
    )
