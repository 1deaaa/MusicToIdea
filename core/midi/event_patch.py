"""对现有 MIDI 只改指定音符的开关事件，其他消息保留绝对 tick 和原始顺序。"""

from collections import defaultdict
from pathlib import Path

import mido
import pretty_midi

from .exporter import _detect_legacy_bar_offset, decode_track_name


def _paired_events(track):
    """按通道配对音符，排除同键交叠而无法唯一确定的开关事件。"""
    active = {}
    programs = defaultdict(int)
    for i, (tick, msg) in enumerate(track):
        if msg.type == "program_change":
            programs[msg.channel] = msg.program
        if msg.type not in ("note_on", "note_off"):
            continue
        key = (msg.channel, msg.note)
        if msg.type == "note_on" and msg.velocity:
            active[key] = None if key in active else (i, tick, msg, programs[msg.channel])
        else:
            start = active.pop(key, None)
            if start is not None:
                j, begin, on, program = start
                yield (begin, tick, msg.note, on.velocity, program, msg.channel == 9), j, i


def prepare_note_edits(source: Path, tracks, edits: list[dict]) -> mido.MidiFile:
    """在原谱时间轴上校验并应用修改，冲突或歧义时整批拒绝。"""
    midi = mido.MidiFile(str(source))
    timeline = pretty_midi.PrettyMIDI(str(source))
    offset = _detect_legacy_bar_offset(source)

    def to_tick(seconds):
        return int(timeline.time_to_tick(float(seconds) + offset))

    events = []
    locations = defaultdict(list)
    for ti, track in enumerate(midi.tracks):
        tick = 0
        row = []
        for msg in track:
            tick += msg.time
            row.append((tick, msg))
        events.append(row)
        for key, j, i in _paired_events(row):
            locations[key].append((ti, j, i))

    changed = set()
    expected = defaultdict(dict)
    for edit in edits:
        before, after = edit["before"], edit["after"]
        track = tracks[edit["track"]]
        key = (to_tick(before["start"]), to_tick(before["end"]), before["pitch"],
               before["velocity"], track.program, track.is_drum)
        choices = locations.get(key, ())
        if len(choices) > 1:
            choices = [item for item in choices if decode_track_name(midi.tracks[item[0]].name) == track.name]
        if len(choices) != 1:
            raise ValueError("找不到唯一的原始 MIDI 音符对，请检查同键重叠或同名齐奏轨。")
        ti, j, i = choices[0]
        if (ti, j) in changed:
            raise ValueError("补丁重复修改同一原始事件。")
        changed.add((ti, j))
        row = events[ti]
        if after is None:
            row[j] = row[i] = None
            continue
        begin, end = to_tick(after["start"]), to_tick(after["end"])
        if begin >= end:
            raise ValueError("音长不足一个 MIDI tick。")
        on, off = row[j][1], row[i][1]
        row[j] = begin, on.copy(note=after["pitch"], velocity=after["velocity"])
        row[i] = end, off.copy(note=after["pitch"])
        expected[ti][id(row[j][1])] = (id(row[i][1]), track.program)

    for ti in {index for index, _ in changed}:
        row = events[ti]
        # 音符移动后重新计算差分时间，轨尾可延长，其余消息保持原位。
        ordered = sorted((event for event in row if event is not None), key=lambda e: e[0])
        paired = {
            id(ordered[j][1]): (id(ordered[i][1]), key[4])
            for key, j, i in _paired_events(ordered)
        }
        if any(paired.get(identity) != target for identity, target in expected[ti].items()):
            raise ValueError("修改后同键交叠或跨越了音色变化，请调整起止时间。")
        rebuilt = mido.MidiTrack()
        last = 0
        end_tick = 0
        for tick, msg in ordered:
            if msg.type == "end_of_track":
                end_tick = tick
                continue
            rebuilt.append(msg.copy(time=tick - last))
            last = tick
        rebuilt.append(mido.MetaMessage("end_of_track", time=max(0, end_tick - last)))
        midi.tracks[ti] = rebuilt
    return midi
