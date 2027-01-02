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
            active[key] = (
                None if key in active else (i, tick, msg, programs[msg.channel])
            )
        else:
            start = active.pop(key, None)
            if start is not None:
                j, begin, on, program = start
                yield (
                    (begin, tick, msg.note, on.velocity, program, msg.channel == 9),
                    j,
                    i,
                )


def _check_append_channel(events, ti, anchor, channel):
    """仅在能确定后续声音归属的独占端口和通道上追加。"""
    port = 0
    for i, (_, msg) in enumerate(events[ti]):
        if msg.type == "midi_port":
            if i > anchor and port != msg.port:
                raise ValueError("末音后发生 MIDI 端口变化，请先确认续写位置")
            port = msg.port
    for index, row in enumerate(events):
        if index == ti:
            continue
        other_port = 0
        for _, msg in row:
            if msg.type == "midi_port":
                other_port = msg.port
            if other_port == port and getattr(msg, "channel", None) == channel:
                raise ValueError("其他物理轨共享续写通道，请先分配独立通道")


def prepare_note_edits(source: Path, tracks, edits: list[dict], *, appended=None) -> mido.MidiFile:
    """在原谱时间轴上校验并应用修改，冲突或歧义时整批拒绝。"""
    midi = mido.MidiFile(str(source))
    timeline = pretty_midi.PrettyMIDI(str(source))
    offset = _detect_legacy_bar_offset(midi)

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

    def locate(track, start, end, pitch, velocity):
        key = (to_tick(start), to_tick(end), pitch, velocity, track.program, track.is_drum)
        choices = locations.get(key, ())
        if len(choices) > 1:
            choices = [
                item
                for item in choices
                if decode_track_name(midi.tracks[item[0]].name) == track.name
            ]
        if len(choices) != 1:
            raise ValueError(
                "找不到唯一的原始 MIDI 音符对，请检查同键重叠或同名齐奏轨。"
            )
        return choices[0]

    changed = set()
    expected = defaultdict(dict)
    for edit in edits:
        before, after = edit["before"], edit["after"]
        track = tracks[edit["track"]]
        ti, j, i = locate(track, before["start"], before["end"], before["pitch"], before["velocity"])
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

    for index, additions in (appended or {}).items():
        track = tracks[index]
        if not track.notes:
            raise ValueError("原轨无音符，无法确认续写通道")
        # 乐谱轨号不等于原文件的物理轨号。用末音定位，拒绝含糊的同名齐奏或换音色。
        last_note = max(track.notes, key=lambda n: n.end)
        ti, j, _ = locate(track, last_note.start, last_note.end, last_note.pitch, last_note.velocity)
        row = events[ti]
        channel = row[j][1].channel
        _check_append_channel(events, ti, j, channel)
        for n in additions:
            begin, end = to_tick(n.start), to_tick(n.end)
            if begin >= end:
                raise ValueError("续写音长不足一个 MIDI tick")
            on = mido.Message("note_on", channel=channel, note=n.pitch, velocity=n.velocity)
            off = mido.Message("note_off", channel=channel, note=n.pitch, velocity=0)
            row.extend([(begin, on), (end, off)])
            expected[ti][id(on)] = (id(off), track.program)

    for ti in {index for index, _ in changed} | expected.keys():
        row = events[ti]
        # 音符移动后重新计算差分时间，轨尾可延长，其余消息保持原位。
        ordered = sorted(
            (event for event in row if event is not None), key=lambda e: e[0]
        )
        paired = {
            id(ordered[j][1]): (id(ordered[i][1]), key[4])
            for key, j, i in _paired_events(ordered)
        }
        if any(
            paired.get(identity) != target for identity, target in expected[ti].items()
        ):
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


def append_review_track(source: Path, draft) -> mido.MidiFile:
    """将单独的候选轨放到空闲端口和通道，保留原 MIDI 的全部消息及 tick。"""
    midi = mido.MidiFile(str(source))
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("试听轨仅支持使用每拍 tick 的同步 MIDI。")
    used = set()
    for track in midi.tracks:
        port = 0
        for msg in track:
            if msg.type == "midi_port":
                port = msg.port
            if hasattr(msg, "channel"):
                used.add((port, msg.channel))
    free = next(
        (
            (p, ch)
            for p in range(128)
            for ch in range(16)
            if ch != 9 and (p, ch) not in used
        ),
        None,
    )
    if free is None:
        raise ValueError("工程没有空闲的 MIDI 通道。")
    port, channel = free
    timeline = pretty_midi.PrettyMIDI(str(source))
    offset = _detect_legacy_bar_offset(midi)
    added = mido.MidiTrack()
    added.append(
        mido.MetaMessage("track_name", name=draft.name.encode("utf8").decode("latin1"))
    )
    if port:
        added.append(mido.MetaMessage("midi_port", port=port))
    added.append(mido.Message("program_change", program=draft.program, channel=channel))
    events = []
    releases = {}
    for n in sorted(draft.notes, key=lambda n: n.start):
        begin = int(timeline.time_to_tick(n.start + offset))
        end = max(begin + 1, int(timeline.time_to_tick(n.end + offset)))
        if begin < releases.get(n.pitch, 0):
            raise ValueError("当前 MIDI 分辨率无法区分同键连击。")
        releases[n.pitch] = end
        events.extend([(begin, 1, n.pitch, n.velocity), (end, 0, n.pitch, 0)])
    last = 0
    for tick, on, pitch, velocity in sorted(events):
        added.append(
            mido.Message(
                "note_on" if on else "note_off",
                note=pitch,
                velocity=velocity,
                channel=channel,
                time=tick - last,
            )
        )
        last = tick
    added.append(mido.MetaMessage("end_of_track"))
    midi.type = 1
    midi.tracks.append(added)
    return midi
