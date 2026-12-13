import assert from "node:assert/strict";
import { editedTracks, movedTracks, rebuiltAgentIds } from "../ui/midi_editor_web/note_edits.js";

const note = { id: 4, pitch: 60, start: 1, end: 2, velocity: 70 };
const other = { ...note, id: 5, start: 3, end: 4 };
const tracks = [{ name: "Piano", solo: true, notes: [note, other] }];
const edit = { track: 0, name: "Piano", id: "4", before: note, after: { ...note, pitch: 62 } };
const changed = editedTracks(tracks, [edit]);
assert.equal(changed[0].notes[0].pitch, 62);
assert.equal(changed[0].notes[1], other);
assert.equal(changed[0].solo, true);
assert.equal(tracks[0].notes[0].pitch, 60);
assert.equal(editedTracks(changed, [edit]), null);
assert.equal(editedTracks(tracks, [edit, edit]), null);
assert.equal(editedTracks(tracks, [edit, { ...edit, id: "5" }]), null);
assert.deepEqual(editedTracks(tracks, [{ ...edit, after: null }])[0].notes, [other]);

const move = {source: 0, target: 1, id: "4"};
const pair = [...tracks, {name: "弦乐", notes: [], volume: .6}];
const moved = movedTracks(pair, [move]);
assert.equal(moved.tracks[1].notes[0].id, 4);
assert.equal(moved.tracks[1].volume, .6);
assert.equal(moved.tracks[0].notes.length, 1);
assert.equal(pair[0].notes.length, 2);
assert.equal(movedTracks(pair, [move, move]), null);
assert.equal(movedTracks([...tracks, {notes: [note]}], [move]), null);

// 在头部插入音符，后移的旧音仍按内容对应，保留之前的标记。
const rebuilt = [{ notes: [
  { ...note, id: 10, pitch: 71 }, { ...note, id: 11 }, { ...other, id: 12 },
] }];
assert.deepEqual([...rebuiltAgentIds(tracks, rebuilt, new Set([5]))], [10, 12]);
assert.equal(rebuiltAgentIds(tracks, [{ notes: [other] }], new Set()).size, 0);
