import assert from "node:assert/strict";
import { editedTracks } from "../ui/midi_editor_web/note_edits.js";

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
