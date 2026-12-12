import assert from "node:assert/strict";
import { availableNotes } from "../ui/midi_editor_web/review.js";

const note = { pitch: 60, start: 1, end: 1.5, velocity: 60 };
const doc = { review: { notes: [note] }, tracks: [{ notes: [{ ...note, start: .5 }] }] };
assert.deepEqual(availableNotes(doc), []);
doc.tracks[0].is_drum = true;
assert.deepEqual(availableNotes(doc), [note]);
doc.tracks.push({ notes: [{ ...note, start: 1.04 }] });
assert.deepEqual(availableNotes(doc), []);
doc.tracks.pop();
assert.deepEqual(availableNotes(doc), [note]);
assert.deepEqual(availableNotes({ tracks: [] }), []);
