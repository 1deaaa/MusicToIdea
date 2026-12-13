import assert from "node:assert/strict";
import { heldTarget } from "../ui/midi_editor_web/held_notes.js";
import { availableNotes, reviewExcerpt } from "../ui/midi_editor_web/review.js";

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

// 同音的弦乐不可挡住圆号恢复，原轨已有的重复音需要拒绝。
const held = {...note, source:"圆号", program:60};
const horn = {name:"圆号",program:60,notes:[]};
const project = { tracks:[{name:"弦乐",program:48,notes:[note]},horn] };
assert.equal(heldTarget(project,[held]),1);
assert.equal(heldTarget(project,[held,{...held}]),-1);
horn.notes.push(note);
assert.equal(heldTarget(project,[held]),-1);
horn.notes.length=0;
project.tracks.push({...horn});
assert.equal(heldTarget(project,[held]),-1);
project.tracks.pop();
horn.program=57;
assert.equal(heldTarget(project,[held]),-1);

doc.review.held = [held];
assert.deepEqual(availableNotes(doc), []);
const app = {
  _activeTrack: () => ({notes:[{...note, id:1}]}),
  roll:{selectedIds:new Set([1])}, loopEnabled:true, loopStart:5, loopEnd:12,
  audioEngine:{getPlayheadTime:() => 13},
};
const later = {...note,start:10,end:11};
const rows = [note, later];
assert.deepEqual(reviewExcerpt(app, rows), [note]);
app.roll.selectedIds.clear();
assert.deepEqual(reviewExcerpt(app, rows), [later]);
app.loopEnabled = false;
assert.deepEqual(reviewExcerpt(app, rows), [note]);
assert.deepEqual(reviewExcerpt(app, []), []);
