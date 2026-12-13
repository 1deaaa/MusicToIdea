import assert from "node:assert/strict";
import {expression,mergeExpression,restoreExpression,scheduleExpression} from "../ui/midi_editor_web/automation.js";
import {createPhrase,savedPhrases,canReplace,replaceSelection} from "../ui/midi_editor_web/phrase_state.js";

const incoming = {
  name:"长笛", program:73, preview_id:"p", source_track:0, source_ids:["1"],
  notes:[{start:0,end:1,pitch:60,velocity:80}],
  pitch_bends:[[0,0],[.2,2048],[.4,4096],[1,0]],
  control_changes:[{number:11,time:.1,value:77},{number:11,time:.6,value:110}],
};
const calls=[];
const synth = {
  pitchWheel:(ch,v,opts)=>calls.push(["bend",v,opts.time]),
  controllerChange:(ch,k,v,opts)=>calls.push([k,v,opts.time]),
};
restoreExpression(synth,1,incoming,.25,9);
assert.deepEqual(calls[0],["bend",10240,9]);
assert.ok(calls.some(([k,v])=>k===11 && v===77));
calls.length=0;
scheduleExpression(synth,1,incoming,.25,.6,t=>t+9);
scheduleExpression(synth,1,incoming,.6,1,t=>t+9);
assert.deepEqual(calls,[["bend",12288,9.4],[11,110,9.6],["bend",8192,10]]);
const track={notes:[{...incoming.notes[0],start:4,end:5,id:1}],
  control_changes:[{number:11,time:3,value:60},{number:1,time:4,value:15}]};
const app={
  doc:{tracks:[track]}, _activeTrack:()=>track,activeTrackIndex:0,nextNoteId:1,
  roll:{selectedIds:new Set([1]),requestRender(){},markAgent(){}},
  _pushUndoSnapshot(){},_recalcDuration(){},_markDirty(){},_renderTrackList(){},
  _updateCountsUi(){},_scheduleUiContextSync(){},audioEngine:{isPlaying:false},
};
const draft=createPhrase(app,incoming);
assert.deepEqual(savedPhrases([draft])[0].pitch_bends,incoming.pitch_bends);
track.notes.push({id:2,start:4.2,end:4.7,pitch:63});
assert.equal(canReplace(app,draft),false);
track.notes.pop();
const expected=mergeExpression(track,expression(incoming,4),4,5);
assert.equal(replaceSelection(app,draft),true);
assert.deepEqual(track.pitch_bends,[[4,0],[4.2,2048],[4.4,4096],[5,0]]);
assert.deepEqual(track.control_changes,expected.control_changes);
assert.deepEqual(track.control_changes.at(-1),{number:11,time:5,value:60});
assert.equal(track.control_changes[1].number,1);
