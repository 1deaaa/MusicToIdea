import assert from "node:assert/strict";
import { canReplace, createPhrase, changeNotes, duration, undoPhrase, replaceSelection } from "../ui/midi_editor_web/phrase_state.js";
import { phrasePlayer } from "../ui/midi_editor_web/phrase_player.js";

const source = {id:7,pitch:60,start:4,end:5,velocity:70};
const track = {notes:[source]};
const app = {
  doc:{tracks:[track]}, _activeTrack:() => track, activeTrackIndex:0, nextNoteId:7,
  roll:{selectedIds:new Set([7]),markAgent() {},requestRender() {}},
  _pushUndoSnapshot() {}, _recalcDuration() {}, _markDirty() {}, _renderTrackList() {},
  _updateCountsUi() {}, _scheduleUiContextSync() {}, audioEngine:{isPlaying:false}
};
const params = {name:"长笛",program:73,source_track:0,source_ids:["7"],
  notes:[{pitch:64,start:1,end:2,velocity:81}]};
const a = createPhrase(app,params);
const b = createPhrase(app,params);
assert.equal(canReplace(app,a),true);
changeNotes(a,[{...a.notes[0],pitch:65,start:1.2,end:2.5}]);
assert.equal(duration(a),1.5);
assert.equal(b.notes[0].pitch,64);
assert.equal(params.notes[0].pitch,64);
undoPhrase(a,false);
assert.equal(a.notes[0].pitch,64);
undoPhrase(a,true);
assert.equal(a.notes[0].pitch,65);
source.velocity++;
assert.equal(replaceSelection(app,a),false);
source.velocity--;
assert.equal(replaceSelection(app,a),true);
assert.equal(track.notes[0].start,4.2);
assert.equal(track.notes[0].end,5.5);
assert.equal(canReplace(app,b),false);
const ref=createPhrase(app,{...params,reference:true});
changeNotes(ref,[source]);
assert.equal(ref.notes[0].pitch,64);
assert.equal(canReplace(app,ref),false);

// 光标落在长音内部时重发余下时值，异步初始化期间取消不能启动旧提案。
const clock = {currentTime:12};
const heard = [];
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
app.audioEngine = {
  async ensureContext(){return clock;},
  auditionNote(...args){heard.push(args);},
  stopAudition(){},
};
const player = phrasePlayer(app,()=>b,()=>{});
b.cursor=.75;
await player.play();
assert.deepEqual(heard,[[64,81,73,undefined,.25]]);
clock.currentTime+=.125;
player.pause();
assert.equal(b.cursor,.875);
const pending=player.play();
player.pause();
await pending;
assert.equal(heard.length,1);
