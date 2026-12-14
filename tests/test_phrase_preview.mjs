import assert from "node:assert/strict";
import { savedPhrases, canReplace, createPhrase, changeNotes, duration, undoPhrase, replaceSelection } from "../ui/midi_editor_web/phrase_state.js";
import { mixTracks, phrasePlayer } from "../ui/midi_editor_web/phrase_player.js";

const source = {id:7,pitch:60,start:4,end:5,velocity:70};
const track = {notes:[source]};
const app = {
  doc:{tracks:[track]}, _activeTrack:() => track, activeTrackIndex:0, nextNoteId:7,
  roll:{selectedIds:new Set([7]),markAgent(notes) { this.marked = notes.map(n => n.id); },requestRender() {}},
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
assert.deepEqual(app.roll.marked, [track.notes[0].id]);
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
  preparePhraseMix(tracks){
    return (i,n,when,len) => heard.push([n.pitch,n.velocity,tracks[i].program,tracks[i].is_drum,len]);
  },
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

// 合奏排除原选区，不能把同轨另一声部、静音参考和待替换音混在一起。
const melody = {program:40,notes:[source, {...source, id:8, pitch:67}]};
app.doc.tracks = [melody, {muted:true,notes:[source]}];
app._activeTrack = () => melody;
app.roll.selectedIds = new Set([7]);
const selected = createPhrase(app,{...params,preview_id:"a"});
const mix = mixTracks(app,selected,false);
assert.equal(mix.start,4);
assert.deepEqual(mix.tracks.flatMap(t=>t.notes.map(n=>n.pitch)),[67,64]);
assert.equal(mix.tracks[1].notes[0].start,4);
assert.deepEqual(mixTracks(app,selected,true).tracks[0].notes,melody.notes);
const absolute = createPhrase(app,{...params,absolute:true,origin:3.75,
  notes:[{pitch:65,start:4.03,end:5.03,velocity:90}]});
assert.equal(mixTracks(app,absolute,false).start,3.75);
assert.equal(replaceSelection(app,absolute),true);
assert.equal(melody.notes[1].start,4.03);
const stored = savedPhrases([selected, ref]);
assert.equal(stored.length,1);
assert.equal(stored[0].source_ids,undefined);
const restored = createPhrase(app, stored[0]);
assert.equal(canReplace(app,restored),false);
changeNotes(restored,[{...restored.notes[0],velocity:111}]);
assert.notEqual(restored.version,stored[0].version);

// 首次排程即覆盖主线程卡顿 100 毫秒期间的短音，实际起音仍按原时间。
const short = createPhrase(app,{...params,notes:[
  {pitch:63,start:0,end:.04,velocity:60},
  {pitch:64,start:.05,end:.09,velocity:60},
  {pitch:65,start:.25,end:.3,velocity:60}
]});
const times = [];
app.audioEngine.preparePhraseMix = () => (i,n,when) => times.push(when-clock.currentTime);
const quick = phrasePlayer(app,()=>short,()=>{});
await quick.play();
quick.pause();
assert.deepEqual(times.map(t=>Math.round(1000*t)),[0,50]);

// 画面先到尾部时不能提前停止合成器。
let paintFrame;
globalThis.requestAnimationFrame = fn => { paintFrame = fn; return 1; };
app.audioEngine.displayTime = t => clock.currentTime + (Number.isFinite(t) ? .03 : 0);
b.cursor = .75;
await player.play();
clock.currentTime += .23;
paintFrame(1000);
assert.equal(b.cursor, 1);
assert.equal(player.playing, true);
clock.currentTime += .03;
paintFrame(1030);
assert.equal(player.playing, false);
assert.equal(b.cursor, 0);
