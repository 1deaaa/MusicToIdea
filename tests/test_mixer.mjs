import assert from "node:assert/strict";
import {bakeMix,mixAt,planChanges} from "../ui/midi_editor_web/mix_state.js";
import {restoreExpression,scheduleExpression,mergeExpression} from "../ui/midi_editor_web/automation.js";
import {MidiAudioEngine} from "../ui/midi_editor_web/audio_engine.js";

const t = {volume:80,pan:14,control_changes:[
  {number:7,time:1,value:90},{number:10,time:1,value:125},
  {number:11,time:1.5,value:71},{number:7,time:2,value:120}
]};
const original = structuredClone(t);
const sent = [];
const synth = {pitchWheel(){}, controllerChange:(ch,k,v)=>sent.push([ch,k,v])};
restoreExpression(synth,17,t,.5,0);
assert.deepEqual(sent.slice(0,2),[[17,7,80],[17,10,78]]);
sent.length = 0;
scheduleExpression(synth,17,t,.5,2,x => x);
assert.deepEqual(sent,[[17,7,72],[17,10,127],[17,11,71],[17,7,96]]);
assert.deepEqual(t,original);
const states = [0,1,2].map(x=>mixAt(t,x));
bakeMix(t);
assert.deepEqual([0,1,2].map(x=>mixAt(t,x)),states);
assert.equal(t.control_changes.find(c=>c.number===11).value,71);
const baked = structuredClone(t);
bakeMix(t);
assert.deepEqual(t,baked);
assert.deepEqual(mergeExpression({}, {pitch_bends:[],control_changes:[{number:10,time:1,value:40}]},1,2)
  .control_changes.at(-1), {number:10,time:2,value:64});
assert.throws(()=>planChanges([t],[{track:0,volume:60},{track:0,pan:8}]));
assert.throws(()=>planChanges([t],[{track:0,pan:64}]));
assert.deepEqual(planChanges([t],[{track:0,solo:true}]),[{track:0,solo:true,muted:false}]);

const audio = new MidiAudioEngine();
const calls = [];
function param(name) {
  return {cancelScheduledValues(){},setTargetAtTime(){},
    setValueAtTime:(value,time)=>calls.push([name,value,time])};
}
audio.ctx = {createGain:()=>({gain:param("音量"),connect(){}}),
  createStereoPanner:()=>({pan:param("声像"),connect(){}})};
audio._fallbackVoiceMix(original,10,0,3,1);
const first = calls.splice(0);
audio._fallbackVoiceMix(t,10,0,3,1);
assert.deepEqual(calls,first);
assert.ok(calls.some(([k,v])=>k==="声像" && v===14/64));
