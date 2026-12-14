import assert from "node:assert/strict";
import { MidiAudioEngine } from "../ui/midi_editor_web/audio_engine.js";

// 音源读取到内存后，仍要等待合成器完成解析才能播放。
const engine = new MidiAudioEngine();
engine.ctx = {
  state:"running",
  async suspend(){ this.state = "suspended"; },
  async resume(){ this.state = "running"; }
};
const states = [];
engine.bindCallbacks({onStatusChange: state => states.push([state, engine.sfLoading])});
const font = {id:"demo", label:"测试音源", url:"data:application/octet-stream;base64,AA=="};
let finish;
const parsed = new Promise(resolve => { finish = resolve; });
let started;
const parsing = new Promise(resolve => { started = resolve; });
engine.ensureSynth = async () => true;
engine.synth = {
  stopAll() {},
  soundBankManager: {addSoundBank() { started(); return parsed; }}
};
engine.ensureContext = () => assert.fail("加载中不能启动播放");
const pending = engine.loadSoundFont(font);
assert.equal(engine.sfLoading, true);
await engine.play();
await parsing;
assert.equal(engine.ctx.state, "suspended");
await engine.play();
assert.equal(engine.isPlaying, false);
assert.equal(await engine.loadSoundFont(font), false);
assert.equal(engine.sfLoading, true);
finish();
assert.equal(await pending, true);
assert.equal(engine.ctx.state, "running");
assert.deepEqual(states, [["loading",true],["ready",false]]);

// 解码报错也要恢复音频设备，保证基础合成还能发声。
engine.synth.soundBankManager.addSoundBank = async () => { throw new Error("模拟解析失败"); };
const log = console.error;
try {
  console.error = () => {};
  assert.equal(await engine.loadSoundFont(font), false);
} finally {
  console.error = log;
}
assert.equal(engine.ctx.state, "running");
assert.equal(engine.sfLoading, false);

// 合成器不可用时恢复基础音色，不留下禁用状态。
engine.ensureSynth = async () => false;
assert.equal(await engine.loadSoundFont(font), false);
assert.deepEqual(states.at(-1), ["fallback",false]);
assert.equal(engine.sfLoaded, false);
assert.equal(engine.activeSoundFontId, "");
