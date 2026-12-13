import assert from "node:assert/strict";
import { PianoRollRenderer } from "../ui/midi_editor_web/piano_roll.js";

// 只模拟帧时钟，验证扫光复用已有循环，结束后不再重画。
let now = 0;
let tick;
let reduce = false;
globalThis.window = { matchMedia: () => ({ matches: reduce }) };
globalThis.performance = { now: () => now };
globalThis.requestAnimationFrame = (cb) => { tick = cb; };

const frames = [];
let lane = 0;
let cost = 0;
const roll = Object.assign(Object.create(PianoRollRenderer.prototype), {
  selectedIds: new Set([1]),
  callbacks: { isPlaying: () => false },
  _deleteAnims: [], _deleteParticles: [], _rightEraseRing: null,
  _renderRoll(progress) { frames.push(progress); now += cost; },
  _renderLane() { lane++; },
});
roll._startLoop();
roll.highlightSelection();
tick();
now = 210;
tick();
now = 430;
tick();
tick();
assert.deepEqual(frames, [0, 0.5, 1]);
assert.equal(lane, 1);

cost = 18;
roll.highlightSelection();
tick();
tick();
assert.equal(roll._selectionStart, null);
assert.equal(frames.at(-1), 1);

reduce = true;
roll.highlightSelection();
assert.equal(roll._selectionStart, null);
reduce = false;
roll.selectedIds = new Set(Array.from({length: 500}, (_, i) => i));
roll.highlightSelection();
assert.equal(roll._selectionStart, null);
