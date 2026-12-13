import assert from "node:assert/strict";
import { PianoRollRenderer } from "../ui/midi_editor_web/piano_roll.js";
import { NoteHighlights, AGENT_INK, SELECTION_INK } from "../ui/midi_editor_web/note_highlights.js";

// 模拟帧时钟，验证两种状态共享一个循环，静止时不重画网格和力度栏。
let now = 0;
let tick;
globalThis.performance = { now: () => now };
globalThis.requestAnimationFrame = (cb) => { tick = cb; };
globalThis.Path2D = class {
  rect() {} moveTo() {} lineTo() {} quadraticCurveTo() {} closePath() {}
};
const offsets = [];
let clears = 0;
let lane = 0;
let grid = 0;
const ctx = {
  clearRect() { clears++; },
  stroke(path) { offsets.push([path, this.lineDashOffset]); },
  save() {}, beginPath() {}, rect() {}, clip() {}, setLineDash() {}, restore() {},
  fillRect() {}, strokeRect() {}, fill() {}, createLinearGradient: () => ({ addColorStop() {} }),
};
const highlights = Object.assign(Object.create(NoteHighlights.prototype), {
  reduceMotion: { matches: false }, ctx,
});
highlights.reset();
const roll = Object.assign(Object.create(PianoRollRenderer.prototype), {
  highlights, agentIds: new Set(), callbacks: { isPlaying: () => false, getPlayheadTime: () => 0 },
  cursors: [{style:{}},{style:{}}], KEYS_WIDTH:72, _width:960, scrollX:0, pxPerSec:120,
  _deleteAnims: [], _deleteParticles: [], _rightEraseRing: null, _dirty: true,
  _renderRoll() { grid++; }, _renderLane() { lane++; },
});
const draw = (selected, agent, width = 100) =>
  highlights.draw(ctx, 80, 40, width, 15, "#1D5FD6", selected, agent);
roll._startLoop();
draw(true, false);
assert.equal(ctx.strokeStyle, SELECTION_INK);
for (now of [100, 110, 600, 2100, 4600]) tick();
assert.deepEqual(offsets.map(o => o[1]), [-2, -12, -2, -12]);
assert.equal(lane, 1);
assert.equal(grid, 1);

// 大选区降低频率，短音隐藏星标，单独的 Agent 音符也持续流动。
highlights.reset();
for (let i = 0; i < 500; i++) draw(false, true, 6);
assert.equal(ctx.strokeStyle, AGENT_INK);
assert.equal(highlights.stars, null);
for (now of [4635, 4660, 4720]) tick();
assert.equal(offsets.length, 6);
assert.equal(offsets.at(-1)[0], highlights.shine);
assert.equal(grid, 1);

// 两种身份叠加，保留星标和冷色光带，外框仍为选区。
highlights.reset();
assert.equal(highlights.draw(ctx, 80, 40, 55, 15, "#1D5FD6", true, true, 50), 0);
assert.equal(highlights.stars, null);
assert.equal(draw(true, true), 14);
assert.equal(ctx.strokeStyle, SELECTION_INK);
tick();
assert.ok(highlights.stars);
assert.deepEqual(offsets.slice(-2).map(o => o[0]), [highlights.selection, highlights.shine]);
highlights.reduceMotion.matches = true;
tick();
assert.equal(highlights.painted, null);
highlights.reduceMotion.matches = false;
now += 100;
tick();
assert.equal(offsets.length, 10);
highlights.reset();
tick();
assert.equal(highlights.painted, null);
const afterClear = clears;
now += 100;
tick();
assert.equal(clears, afterClear);
roll.markAgent([{id: 1}]);
roll.markAgent([{id: 2}]);
assert.deepEqual([...roll.agentIds], [1, 2]);
tick();
const before = [grid, lane];
roll.callbacks.isPlaying = () => true;
roll.callbacks.getPlayheadTime = () => 2;
tick();
assert.deepEqual([grid,lane], before);
assert.equal(roll.cursors[0].style.transform, "translate3d(312px, 0, 0)");
assert.equal(roll.cursors[0].style.transform, roll.cursors[1].style.transform);
