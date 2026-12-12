import assert from "node:assert/strict";
import { timeline } from "../ui/midi_editor_web/meter.js";

const grid = {
  bpm: 120, steady: false, tempo_changes: [[0,120],[2,60]],
  meters: [[0,4,4],[4,6,8],[10,3,4]],
};
const map = timeline(grid);
for (const [bar,beat,t] of [[0,2,.5],[1,3,3],[2,6,7.5],[3,1,8]]) {
  assert.equal(map.at(t).bar, bar);
  assert.equal(map.at(t).beat, beat);
  assert.equal(map.time(map.quarter(t)), t);
  assert.equal(map.at(map.time(map.start(bar))).bar,bar);
}
grid.steady = true;
assert.equal(timeline(grid).time(10),5);
assert.equal(timeline({meters:[[0,4,4],[2,3,4]]}).at(1).bar,1);
