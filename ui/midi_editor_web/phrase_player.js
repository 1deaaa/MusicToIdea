import { expression } from "./automation.js";
import { clamp, duration, canReplace } from "./phrase_state.js";

// 原谱与候选共享同一段绝对时间。替换时先排除原选区，保留同轨其他声部。
export function mixTracks(app, draft, original) {
  const replace = canReplace(app, draft);
  const start = replace && !draft.params.absolute ? draft.anchor : draft.origin;
  const end = start + duration(draft);
  const tracks = app.doc.tracks;
  const solo = tracks.some(t => t.solo);
  const mix = [];
  for (const t of tracks) {
    if (t.muted || (solo && !t.solo)) continue;
    const notes = t.notes.filter(n => n.end > start && n.start < end &&
      (original || !replace || t !== draft.track || !app.roll.selectedIds.has(n.id)));
    if (notes.length) mix.push({...t, notes});
  }
  if (!original) {
    const {program,is_drum} = draft.params;
    const shift = start - draft.origin;
    const notes = draft.notes.map(n => ({...n,start:n.start+shift,end:n.end+shift}));
    mix.push({...expression(draft.params,shift),program:replace ? draft.track.program : program, is_drum, notes,
      pan:replace ? draft.track.pan : 0, volume:replace ? draft.track.volume : 100});
  }
  return {tracks:mix, start};
}

// 用同一音频时钟驱动游标和发音。拖到长音中间时只演奏余下部分。
export function phrasePlayer(app, current, paint, mode = () => "solo") {
  const audio = app.audioEngine;
  let generation = 0, frame = 0, timer = 0, clock = null;
  function pause() {
    generation++;
    cancelAnimationFrame(frame);
    clearInterval(timer);
    if (clock) {
      current().cursor = clamp(clock(), 0, duration(current()));
      audio.stopAudition();
    }
    clock = null;
    paint(false);
  }
  async function play() {
    if (clock) pause();
    const token = ++generation;
    let ctx;
    try {
      ctx = await audio.ensureContext();
    } catch {
      if (token === generation) app.showToast("暂时无法启动试听，请检查音频设备");
      return;
    }
    if (token !== generation) return;
    if (audio.isPlaying) app.stopPlayback();
    const draft = current();
    const length = duration(draft);
    if (draft.cursor >= length - 0.001) draft.cursor = 0;
    const initial = draft.cursor;
    const mix = mode() !== "solo" && !draft.params.reference
      ? mixTracks(app, draft, mode() === "original")
      : {start:draft.origin, tracks:[{...draft.params, notes:draft.notes}]};
    const trigger = audio.preparePhraseMix(mix.tracks, mix.start + draft.cursor);
    const queue = mix.tracks.flatMap((t,i) => t.notes.map(n => ({...n,i})));
    queue.sort((a,b) => a.start - b.start);
    let pos = 0;
    const start = ctx.currentTime - initial;
    clock = frameMs => Math.max(initial, (audio.displayTime?.(frameMs) ?? ctx.currentTime) - start);
    function schedule() {
      if (audio.isPlaying) return;
      const now = ctx.currentTime - start + mix.start;
      // 与主谱一样预排 140 毫秒，避免滚动或重绘阻塞时漏掉短音。
      const horizon = Math.min(now + .14, mix.start + length);
      trigger.schedule?.(horizon, t => start + t - mix.start);
      while (pos < queue.length && queue[pos].start <= horizon) {
        const n = queue[pos++];
        const at = Math.max(now, n.start);
        const len = Math.min(n.end, mix.start + length) - at;
        if (len > 0) trigger(n.i, n, start + at - mix.start, len, at);
      }
    }
    function tick(frameMs) {
      if (audio.isPlaying) return pause();
      draft.cursor = Math.min(length, clock(frameMs));
      // 画面可以提前到终点，声音仍需完整播完最后一击。
      if (draft.cursor >= length && clock() >= length) {
        pause();
        draft.cursor = 0;
        paint(false);
        return;
      }
      paint(true);
      frame = requestAnimationFrame(tick);
    }
    schedule();
    timer = setInterval(schedule, 12);
    tick();
  }
  return { pause, play, get playing() { return !!clock; },
    toggle() { return clock ? pause() : play(); } };
}
