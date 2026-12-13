import { clamp, duration } from "./phrase_state.js";

// 用同一音频时钟驱动游标和发音。拖到长音中间时只演奏余下部分。
export function phrasePlayer(app, current, paint) {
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
    const start = ctx.currentTime - draft.cursor;
    const queue = draft.notes.slice().sort((a,b) => a.start - b.start);
    let pos = 0;
    clock = () => ctx.currentTime - start;
    function schedule() {
      const now = clock() + draft.origin;
      while (pos < queue.length && queue[pos].start <= now + 0.005) {
        const n = queue[pos++];
        if (n.end > now) audio.auditionNote(n.pitch, n.velocity, draft.params.program,
          draft.params.is_drum, n.end - now);
      }
    }
    function tick() {
      if (audio.isPlaying) return pause();
      draft.cursor = clock();
      if (draft.cursor >= length) {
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
