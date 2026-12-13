// 临时乐句只在用户采纳后写入当前文档。
export function showPhrase(app, params, onRestore = null) {
  app.closePhrase?.();
  const doc = app.doc;
  const track = app._activeTrack();
  const selected = (track?.notes || []).filter(n => app.roll.selectedIds.has(n.id));
  const snapshot = JSON.stringify(selected);
  const notes = params.notes;
  if (!notes?.length) return;
  const begin = Math.min(...notes.map(n => n.start));
  const end = Math.max(...notes.map(n => n.end));
  const card = document.createElement("section");
  card.className = "phrase-preview";
  card.setAttribute("role", "dialog");
  card.innerHTML = `<header><b>✦ AI 乐句</b><span></span><button aria-label="关闭">×</button></header>
    <canvas width="620" height="152"></canvas><footer><button>▶ 试听</button>
    <button>加入新轨</button><button>替换选区</button></footer>`;
  card.querySelector("span").textContent = params.name + " · " + notes.length + " 音";
  document.body.append(card);
  const [dismiss, play, add, replace] = card.querySelectorAll("button");
  if (params.reference) {
    card.querySelector("b").textContent = onRestore ? "暂存原音" : "补音参考";
    card.querySelector("span").textContent = begin.toFixed(1) + " 秒起 · " + notes.length + " 音";
    if (onRestore) {
      add.textContent = "恢复到原轨";
      card.querySelector("span").textContent = params.name + " · " + begin.toFixed(1) + " 秒 · " + notes.length + " 音";
    }
    replace.remove();
  }
  const ids = new Set(params.source_ids || []);
  replace.disabled = params.reference || !selected.length || track.is_drum !== !!params.is_drum ||
    params.source_track !== app.activeTrackIndex || ids.size !== selected.length ||
    selected.some(n => !ids.has(String(n.id)));
  if (!replace.disabled) replace.textContent = "替换选区 (" + selected.length + ")";
  const roll = app.roll;
  const rect = roll.rollCanvas.getBoundingClientRect();
  const anchor = selected[0] || notes[0];
  const x = rect.left + roll.timeToX(anchor.start);
  const y = rect.top + roll.pitchToY(anchor.pitch);
  card.style.left = Math.max(8, Math.min(innerWidth - card.offsetWidth - 8,
    x + 34 + card.offsetWidth < innerWidth ? x + 26 : x - card.offsetWidth - 16)) + "px";
  card.style.top = Math.max(8, Math.min(innerHeight - card.offsetHeight - 8, y - 60)) + "px";
  const ctx = card.querySelector("canvas").getContext("2d");
  const top = Math.max(...notes.map(n => n.pitch));
  const bottom = Math.min(...notes.map(n => n.pitch));
  const gradient = ctx.createLinearGradient(0, 0, 620, 0);
  ["#317e86", "#6062ab", "#a34e74", "#b57831"].forEach((c,i) => gradient.addColorStop(i/3,c));
  ctx.fillStyle = gradient;
  for (const n of notes) {
    ctx.fillRect(10 + 600*(n.start-begin)/(end-begin), 8 + 126*(top-n.pitch+1)/(top-bottom+2),
      Math.max(4, 600*(n.end-n.start)/(end-begin)-2), 9);
  }
  let timers = [];
  function stop() {
    if (timers.length && !app.audioEngine.isPlaying) app.audioEngine.stopAudition();
    timers.forEach(clearTimeout);
    timers = [];
    play.textContent = "▶ 试听";
  }
  function key(e) { if (e.key === "Escape") close(); }
  function close() {
    stop();
    card.remove();
    document.removeEventListener("keydown", key);
    app.closePhrase = null;
  }
  document.addEventListener("keydown", key);
  app.closePhrase = dismiss.onclick = close;
  play.onclick = async () => {
    if (timers.length) return stop();
    await app.audioEngine.ensureContext();
    if (!card.isConnected) return;
    if (app.audioEngine.isPlaying) app.stopPlayback();
    play.textContent = "■ 停止";
    for (const n of notes) {
      timers.push(setTimeout(() => app.audioEngine.auditionNote(n.pitch, n.velocity,
        params.program, params.is_drum, n.end - n.start), (n.start - begin)*1000));
    }
    timers.push(setTimeout(stop, (end-begin)*1000 + 80));
  };
  add.onclick = () => {
    close();
    if (onRestore) return onRestore();
    if (doc === app.doc) app._handleRemoteUiCommand("add_draft_track", { ...params, preview: false });
  };
  replace.onclick = () => {
    const live = app._activeTrack();
    if (doc !== app.doc || live !== track ||
        JSON.stringify(live.notes.filter(n => roll.selectedIds.has(n.id))) !== snapshot) {
      app.showToast("选区已改变，请重新生成乐句");
      return;
    }
    const offset = Math.min(...selected.map(n => n.start)) - begin;
    const fresh = notes.map(n => ({...n, id: ++app.nextNoteId, start:n.start+offset, end:n.end+offset}));
    app._pushUndoSnapshot();
    track.notes = track.notes.filter(n => !roll.selectedIds.has(n.id)).concat(fresh).sort((a,b)=>a.start-b.start);
    roll.selectedIds.clear();
    roll.markAgent(fresh);
    app._recalcDuration();
    app._markDirty(true);
    app._renderTrackList();
    app._updateCountsUi();
    app._scheduleUiContextSync(true);
    close();
  };
}
