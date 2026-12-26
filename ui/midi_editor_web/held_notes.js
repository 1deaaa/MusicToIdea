// 暂存的是原谱有来源的音。齐奏时只检查原轨，不能用其他轨的同音替代。
export function heldTarget(doc, notes) {
  if (!notes?.length) return -1;
  const { source, program } = notes[0];
  const matches = doc.tracks.map((t, i) =>
    !t.is_drum && t.name === source && t.program === program ? i : -1).filter(i => i >= 0);
  if (matches.length !== 1) return -1;
  const track = doc.tracks[matches[0]];
  const active = new Map();
  for (const n of [...track.notes, ...notes]) {
    if (!active.has(n.pitch)) active.set(n.pitch, []);
    active.get(n.pitch).push(n);
  }
  for (const n of notes) {
    if (n.source !== source || n.program !== program || active.get(n.pitch).some(m =>
      m !== n && Math.min(n.end, m.end) - Math.max(n.start, m.start) > .001)) return -1;
  }
  return matches[0];
}

export function bindHeld(app, { showPhrase, reviewExcerpt, programShortName, stopOtherOverlay }) {
  const bar = document.getElementById("held-bar");
  const select = document.getElementById("held-source");
  const overlay = document.getElementById("held-overlay");
  const excerpt = document.getElementById("held-excerpt");
  const reset = document.getElementById("held-restore");
  let groups = new Map();
  let enabled = false;
  const current = () => groups.get(select.value) || [];

  function label(note) {
    const name = programShortName(note.program, false);
    const duplicate = [...groups.values()].some(([n]) =>
      n.program === note.program && n.source !== note.source);
    return duplicate ? name + " · " + note.source : name;
  }

  function listen(on) {
    if (on) stopOtherOverlay();
    enabled = on;
    overlay.textContent = on ? "关叠听" : "叠听";
    overlay.setAttribute("aria-pressed", String(on));
    app.audioEngine.applyTrackInstrumentChange();
  }

  function restore(notes, fromAgent = false) {
    const doc = app.doc;
    const index = heldTarget(doc, notes);
    const selected = new Set(notes);
    if (index < 0 || notes.some(n => !doc.review?.held?.includes(n))) {
      app.showToast("原轨已变化或同音重叠，暂存音已保留。请检查轨名、音色和重复音。");
      return false;
    }
    app._pushUndoSnapshot();
    if (enabled) listen(false);
    const track = doc.tracks[index];
    const fresh = notes.map(({ pitch, start, end, velocity }) =>
      ({ pitch, start, end, velocity, id: ++app.nextNoteId }));
    track.notes = track.notes.concat(fresh).sort((a,b) => a.start-b.start || a.pitch-b.pitch);
    doc.review.held = doc.review.held.filter(n => !selected.has(n));
    app.activeTrackIndex = index;
    fresh.sort((a, b) => a.start - b.start);
    app.roll.selectedIds = new Set(fresh.map(n => n.id));
    if (fromAgent) app.roll.markAgent(fresh);
    app._syncNextNoteId();
    app._recalcDuration();
    app._markDirty(true);
    app._renderTrackList();
    app._syncTrackInspector();
    app._updateCountsUi();
    app.roll.scrollX = Math.max(0, fresh[0].start - .6);
    app.roll.centerOnTrack({notes: fresh.filter(n => n.start < fresh[0].start + 8)});
    if (app.audioEngine.isPlaying) app.audioEngine.applyTrackInstrumentChange();
    app.showToast("已恢复到「" + label(notes[0]) + "」共 " + fresh.length + " 音，Ctrl+Z 可撤销");
  }

  function preview(notes, fromAgent = false) {
    if (!notes.length) return app.showToast("该时段没有这条轨的暂存音");
    const doc = app.doc;
    const version = doc.edit_version;
    showPhrase(app, { reference: true, name: label(notes[0]), program: notes[0].program,
      notes, is_drum: false }, () => {
        if (app.doc !== doc || doc.edit_version !== version) {
          app.showToast("乐谱已变，请重新核对暂存音");
          return false;
        }
        return restore(notes, fromAgent);
      });
  }

  overlay.onclick = () => {
    if (!enabled && app.doc.tracks.some(t => t.solo)) return app.showToast("请先取消独奏");
    if (!enabled && document.querySelector('[data-listen="audio"].active')) app._setListenMode("both");
    listen(!enabled);
    if (enabled && !app.audioEngine.isPlaying) app.togglePlay();
  };
  select.onchange = () => { if (enabled) listen(false); };
  excerpt.onclick = () => preview(reviewExcerpt(app, current()));
  reset.onclick = () => restore(current());

  return {
    stopOverlay() { if (enabled) listen(false); },
    remote(params, apply = false) {
      const ids = params.indices;
      const rows = app.doc.review?.held || [];
      if (!Array.isArray(ids) || !ids.length || new Set(ids).size !== ids.length ||
          ids.some(i => !Number.isInteger(i) || !rows[i])) return app.showToast("暂存记录已变化，请重新读取");
      const notes = ids.map(i => rows[i]);
      if (notes.some(n => n.program !== notes[0].program || n.source !== notes[0].source))
        return app.showToast("请一次选择同一条原轨的暂存音");
      if (apply) {
        if (!params.document_version) return app.showToast("请重新读取暂存记录");
        restore(notes, true);
        return;
      }
      preview(notes, true);
    },
    refresh(resetDoc) {
      const prev = resetDoc ? "" : select.value;
      const notes = app.doc?.review?.held || [];
      groups = new Map();
      for (const n of notes) {
        const key = JSON.stringify([n.source,n.program]);
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(n);
      }
      bar.classList.toggle("hidden", !notes.length);
      select.replaceChildren();
      for (const [key, rows] of groups) {
        rows.sort((a,b) => a.start-b.start);
        const option = new Option(label(rows[0]) + " · " + rows.length + " 音", key);
        const doubles = rows.filter(n => n.reason === "upper_double").length;
        option.title = "原轨 " + rows[0].source + (doubles ? "，含 " + doubles + " 个疑似高音加倍" : "");
        if (rows.some(n => n.reason === "other_piano")) {
          option.title += "，其他伴奏里的这些钢琴音在原曲中没有检测到对应起音，可以先试听再恢复";
        }
        if (rows.some(n => n.reason === "other_chord")) {
          option.title += "，密集和弦中的这些音缺少原声依据，可以先试听再恢复";
        }
        if (rows.some(n => n.reason === "guitar_double")) {
          option.title += "，合成器与电吉他反复同度起音，请试听确认是否为真实齐奏";
        }
        select.add(option);
      }
      if (groups.has(prev)) select.value = prev;
      if (enabled) listen(groups.has(prev) && !app.doc.tracks.some(t => t.solo));
    },
    playback(doc) {
      if (!enabled || !doc || !current().length) return doc;
      const notes = current();
      const track = {name: notes[0].source, program: notes[0].program, is_drum:false, notes, control_changes:[]};
      return {...doc, tracks:[...doc.tracks,track], duration:notes.reduce((t,n) => Math.max(t,n.end),doc.duration)};
    }
  };
}
