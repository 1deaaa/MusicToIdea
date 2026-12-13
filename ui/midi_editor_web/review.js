import { bindHeld } from "./held_notes.js";

// 参考音只在播放视图中存在。按当前谱面过滤已采纳的同音，撤销时自动恢复。
export function availableNotes(doc) {
  if (!doc?.review?.notes?.length) return [];
  const occupied = new Map();
  for (const track of doc.tracks) {
    if (track.is_drum || track.muted) continue;
    for (const n of track.notes) {
      if (!occupied.has(n.pitch)) occupied.set(n.pitch, []);
      occupied.get(n.pitch).push(n);
    }
  }
  for (const n of doc.review.held || []) {
    if (!occupied.has(n.pitch)) occupied.set(n.pitch, []);
    occupied.get(n.pitch).push(n);
  }
  return doc.review.notes.filter(n => !occupied.get(n.pitch)?.some(
    m => m.start < n.end && m.end > n.start || Math.abs(m.start - n.start) <= 0.08
  )).sort((a, b) => a.start - b.start);
}

// 两类试听都优先使用框选范围，其次为循环段，最后从下一处开始。
export function reviewExcerpt(app, rows) {
  if (!rows.length) return [];
  const selected = app._activeTrack()?.notes.filter(n => app.roll.selectedIds.has(n.id)) || [];
  let start, stop;
  if (selected.length) {
    start = Math.min(...selected.map(n => n.start));
    stop = Math.max(...selected.map(n => n.end));
  } else if (app.loopEnabled) {
    start = app.loopStart;
    stop = app.loopEnd;
  } else {
    const now = app.audioEngine.getPlayheadTime();
    start = rows.find(n => n.start >= now)?.start ?? rows[0].start;
    stop = start + 8;
  }
  return rows.filter(n => n.start >= start && n.start < stop);
}

export function bindReview(app, showPhrase, programShortName) {
  const bar = document.getElementById("review-bar");
  const overlay = document.getElementById("review-overlay");
  const excerpt = document.getElementById("review-excerpt");
  const count = document.getElementById("review-count");
  const track = { name: "补音参考", program: 0, is_drum: false, notes: [], control_changes: [] };
  let enabled = false;
  let end = 0;

  const held = bindHeld(app, {
    showPhrase, reviewExcerpt, programShortName,
    stopOtherOverlay() { if (enabled) setEnabled(false); },
  });

  function setEnabled(value) {
    if (value) held.stopOverlay();
    enabled = value;
    overlay.setAttribute("aria-pressed", String(enabled));
    overlay.textContent = enabled ? "关叠听" : "叠听";
    app.audioEngine.applyTrackInstrumentChange();
  }
  overlay.onclick = () => {
    if (!enabled && app.doc.tracks.some(t => t.solo)) {
      app.showToast("请先取消独奏，再与参考声部一起听");
      return;
    }
    if (!enabled && document.querySelector('[data-listen="audio"].active')) app._setListenMode("both");
    setEnabled(!enabled);
    if (enabled && !app.audioEngine.isPlaying) app.togglePlay();
  };
  excerpt.onclick = () => {
    const notes = reviewExcerpt(app, track.notes);
    if (!notes.length) return app.showToast("这段没有待试听的补音");
    const doc = app.doc;
    showPhrase(app, { ...track, notes, reference: true,
      document_version: doc.edit_version || doc.file_path || doc.file_name });
  };
  return {
    held,
    refresh(reset = false) {
      held.refresh(reset);
      track.notes = availableNotes(app.doc);
      end = track.notes.reduce((t, n) => Math.max(n.end, t), 0);
      bar.classList.toggle("hidden", !track.notes.length);
      count.textContent = "补音参考 · " + track.notes.length;
      if (enabled) setEnabled(!reset && !!track.notes.length && !app.doc.tracks.some(t => t.solo));
    },
    playback(doc) {
      doc = held.playback(doc);
      if (!enabled || !doc) return doc;
      return { ...doc, tracks: [...doc.tracks, track], duration: Math.max(doc.duration, end) };
    }
  };
}
