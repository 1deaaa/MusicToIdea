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
  return doc.review.notes.filter(n => !occupied.get(n.pitch)?.some(
    m => m.start < n.end && m.end > n.start || Math.abs(m.start - n.start) <= 0.08
  )).sort((a, b) => a.start - b.start);
}

export function bindReview(app, showPhrase) {
  const bar = document.getElementById("review-bar");
  const overlay = document.getElementById("review-overlay");
  const excerpt = document.getElementById("review-excerpt");
  const count = document.getElementById("review-count");
  const track = { name: "补音参考", program: 0, is_drum: false, notes: [], control_changes: [] };
  let enabled = false;
  let end = 0;

  function setEnabled(value) {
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
      start = track.notes.find(n => n.start >= now)?.start ?? track.notes[0].start;
      stop = start + 8;
    }
    const notes = track.notes.filter(n => n.start >= start && n.start < stop);
    if (!notes.length) return app.showToast("这段没有待试听的补音");
    const doc = app.doc;
    showPhrase(app, { ...track, notes, reference: true,
      document_version: doc.edit_version || doc.file_path || doc.file_name });
  };
  return {
    refresh(reset = false) {
      track.notes = availableNotes(app.doc);
      end = track.notes.reduce((t, n) => Math.max(n.end, t), 0);
      bar.classList.toggle("hidden", !track.notes.length);
      count.textContent = "补音参考 · " + track.notes.length;
      if (enabled) setEnabled(!reset && !!track.notes.length && !app.doc.tracks.some(t => t.solo));
    },
    playback(doc) {
      if (!enabled || !doc) return doc;
      return { ...doc, tracks: [...doc.tracks, track], duration: Math.max(doc.duration, end) };
    }
  };
}
