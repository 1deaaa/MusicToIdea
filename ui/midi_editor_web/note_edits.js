// 全部原值匹配才交付新轨道，避免覆盖排队期间用户在钢琴窗中的修改。
export function editedTracks(tracks, edits) {
  if (!Array.isArray(edits) || !edits.length) return null;
  const changes = new Map();
  const touched = new Set();
  for (const { track, name, id, before, after } of edits) {
    const source = tracks[track];
    if (!source || source.name !== name || !before) return null;
    const target = source.notes.find(n => String(n.id) === id);
    if (!target || changes.has(target) ||
        target.pitch !== before.pitch || target.velocity !== before.velocity ||
        Math.abs(target.start - before.start) > 0.0001 ||
        Math.abs(target.end - before.end) > 0.0001) return null;
    if (after !== null && (!after || !Number.isInteger(after.pitch) ||
        after.pitch < 0 || after.pitch > 127 || !Number.isInteger(after.velocity) ||
        after.velocity < 1 || after.velocity > 127 || !Number.isFinite(after.start) ||
        !Number.isFinite(after.end) || after.start < 0 || after.end <= after.start)) return null;
    changes.set(target, after);
    touched.add(source);
  }
  return tracks.map(track => !touched.has(track) ? track : ({
    ...track,
    notes: track.notes.filter(n => changes.get(n) !== null).map(n =>
      changes.has(n) ? { ...n, ...changes.get(n), id: n.id } : n)
      .sort((a,b) => a.start - b.start || a.pitch - b.pitch),
  }));
}

// 只移动被点名的音符，保留原 ID、混音设置及各轨的演奏曲线。
export function movedTracks(tracks, moves) {
  if (!Array.isArray(moves) || !moves.length) return null;
  const result = tracks.map(t => ({ ...t, notes: [...t.notes] }));
  const changed = new Set();
  for (const {source, target, id} of moves) {
    const src = result[source], dst = result[target];
    if (!src || !dst || src === dst || !!src.is_drum !== !!dst.is_drum) return null;
    const index = src.notes.findIndex(n => String(n.id) === id);
    const note = src.notes[index];
    if (!note || changed.has(note) || dst.notes.some(n =>
      n.pitch === note.pitch && n.start < note.end && n.end > note.start)) return null;
    src.notes.splice(index, 1);
    dst.notes.push(note);
    changed.add(note);
  }
  for (const i of new Set(moves.map(m => m.target))) {
    result[i].notes.sort((a,b) => a.start - b.start || a.pitch - b.pitch);
  }
  return {tracks: result, notes: [...changed]};
}

// 批量修谱会重新分配编号。按轨内音符内容逐个抵消，避免前面增删一音后整段误亮。
export function rebuiltAgentIds(previous, rebuilt, marked) {
  const result = new Set();
  const key = n => [n.pitch, n.velocity, n.start.toFixed(4), n.end.toFixed(4)].join(":");
  rebuilt.forEach((track, i) => {
    const originals = new Map();
    for (const note of previous[i]?.notes ?? []) {
      const signature = key(note);
      const ids = originals.get(signature) ?? [];
      ids.push(note.id);
      originals.set(signature, ids);
    }
    for (const note of track.notes) {
      const original = originals.get(key(note))?.pop();
      if (original === undefined || marked.has(original)) result.add(note.id);
    }
  });
  return result;
}
