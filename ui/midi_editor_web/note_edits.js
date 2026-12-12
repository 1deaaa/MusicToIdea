// 全部原值匹配才交付新轨道，避免覆盖排队期间用户在钢琴窗中的修改。
export function editedTracks(tracks, edits) {
  if (!Array.isArray(edits) || !edits.length) return null;
  const changes = new Map();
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
  }
  return tracks.map(track => ({
    ...track,
    notes: track.notes.filter(n => changes.get(n) !== null).map(n =>
      changes.has(n) ? { ...n, ...changes.get(n), id: n.id } : n),
  }));
}
