import { expression, mergeExpression } from "./automation.js";

// 预览中的编辑只影响当前候选。主谱在用户采纳前保持不变。
export const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));

export function createPhrase(app, params, restore) {
  const track = app._activeTrack();
  const selected = (track?.notes || []).filter(n => app.roll.selectedIds.has(n.id));
  const ids = new Set((params.source_ids || []).map(String));
  const matches = !params.reference && selected.length && selected.length === ids.size &&
    selected.every(n => ids.has(String(n.id))) && params.source_track === app.activeTrackIndex &&
    !!track.is_drum === !!params.is_drum;
  const notes = params.notes.map(({pitch, start, end, velocity}) => ({pitch, start, end, velocity}));
  const first = notes.reduce((s,n) => Math.min(s,n.start), params.origin ?? Infinity);
  const origin = Math.min(first,params.pitch_bends?.[0]?.[0] ?? Infinity,params.control_changes?.[0]?.time ?? Infinity);
  return {
    doc: app.doc, track, params, restore, notes, origin, cursor: 0,
    snapshot: matches ? JSON.stringify(selected) : null,
    anchor: matches ? Math.min(...selected.map(n => n.start)) : null,
    picked: -1, past: [], future: [], edited: !!params.edited,
    version: params.version || crypto.randomUUID(),
  };
}

// 仅保存草稿本身。重新打开时原选区编号可能已经用于另一组音符。
export function savedPhrases(drafts) {
  return drafts.filter(d => !d.params.reference && !d.restore && d.params.preview_id).map(d => ({
    preview_id:d.params.preview_id, name:d.params.name, program:d.params.program ?? 0,
    is_drum:!!d.params.is_drum, absolute:!!d.params.absolute, edited:d.edited,
    version:d.version, notes:d.notes, origin:d.origin, ...expression(d.params),
  }));
}

function expressionStart(draft) {
  if (!draft.params.absolute) return draft.anchor;
  return Math.min(draft.anchor, draft.params.pitch_bends?.[0]?.[0] ?? Infinity,
                  draft.params.control_changes?.[0]?.time ?? Infinity);
}

export function canReplace(app, draft) {
  if (!draft.snapshot || app.doc !== draft.doc || draft.track !== app._activeTrack() ||
      !!draft.track.is_drum !== !!draft.params.is_drum) return false;
  const selected = draft.track.notes.filter(n => app.roll.selectedIds.has(n.id));
  if (JSON.stringify(selected) !== draft.snapshot) return false;
  if (draft.params.pitch_bends?.length || draft.params.control_changes?.length) {
    const start = expressionStart(draft);
    const end = (draft.params.absolute ? draft.origin : draft.anchor) + duration(draft);
    if (draft.params.control_changes?.some(c=>![1,7,11,64].includes(c.number))) return false;
    if (draft.track.notes.some(n=>!app.roll.selectedIds.has(n.id) && n.start<end && n.end>start)) return false;
  }
  return true;
}

export function duration(draft) {
  return draft.notes.reduce((end,n) => Math.max(end,n.end),
    Math.max(draft.origin,draft.params.pitch_bends?.at(-1)?.[0] || 0,
      draft.params.control_changes?.at(-1)?.time || 0)) - draft.origin;
}

export function changeNotes(draft, notes) {
  if (!notes.length || draft.params.reference || JSON.stringify(draft.notes) === JSON.stringify(notes)) return;
  draft.past.push(draft.notes);
  if (draft.past.length > 64) draft.past.shift();
  draft.future = [];
  draft.notes = notes;
  draft.version = crypto.randomUUID();
  draft.edited = true;
  draft.cursor = Math.min(draft.cursor, duration(draft));
}

export function undoPhrase(draft, redo) {
  const [from, to] = redo ? [draft.future, draft.past] : [draft.past, draft.future];
  if (!from.length) return;
  to.push(draft.notes);
  draft.notes = from.pop();
  draft.picked = -1;
  draft.cursor = Math.min(draft.cursor, duration(draft));
  draft.version = crypto.randomUUID();
  draft.edited = draft.past.length > 0 || !!draft.params.edited;
}

export function replaceSelection(app, draft) {
  if (!canReplace(app, draft)) return false;
  const {track, notes, anchor, origin} = draft;
  const shift = draft.params.absolute ? 0 : anchor - origin;
  const fresh = notes.map(n => ({...n, id: ++app.nextNoteId,
    start: n.start + shift, end: n.end + shift}));
  const start = origin + shift;
  const curves = mergeExpression(track,expression(draft.params,shift),expressionStart(draft),start+duration(draft));
  app._pushUndoSnapshot();
  Object.assign(track,curves);
  track.notes = track.notes.filter(n => !app.roll.selectedIds.has(n.id)).concat(fresh)
    .sort((a,b) => a.start - b.start || a.pitch - b.pitch);
  app.roll.selectedIds.clear();
  app.roll.markAgent(fresh);
  app._recalcDuration();
  app._markDirty(true);
  app._renderTrackList();
  app._updateCountsUi();
  app.roll.requestRender();
  app._scheduleUiContextSync(true);
  if (app.audioEngine.isPlaying) app.audioEngine.applyTrackInstrumentChange();
  return true;
}
