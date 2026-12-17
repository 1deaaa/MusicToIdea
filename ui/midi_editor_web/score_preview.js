// 整谱候选只替换音频引擎读取的谱面。钢琴窗选区、保存和实时上下文始终指向主谱。
export function buildTracks(original, rows, allocate) {
  return rows.map((row, index) => {
    const from = row.source_index === undefined ? index : row.source_index;
    const old = Number.isInteger(from) ? original[from] : null;
    return {
      id: old?.id ?? crypto.randomUUID(),
      name: String(row.name || `Track ${index+1}`),
      program: Math.max(0, Math.min(127, Math.round(Number(row.program || 0)))),
      is_drum: !!row.is_drum, muted: !!row.muted,
      solo: !row.muted && !!old?.solo, volume: old?.volume ?? 100,
      pan: old?.pan ?? 0, mixRef: old?.mixRef,
      is_aux: !!row.is_aux, aux_reason: String(row.aux_reason || ""),
      role: String(row.role || (row.is_drum ? "drums" : "other")),
      notes: (row.notes || []).map(n => ({
        id: allocate(), pitch: n.pitch, start: n.start, end: n.end, velocity: n.velocity,
      })).sort((a,b) => a.start-b.start || a.pitch-b.pitch),
      pitch_bends: row.pitch_bends || [], control_changes: row.control_changes || [],
    };
  });
}

export class ScorePreview {
  constructor(app, bar) {
    this.app = app;
    this.bar = bar;
    this.buttons = [...bar.querySelectorAll("button")];
    this.buttons[0].onclick = () => this.listen(false);
    this.buttons[1].onclick = () => this.listen(true);
    this.buttons[2].onclick = () => this.accept();
    this.buttons[3].onclick = () => this.close();
  }

  show(params) {
    if (params.score_id && this.app._scoreId !== params.score_id) return;
    if (!params.tracks?.length) return;
    const doc = this.app.doc;
    let id = 0, duration = 8;
    const tracks = buildTracks(doc.tracks, params.tracks, () => ++id);
    for (const t of tracks) for (const n of t.notes) duration = Math.max(duration, n.end + 2);
    this.candidate = {...doc, tracks, duration, tempo_grid: params.tempo_grid || doc.tempo_grid};
    this.params = params;
    this.bar.querySelector("strong").textContent = params.name || "整谱修订";
    this.bar.classList.remove("hidden");
    this.listen(true);
  }

  listen(useCandidate) {
    this.playback = useCandidate ? this.candidate : null;
    this.buttons.slice(0,2).forEach((btn,i) => btn.setAttribute("aria-pressed", String(!!i === useCandidate)));
    this.app.audioEngine.applyTrackInstrumentChange();
    this.app._scheduleUiContextSync(false);
  }

  close() {
    if (!this.params) return;
    const restore = !!this.playback;
    this.params = this.candidate = this.playback = null;
    this.bar.classList.add("hidden");
    if (restore) this.app.audioEngine.applyTrackInstrumentChange();
    this.app._scheduleUiContextSync(false);
  }

  accept() {
    const params = this.params;
    if (!params) return;
    this.close();
    this.app._handleRemoteUiCommand("apply_score_patch", params);
  }
}
