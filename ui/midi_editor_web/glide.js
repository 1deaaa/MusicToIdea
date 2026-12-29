import { phrasePlayer } from "./phrase_player.js";

// 弯音轮作用于整条通道。只在独立音符内写入，边界零值可与相邻滑音共用。
export function planGlide(track, selected, kind, amount, seconds) {
  if (track?.is_drum) throw Error("鼓轨不支持滑音，请切换到旋律轨。");
  if (!selected.length || selected.length > 2) throw Error("请在钢琴窗选一个音，或选两个相邻音连接。");
  const [note, next] = selected;
  const {start, end} = note;
  const old = track.pitch_bends || [];
  const prior = old.filter(([t]) => t < start).at(-1)?.[1] ?? 0;
  const inside = old.filter(([t]) => t >= start && t < end);
  const rest = old.filter(([t]) => t < start || t >= end);
  if (prior && inside[0]?.[0] !== start) throw Error("这里有之前延续的弯音，请先复位。");
  if (track.notes.some(n => n !== note && n.start < end && n.end > start))
    throw Error("这里有同时发声的音，弯音会带动和弦。请先把旋律分到独立轨。");
  if (kind === "clear") {
    if (next) throw Error("请只选要清除滑音的那个音。");
    if (!inside.some(([,v]) => v)) throw Error("选中音符里没有滑音。");
    if (inside.at(-1)[1] && !old.some(([t]) => t === end))
      throw Error("滑音延伸到音符外，已保留原曲线。");
    return {points:prior ? [[start,0]] : [], rest:rest.filter(([t,v])=>t!==end || v!==0)};
  }
  if (inside.some(([,v]) => v)) throw Error("已有弯音，请先清除原滑音再写入。");
  if ((track.control_changes || []).some(c => [100,101].includes(c.number)))
    throw Error("这条轨有自定义控制参数，无法确认弯音范围。");
  const pedal = (track.control_changes || []).filter(c => c.number === 64 && c.time < end);
  if (pedal.filter(c => c.time <= start).at(-1)?.value >= 64 ||
      pedal.some(c => c.time > start && c.value >= 64))
    throw Error("请避开延音踏板踩下的时段，防止其他音一起滑动。");
  const join = kind === "join";
  if (join && !next) throw Error("请按住 Ctrl 再选下一音，或框选两个音。");
  if (!join && next) throw Error("两个音请用「滑向下一音」，单音滑入或滑出只需选一个音。");
  if (join && (next.start-end > .12 || track.notes.some(n => n !== note && n !== next && n.start >= end && n.start <= next.start)))
    throw Error("请选紧挨着的两个音，休止不要超过 120 毫秒。");
  const delta = join ? next.pitch-note.pitch : (kind === "up" || kind === "fall" ? -amount : amount);
  if (!delta || Math.abs(delta)>2) throw Error("默认弯音范围为上下两个半音，请选相差 1 或 2 个半音的音。");
  const entry = kind === "up" || kind === "down";
  const duration = Math.min(seconds, (end-start)*.8);
  if (duration < .025) throw Error("音符太短，请先拉长再添加滑音。");
  const from = entry ? start : end-duration;
  const steps = Math.ceil(duration/.008);
  const points = [];
  for (let i=0; i<=steps; i++) {
    const u = i/steps;
    const eased = u*u*(3-2*u);
    const value = Math.min(8191, Math.round(4096*delta*(entry ? 1-eased : eased)));
    points.push([from+u*(duration-.006), value]);
  }
  if (!entry && !rest.some(([t])=>t===end)) points.push([end,0]);
  return {points, rest};
}

export function bindGlide(app) {
  const el = id => document.getElementById("glide-"+id);
  const kind = el("kind"), size = el("size"), preview = el("preview");
  let draft;
  const player = phrasePlayer(app, () => draft, playing => {
    preview.textContent = playing ? "停止试听" : "试听滑音";
  });
  function choose() {
    player.pause();
    const n = app.roll.selectedIds.size;
    if (n === 2) kind.value = "join";
    if (n === 1 && kind.value === "join") kind.value = "up";
    size.disabled = kind.value === "join";
  }
  kind.addEventListener("change", () => { size.disabled = kind.value === "join"; });
  function act(action) {
    const stop = player.playing;
    player.pause();
    if (stop && action === "preview") return;
    const tr = app._activeTrack();
    try {
      const ids = app.roll.selectedIds;
      const notes = tr?.notes.filter(n=>ids.has(n.id)).sort((a,b)=>a.start-b.start) || [];
      const existing = action === "preview" && notes.length && notes.length <= 2 &&
        tr.pitch_bends?.some(([t,v])=>v && t>=notes[0].start && t<notes[0].end);
      const {points, rest} = existing ? {points:tr.pitch_bends.filter(([t])=>t<=notes.at(-1).end)}
        : planGlide(tr, notes, action === "clear" ? "clear" : kind.value,
            Number(size.value), Number(el("time").value)/1000);
      if (action === "preview") {
        if (app.audioEngine.sfLoading) throw Error("音源正在加载，请稍后试听。");
        app.phraseDesk?.pause();
        draft = {notes, origin:notes[0].start, cursor:0,
          params:{...tr, pitch_bends:points, control_changes:(tr.control_changes || []).filter(c => c.time < notes.at(-1).end)}};
        player.play();
        return;
      }
      if (app.audioEngine.isPlaying) app.stopPlayback();
      app._pushUndoSnapshot();
      tr.pitch_bends = rest.concat(points).sort((a,b)=>a[0]-b[0]);
      app._markDirty(true);
      app.roll.requestRender();
      app.showToast((action === "clear" ? "已清除滑音" : "已写入滑音")+"，Ctrl+Z 可撤销");
    } catch (err) { app.showToast(err.message); }
  }
  for (const action of ["apply","clear","preview"]) el(action).addEventListener("click",()=>act(action));
  return {choose, pause:player.pause};
}
