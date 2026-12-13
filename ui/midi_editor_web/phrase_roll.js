import { clamp, duration, changeNotes } from "./phrase_state.js";

const LEFT = 42;
const TOP = 24;
const names = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
export const pitchName = p => names[p % 12] + (Math.floor(p / 12) - 1);

// 独立草稿画布。播放时只移动游标，改音和调整尺寸时再重绘音符。
export function bindPhraseRoll(canvas, current, player, changed, paintTime) {
  const ctx = canvas.getContext("2d");
  let view, boxes = [], drag = null;
  function draw() {
    const draft = current();
    const {width:w, height:h} = canvas.getBoundingClientRect();
    if (!draft || w < 60 || h < 40) return;
    const scale = devicePixelRatio || 1;
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    ctx.scale(scale, scale);
    const notes = drag?.notes || draft.notes;
    if (!drag?.notes) {
      let low = 127, high = 0;
      for (const n of notes) {
        low = Math.min(low, n.pitch);
        high = Math.max(high, n.pitch);
      }
      const count = Math.max(12, high - low + 5);
      const top = Math.min(127, Math.max(count - 1, Math.round((high + low + count - 1)/2)));
      view = {top, count, row:(h-TOP)/count, px:(w-LEFT-9)/duration(draft)};
    }
    const {top,count,row,px} = view;
    ctx.fillStyle = "#eee6d6";
    ctx.fillRect(0,0,w,h);
    ctx.font = "11px Georgia, serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i=0; i<count; i++) {
      const p = top-i, y = TOP+i*row;
      const black = names[p%12].length > 1;
      ctx.fillStyle = black ? "#eae3d6" : "#faf6ed";
      ctx.fillRect(LEFT,y,w,row);
      ctx.fillStyle = black ? "#554e47" : "#f4eddf";
      ctx.fillRect(0,y,LEFT-1,row);
      ctx.fillStyle = p%12 === 0 ? "#baac95" : "#dbd2c1";
      ctx.fillRect(0,y+row-1,w,1);
      if (row >= 12 || (p%12 === 0 && row >= 2)) {
        ctx.fillStyle = black ? "#fffaf1" : "#645b4e";
        ctx.fillText(pitchName(p),LEFT-6,y+row/2);
      }
    }
    const step = 2 ** Math.ceil(Math.log2(58/px));
    ctx.textAlign = "left";
    for (let t=0; LEFT+t*px<w-34; t+=step) {
      const x = LEFT+t*px;
      ctx.fillStyle = "#85796233";
      ctx.fillRect(x,TOP,1,h-TOP);
      ctx.fillStyle = "#645b4e";
      ctx.fillText(Number(t.toFixed(3))+"s", x+3,12);
    }
    boxes = notes.map((n,i) => {
      const x = LEFT+(n.start-draft.origin)*px;
      const y = TOP+(top-n.pitch)*row;
      const width = Math.max(3, (n.end-n.start)*px-1);
      const height = Math.max(2,row-2);
      const gradient = ctx.createLinearGradient(x,y,x+width,y);
      gradient.addColorStop(0, "#377979");
      gradient.addColorStop(.62, "#6563a5");
      gradient.addColorStop(1, "#996286");
      ctx.fillStyle = gradient;
      ctx.globalAlpha = .6+.4*n.velocity/127;
      ctx.fillRect(x,y+1,width,height);
      ctx.globalAlpha = 1;
      if (i === draft.picked) {
        ctx.strokeStyle = "#412f55";
        ctx.lineWidth = 2;
        ctx.strokeRect(x,y+1,width,height);
      }
      if (width>36 && row>14) {
        ctx.fillStyle = "white";
        ctx.fillText(pitchName(n.pitch),x+4,y+row/2);
      }
      // 默认弯音灵敏度为正负两个半音。
      const bends = draft.params.pitch_bends;
      if (bends?.length) {
        const first = bends.findLastIndex(([t]) => t <= n.start);
        let value = first < 0 ? 0 : bends[first][1];
        const center = y + row/2;
        ctx.beginPath();
        ctx.moveTo(x,center-value*row/4096);
        let changedPitch = value !== 0;
        for (let j=first+1; j<bends.length && bends[j][0]<n.end; j++) {
          const [t,v] = bends[j];
          changedPitch ||= v !== 0;
          value = v;
          ctx.lineTo(LEFT+(t-draft.origin)*px,center-v*row/4096);
        }
        if (changedPitch) {
          ctx.lineTo(x+width,center-value*row/4096);
          ctx.strokeStyle="#79451e";
          ctx.lineWidth=1.8;
          ctx.stroke();
        }
      }
      return {x,y,width};
    });
    paintTime();
  }
  function onCursor(e) {
    const x = LEFT+current().cursor*view.px;
    return Math.abs(e.offsetX-x) <= (e.pointerType === "touch" ? 10 : 5);
  }
  function hit(e) {
    return boxes.findLastIndex(b => e.offsetX >= b.x && e.offsetX <= b.x+b.width &&
      e.offsetY >= b.y && e.offsetY < b.y+view.row);
  }
  function seek(e) {
    const d = current();
    d.cursor = clamp((e.offsetX-LEFT)/view.px,0,duration(d));
    paintTime();
  }
  canvas.onpointerdown = e => {
    if (e.button !== 0 || !view || drag) return;
    const d = current();
    const i = d.params.reference || onCursor(e) || e.offsetY < TOP ? -1 : hit(e);
    const resume = player.playing;
    player.pause();
    canvas.setPointerCapture(e.pointerId);
    if (i < 0) {
      if (e.offsetY >= TOP && !onCursor(e)) {
        d.picked = -1;
        changed(false);
      }
      canvas.style.cursor = "grabbing";
      drag = {resume};
      seek(e);
      return;
    }
    d.picked = i;
    drag = {i, x:e.clientX, y:e.clientY, notes:d.notes.slice(),
      resize:boxes[i].x+boxes[i].width-e.offsetX < Math.min(7,boxes[i].width*.33)};
    changed(false);
  };
  canvas.onpointermove = e => {
    if (!drag) {
      if (!view) return;
      if (onCursor(e) || e.offsetY < TOP) {
        canvas.style.cursor = onCursor(e) ? "grab" : "ew-resize";
        return;
      }
      const i = hit(e);
      canvas.style.cursor = i < 0 || current().params.reference ? "crosshair" :
        boxes[i].x+boxes[i].width-e.offsetX < Math.min(7,boxes[i].width*.33) ? "ew-resize" : "move";
      return;
    }
    if (!drag.notes) return seek(e);
    const d = current();
    const old = d.notes[drag.i];
    const dt = Math.round((e.clientX-drag.x)/view.px*100)/100;
    const dp = Math.round((drag.y-e.clientY)/view.row);
    const shift = Math.max(d.origin-old.start,dt);
    drag.notes[drag.i] = drag.resize ?
      {...old, end:Math.max(old.start+.01,old.end+dt)} :
      {...old, pitch:clamp(old.pitch+dp,0,127), start:old.start+shift, end:old.end+shift};
    draw();
  };
  function finish(commit) {
    if (!drag) return;
    canvas.style.cursor = "default";
    const action = drag;
    drag = null;
    if (commit && action.notes) changeNotes(current(),action.notes);
    changed();
    if (commit && action.resume) player.play();
  }
  canvas.onpointerup = e => {
    if (drag && !drag.notes) seek(e);
    finish(true);
  };
  canvas.onpointercancel = canvas.onlostpointercapture = () => finish(false);
  canvas.ondblclick = e => {
    const d = current();
    if (d.params.reference || !view || e.offsetY < TOP || e.offsetX < LEFT || hit(e) >= 0) return;
    player.pause();
    const pitch = clamp(view.top-Math.floor((e.offsetY-TOP)/view.row),0,127);
    const start = d.origin + Math.max(0,Math.round((e.offsetX-LEFT)/view.px*100)/100);
    const end = start + Math.max(.05,Math.min(.25,duration(d)/8));
    d.picked = d.notes.length;
    changeNotes(d,[...d.notes,{pitch,start,end,velocity:82}]);
    changed();
  };
  return {draw, cancel() { drag = null; }};
}
