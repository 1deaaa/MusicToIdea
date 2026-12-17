import { bakeMix, planChanges, settings } from "./mix_state.js";

const labelPan = v => v === 0 ? "中" : (v < 0 ? "左 " : "右 ") + Math.abs(v);
const q = id => document.getElementById(id);

function strip(name, color, index, master = false) {
  const el = document.createElement("section");
  el.className = master ? "mix-strip mix-master" : "mix-strip";
  el.style.setProperty("--channel", color);
  el.innerHTML = `
    <header><small>${master ? "Σ" : String(index+1).padStart(2,"0")}</small><strong></strong></header>
    ${master ? '<div class="mix-peak">采样峰值</div><output id="mix-db">— dBFS</output>' :
      '<output class="mix-pos"></output><input type="range" min="-64" max="63" data-key="pan" title="声像偏移 · 双击回中">'}
    <div class="mix-fader">
      <div class="mix-scale"><span>150</span><b>100</b><span>50</span><span>0</span></div>
      <input type="range" min="0" max="150" data-key="volume" title="音量 · 双击复位">
      <div class="mix-level"><i></i>${master ? "<i></i>" : ""}</div>
    </div>
    <output class="mix-val"></output>
    ${master ? '<small>立体声监听</small>' :
      '<div class="mix-ms"><button data-key="muted" title="静音">M</button><button data-key="solo" title="独奏">S</button></div>'}`;
  el.querySelector("strong").textContent = name;
  el.title = name;
  el.querySelector(".mix-level").title = master ? "MIDI 左右声道采样峰值" : "音符活动量，非音频电平";
  for (const input of el.querySelectorAll("[data-key]"))
    input.setAttribute("aria-label",name+" "+input.title);
  return el;
}

export class Mixer {
  constructor(app, colors) {
    this.app = app;
    this.colors = colors;
    this.panel = q("mix-panel");
    this.bank = q("mix-bank");
    q("btn-mix").onclick = () => this.open(this.panel.hidden);
    q("mix-close").onclick = () => this.open(false);
    q("mix-store").onclick = () => this.run("store");
    q("mix-swap").onclick = () => this.run("swap");
    q("mix-bake").onclick = () => {
      if (window.confirm("将各轨音量和声像偏移合入 CC7 / CC10，超出 MIDI 范围的值会截到边界。比较版本将清除。可撤销，保存乐谱后生效。"))
        this.run("bake");
    };
    const master = strip("MIDI 总控","#a7874b",0,true);
    this.panel.querySelector(".mix-body").append(master);
    this.master = master.querySelector("input");
    this.peaks = master.querySelectorAll("i");
    this.reset();
    const slider = app.el.sliderMidiVol;
    const refresh = () => {
      this.master.value = slider.value;
      master.querySelector(".mix-val").textContent = slider.value+"%";
    };
    slider.addEventListener("input",refresh);
    refresh();
    this.master.oninput = () => {
      slider.value = this.master.value;
      slider.dispatchEvent(new Event("input"));
    };
    this.master.ondblclick = () => { this.master.value = 100; this.master.oninput(); };
    this.panel.addEventListener("keydown", e => {
      if (e.key === "Escape") { e.stopPropagation(); this.open(false); }
      if (e.code === "Space" && e.target.tagName === "INPUT") {
        e.preventDefault(); this.app.togglePlay();
      }
    });
  }

  get tracks() { return this.app.doc?.tracks || []; }
  get comparable() { return this.tracks.length > 0 && this.tracks.every(t => t.mixRef); }

  reset() {
    this.ticket = null;
    this.gesture = null;
    this.revision = crypto.randomUUID();
    this.open(false);
  }

  open(show) {
    this.panel.hidden = !show;
    q("btn-mix").setAttribute("aria-expanded",String(show));
    if (show) this.render();
    else {
      this.disconnectMeter();
      const db = q("mix-db");
      db.textContent = "— dBFS";
      db.classList.remove("mix-hot");
      for (const bar of this.peaks) bar.style.transform = "scaleY(0)";
    }
  }

  invalidate() {
    this.revision = crypto.randomUUID();
  }

  report() {
    return {
      revision:this.revision, ticket:this.ticket, score:this.app._scoreId,
      version:this.app.doc?.edit_version || "", comparable:this.comparable,
      monitor:{mode:this.app.audioEngine.listenMode, volume:Number(this.master.value)},
      tracks:this.tracks.map((t,track) => ({track,name:t.name,...settings(t)}))
    };
  }

  remote(p) {
    if (!["apply","swap","store"].includes(p.op) || !p.ticket) return;
    const {score,version,revision} = this.report();
    if (p.score !== score || p.version !== version || p.revision !== revision || this.gesture) {
      this.app.showToast("混音或乐谱已变化，请重新读取。");
      return;
    }
    try {
      this.run(p.op,p.rows,p.ticket);
      this.open(true);
    } catch (err) { this.app.showToast(err.message); }
  }

  run(op, rows, ticket = null) {
    const tracks = this.tracks;
    if (!tracks.length) throw Error("请先添加乐器");
    if (op === "swap" && !this.comparable) throw Error("请先记住当前混音");
    if (!["apply","store","swap","bake"].includes(op)) throw Error("未知操作");
    const plan = op === "apply" ? planChanges(tracks,rows) : [];
    if (op === "bake") this.app._pushUndoSnapshot();
    else this.app._commitSnapshot(this.snapshot());
    for (const t of tracks) {
      if (op === "store" || (op === "apply" && ticket)) t.mixRef = settings(t);
      if (op === "swap") {
        const current = settings(t);
        Object.assign(t,t.mixRef);
        t.mixRef = current;
      }
      if (op === "bake") { bakeMix(t); delete t.mixRef; }
    }
    for (const {track,...changes} of plan) Object.assign(tracks[track],changes);
    if (op === "bake" || op === "apply" || op === "swap") this.app._markDirty(true);
    this.refresh(ticket,op === "bake");
    const msg = {store:"已记住当前分轨设置",swap:"已交换两个版本",bake:"已写入控制器，请保存乐谱"};
    if (msg[op] || ticket) this.app.showToast(msg[op] || "已应用 AI 混音，点击「交换试听」对比原版");
  }

  // 混音历史只存推子和比较版本，避免拖动时复制整份乐谱。
  snapshot() {
    return {mix:this.tracks.map(t => ({...settings(t),mixRef:t.mixRef}))};
  }

  restore(snapshot) {
    snapshot.mix.forEach((v,i) => Object.assign(this.tracks[i],v));
    this.refresh();
  }

  refresh(ticket = null, reanchor = false) {
    this.ticket = ticket;
    this.app.review.refresh();
    const audio = this.app.audioEngine;
    if (reanchor && audio.isPlaying) audio.seek(audio.getPlayheadTime());
    else audio.syncTrackMuteSolo();
    this.changed();
    this.app._renderTrackList();
    this.app.roll.requestRender();
  }

  changed() {
    this.revision = crypto.randomUUID();
    this.app._scheduleUiContextSync(true,!!this.ticket);
  }

  bind(slider, index, key, update) {
    const apply = () => {
      const t = this.tracks[index], v = Number(slider.value);
      if (settings(t)[key] === v) return;
      if (!this.gesture) this.gesture = this.snapshot();
      t[key] = v;
      this.app.audioEngine.syncTrackVolume(index);
      update(v);
      this.updateStrip(index);
      this.revision = crypto.randomUUID();
    };
    const finish = () => {
      if (!this.gesture) return;
      this.app._commitSnapshot(this.gesture);
      this.gesture = null;
      this.app._markDirty(true);
      if (this.panel.contains(slider)) this.app._renderTrackList({keepMixer:true});
      this.changed();
    };
    slider.oninput = apply;
    slider.onchange = slider.onblur = finish;
    slider.ondblclick = () => { slider.value = key === "volume" ? 100 : 0; apply(); finish(); };
  }

  updateStrip(i, check = true) {
    if (this.panel.hidden) return;
    const el = this.bank.children[i], t = settings(this.tracks[i]);
    if (!el) return;
    for (const k of ["pan","volume"]) el.querySelector('[data-key="'+k+'"]').value = t[k];
    el.querySelector(".mix-pos").textContent = labelPan(t.pan);
    el.querySelector(".mix-val").textContent = t.volume+"%";
    if (check) q("mix-bake").disabled = !this.tracks.some(t => (t.volume ?? 100) !== 100 || t.pan);
  }

  render() {
    if (this.panel.hidden) return;
    const scroll = this.bank.scrollLeft;
    this.bank.replaceChildren();
    this.lights = [];
    const solo = this.tracks.some(t => t.solo);
    this.tracks.forEach((t,i) => {
      const el = strip(t.name || "乐器",this.colors[i%this.colors.length].border,i);
      this.bank.append(el);
      this.lights.push(el.querySelector("i"));
      el.classList.toggle("mix-quiet",!!t.muted || (solo && !t.solo));
      for (const b of el.querySelectorAll("button")) {
        const key = b.dataset.key;
        b.setAttribute("aria-pressed",String(!!t[key]));
        b.onclick = () => this.run("apply",[{track:i,[key]:!t[key]}]);
      }
      for (const slider of el.querySelectorAll("input")) {
        this.bind(slider,i,slider.dataset.key,v => {
          if (slider.dataset.key !== "volume") return;
          const item = this.app.el.trackList.children[i];
          const input = item?.querySelector(".track-vol-slider");
          if (input) {
            input.value = v;
            item.querySelector(".track-vol-val").textContent = v+"%";
          }
        });
      }
      this.updateStrip(i,i === this.tracks.length-1);
    });
    this.bank.scrollLeft = scroll;
    q("mix-store").disabled = !this.tracks.length;
    q("mix-swap").disabled = !this.comparable;
    if (!this.tracks.length) {
      this.bank.textContent = "添加乐器后即可混音";
      q("mix-bake").disabled = true;
    }
  }

  disconnectMeter() {
    if (!this.split) return;
    this.source.disconnect(this.split);
    this.split.disconnect();
    this.split = null;
  }

  meter(now, levels) {
    if (this.panel.hidden || now - (this.last || 0) < 40) return;
    if (this.app.audioEngine.isPlaying) this.activeUntil = now + 1800;
    if (now > (this.activeUntil || 0)) return;
    this.last = now;
    const {ctx,midiGain} = this.app.audioEngine;
    if (!ctx || !midiGain) return;
    if (!this.split) {
      this.source = midiGain;
      this.split = ctx.createChannelSplitter(2);
      midiGain.connect(this.split);
      this.meters = [0,1].map(i => {
        const meter = ctx.createAnalyser();
        meter.fftSize = 2048;
        this.split.connect(meter,i);
        return meter;
      });
      this.samples = new Float32Array(2048);
    }
    this.lights.forEach((el,i) => {
      el.style.transform = "scaleY(" + Math.min(1,(levels[i] || 0)*(this.tracks[i]?.volume ?? 100)/100) + ")";
    });
    let max = 0;
    this.meters.forEach((meter,i) => {
      meter.getFloatTimeDomainData(this.samples);
      let peak = 0;
      for (const x of this.samples) peak = Math.max(peak,Math.abs(x));
      max = Math.max(max,peak);
      this.peaks[i].style.transform = "scaleY("+Math.max(0,Math.min(1,1+Math.log10(peak)/3))+")";
    });
    const db = q("mix-db");
    db.textContent = (max > .0001 ? (20*Math.log10(max)).toFixed(1) : "—")+" dBFS";
    db.classList.toggle("mix-hot",max >= 1);
  }
}
