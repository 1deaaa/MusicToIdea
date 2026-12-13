import { createPhrase, canReplace, replaceSelection, duration, changeNotes, undoPhrase, clamp } from "./phrase_state.js";
import { phrasePlayer } from "./phrase_player.js";
import { bindPhraseRoll, pitchName } from "./phrase_roll.js";

// 一份文档共用一个预览台。新到的方案排在末尾，不覆盖当前试听与编辑。
export function showPhrase(app, params, restore = null) {
  const {variants, ...base} = params;
  const incoming = (variants || [base]).filter(v => v.notes?.length)
    .map(v => createPhrase(app, {...base, ...v}, restore));
  if (!incoming.length) return;
  if (!app.phraseDesk) app.phraseDesk = createDesk(app);
  app.phraseDesk.append(incoming);
}

function createDesk(app) {
  const drafts = [];
  let active = 0;
  const current = () => drafts[active];
  const card = document.createElement("section");
  card.className = "phrase-preview";
  card.setAttribute("role", "dialog");
  card.setAttribute("aria-label", "乐句预览");
  card.tabIndex = -1;
  card.innerHTML = `
    <header><b>✦ AI 乐句</b><span></span><output aria-label="当前时间与总时长"></output>
      <button data-id="fit" title="放大或还原窗口" aria-label="放大或还原窗口">⛶</button>
      <button data-id="close" aria-label="关闭当前方案" title="关闭当前方案">×</button>
    </header>
    <nav aria-label="切换方案"></nav>
    <div class="phrase-sheet"><canvas tabindex="0" aria-label="拖动播放线或时间尺定位，双击空白加音，拖音符改位置，拖右端调长度"></canvas><i></i></div>
    <div class="phrase-tools">
      <span></span>
      <button data-id="down" title="降低半音">−1</button>
      <button data-id="up" title="升高半音">+1</button>
      <label>力度 <input type="number" min="1" max="127" aria-label="音符力度"></label>
      <button data-id="remove">删除</button>
      <button data-id="undo" title="撤销草稿修改">↶</button>
      <button data-id="redo" title="重做草稿修改">↷</button>
    </div>
    <footer><button data-id="play">▶ 试听</button><small></small><button data-id="replace">替换选区</button>
      <button data-id="add">加入新轨</button></footer>
    <div class="phrase-grip" title="拖动调整窗口大小"></div>`;
  document.body.append(card);
  const el = sel => card.querySelector(sel);
  const btn = key => el('[data-id="'+key+'"]');
  const velocity = el('[type="number"]');
  const nav = el("nav");
  const player = phrasePlayer(app,current,paintTime);
  const roll = bindPhraseRoll(el("canvas"),current,player,refresh,paintTime);
  let saved = null;
  const fmt = t => Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0")+"."+Math.floor(t*10%10);

  function paintTime(playing = player.playing) {
    const d = current();
    if (!d) return;
    const len = duration(d);
    const label = playing ? "Ⅱ 暂停" : "▶ 试听";
    if (btn("play").textContent !== label) btn("play").textContent = label;
    const text = fmt(d.cursor)+" / "+fmt(len);
    if (el("output").textContent !== text) el("output").textContent = text;
    el(".phrase-sheet i").style.transform = "translateX("+((el("canvas").clientWidth-51)*d.cursor/len)+"px)";
  }

  function summary() {
    return drafts.map((d,i) => ({id:d.params.preview_id || "", name:d.params.name,
      count:d.notes.length, active:i===active, edited:d.edited, reference:!!d.params.reference}));
  }

  function refresh(sync = true) {
    const d = current();
    if (!d) return;
    const ref = !!d.params.reference;
    el("header b").textContent = d.restore ? "暂存原音" : ref ? "补音参考" : "✦ AI 乐句";
    el("header span").textContent = d.params.name+" · "+d.notes.length+" 音 · "+d.origin.toFixed(2)+" 秒起";
    nav.hidden = drafts.length === 1;
    nav.replaceChildren();
    drafts.forEach((row,i) => {
      const tab = document.createElement("button");
      tab.textContent = (i+1)+"  "+row.params.name+(row.edited ? " •" : "");
      tab.title = row.params.name;
      tab.setAttribute("aria-pressed",String(i===active));
      tab.onclick = () => select(i);
      nav.append(tab);
    });
    if (!nav.hidden) nav.children[active].scrollIntoView({block:"nearest",inline:"nearest"});
    const n = d.notes[d.picked];
    el(".phrase-tools").hidden = ref;
    el(".phrase-tools span").textContent = n ? pitchName(n.pitch)+" · "+(n.end-n.start).toFixed(2)+"s" : "整句";
    velocity.value = n?.velocity ?? "";
    velocity.disabled = !n;
    btn("remove").disabled = !n || d.notes.length === 1;
    btn("undo").disabled = !d.past.length;
    btn("redo").disabled = !d.future.length;
    btn("replace").hidden = ref;
    btn("replace").disabled = !canReplace(app,d);
    btn("add").textContent = d.restore ? "恢复到原轨" : "加入新轨";
    el("small").textContent = ref ? "单听参考，采纳前不改谱" : "拖动播放线定位 · 双击空白加音";
    roll.draw();
    if (sync) app._scheduleUiContextSync(false);
  }
  function select(i) {
    const compare = player.playing && !current().params.reference && !drafts[i].params.reference;
    player.pause();
    const position = current().cursor;
    roll.cancel();
    active = i;
    if (compare) current().cursor = position < duration(current()) ? position : 0;
    refresh();
    card.focus({preventScroll:true});
    if (compare) player.play();
  }
  function destroy() {
    player.pause();
    observer.disconnect();
    window.removeEventListener("resize",fit);
    window.removeEventListener("keydown",key,true);
    card.remove();
    app.closePhrase = app.phraseDesk = null;
    app._scheduleUiContextSync(false);
  }
  function close() {
    if (drafts.length === 1) return destroy();
    player.pause();
    drafts.splice(active,1);
    active = Math.min(active,drafts.length-1);
    roll.cancel();
    refresh();
    card.focus();
  }
  function update(fn) {
    const d=current();
    if (d.params.reference) return;
    player.pause();
    fn(d);
    refresh();
  }
  function transpose(step) {
    update(d => {
      const next = d.notes.map((n,i) => d.picked < 0 || i === d.picked ? {...n,pitch:n.pitch+step} : n);
      if (next.every(n => n.pitch>=0 && n.pitch<=127)) changeNotes(d,next);
    });
  }
  function remove() {
    update(d => {
      if (d.picked < 0 || d.notes.length === 1) return;
      changeNotes(d,d.notes.filter((_,i) => i !== d.picked));
      d.picked = -1;
    });
  }
  function key(e) {
    if (e.code === "Escape") {
      e.preventDefault(); e.stopPropagation(); close(); return;
    }
    if (!card.contains(e.target)) return;
    e.stopPropagation();
    if (e.target === velocity) return;
    if (e.code === "ArrowLeft" || e.code === "ArrowRight" || e.code === "Home") {
      const resume = player.playing;
      player.pause();
      const d = current();
      d.cursor = e.code === "Home" ? 0 :
        clamp(d.cursor + (e.code === "ArrowRight" ? 0.25 : -0.25),0,duration(d));
      paintTime();
      if (resume) player.play();
    } else if (e.code === "Space") player.toggle();
    else if (e.code === "Delete" || e.code === "Backspace") remove();
    else if (e.code === "ArrowUp" || e.code === "ArrowDown") transpose(e.code === "ArrowUp" ? 1 : -1);
    else if ((e.ctrlKey || e.metaKey) && ["KeyZ","KeyY"].includes(e.code))
      update(d => undoPhrase(d,e.shiftKey || e.code === "KeyY"));
    else return;
    e.preventDefault();
  }
  window.addEventListener("keydown",key,true);
  btn("close").onclick = close;
  btn("play").onclick = () => player.toggle();
  btn("down").onclick = () => transpose(-1);
  btn("up").onclick = () => transpose(1);
  btn("remove").onclick = remove;
  btn("undo").onclick = () => update(d => undoPhrase(d,false));
  btn("redo").onclick = () => update(d => undoPhrase(d,true));
  velocity.onchange = () => update(d => {
    if (!Number.isInteger(velocity.valueAsNumber) || !velocity.validity.valid) return;
    changeNotes(d,d.notes.map((n,i) => i===d.picked ? {...n,velocity:velocity.valueAsNumber} : n));
  });
  btn("add").onclick = () => {
    const d = current();
    if (d.doc !== app.doc) return destroy();
    player.pause();
    if (d.restore) {
      if (d.restore() === false) return;
    } else {
      app._handleRemoteUiCommand("add_draft_track", {...d.params, preview:false,
        notes:d.notes, document_version:app.doc.edit_version});
    }
    close();
  };
  btn("replace").onclick = () => {
    const d = current();
    if (!replaceSelection(app,d)) return app.showToast("原选区已改变，草稿仍保留，可加入新轨");
    close();
  };

  function position(x,y) {
    card.style.left = clamp(x,8,innerWidth-card.offsetWidth-8)+"px";
    card.style.top = clamp(y,8,innerHeight-card.offsetHeight-8)+"px";
  }
  function fit() {
    if (saved) { card.style.width="calc(100vw - 16px)"; card.style.height="calc(100vh - 16px)"; }
    position(card.offsetLeft,card.offsetTop);
    roll.draw();
  }
  function toggleFit() {
    if (saved) {
      const {x,y,w,h}=saved;
      saved=null;
      card.style.width=w+"px"; card.style.height=h+"px"; position(x,y);
    } else {
      saved={x:card.offsetLeft,y:card.offsetTop,w:card.offsetWidth,h:card.offsetHeight};
      fit();
    }
  }
  btn("fit").onclick = toggleFit;
  el("header").ondblclick = e => { if (!e.target.closest("button")) toggleFit(); };
  for (const [target, resize] of [[el("header"),false],[el(".phrase-grip"),true]]) {
    target.onpointerdown = e => {
      if (saved || e.button !== 0 || e.target.closest("button")) return;
      e.preventDefault();
      card.focus({preventScroll:true});
      const x=card.offsetLeft,y=card.offsetTop,w=card.offsetWidth,h=card.offsetHeight;
      target.setPointerCapture(e.pointerId);
      target.onpointermove = ev => {
        const dx=ev.clientX-e.clientX,dy=ev.clientY-e.clientY;
        if (resize) {
          card.style.width=clamp(w+dx,350,innerWidth-x-8)+"px";
          card.style.height=clamp(h+dy,292,innerHeight-y-8)+"px";
        } else position(x+dx,y+dy);
      };
      target.onlostpointercapture = () => { target.onpointermove=null; };
    };
  }
  const observer=new ResizeObserver(roll.draw);
  observer.observe(el("canvas"));
  window.addEventListener("resize",fit);
  app.closePhrase=destroy;
  return {
    summary, pause:player.pause,
    updateTarget() { btn("replace").disabled = !canReplace(app,current()); },
    append(items) {
      const first = !drafts.length;
      drafts.push(...items);
      if (!first && items[0].params.reference) select(drafts.length-1);
      else refresh();
      if (first) {
        const r=app.roll, rect=r.rollCanvas.getBoundingClientRect();
        const n=app._activeTrack()?.notes.find(n => r.selectedIds.has(n.id)) || current().notes[0];
        const x=rect.left+r.timeToX(n.start);
        position(x+card.offsetWidth+26<innerWidth ? x+18 : x-card.offsetWidth-18,
          rect.top+r.pitchToY(n.pitch)-64);
        card.focus({preventScroll:true});
      } else if (!items[0].params.reference) app.showToast("已追加 "+items.length+" 份方案，可在预览窗切换");
    }
  };
}
