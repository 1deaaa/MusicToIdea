import { savedPhrases, createPhrase, canReplace, replaceSelection, duration, changeNotes, undoPhrase, clamp } from "./phrase_state.js";
import { phrasePlayer } from "./phrase_player.js";
import { bindPhraseRoll, pitchName } from "./phrase_roll.js";
import { hydrateIcons, setIconButton } from "./icons.js";

// 一份文档共用一个预览台。新到的方案排在末尾，不覆盖当前试听与编辑。
export function showPhrase(app, params, restore = null) {
  const {variants, ...base} = params;
  const incoming = (variants || [base]).filter(v => v.notes?.length)
    .map(v => createPhrase(app, {...base, ...v}, restore));
  if (!incoming.length) return;
  if (params.parent_id) {
    const parent = app.phraseDesk?.find(params.parent_id);
    const donor = params.take_id && app.phraseDesk?.find(params.take_id);
    if (!parent || parent.version !== params.parent_version ||
        (params.take_id && donor?.version !== params.take_version))
      return app.showToast("草稿已更新，请让 AI 再读一次。");
    const {track, snapshot, anchor} = parent;
    Object.assign(incoming[0], {track, snapshot, anchor});
  }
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
    <header><b><span class="ui-ico ui-ico-sm" data-ico="sparkle"></span><span>AI 乐句</span></b><span></span><output aria-label="当前时间与总时长"></output>
      <button data-id="fold" title="收起预览，保留草稿" aria-label="收起或展开"><span class="ui-ico ui-ico-sm" data-ico="minus"></span></button>
      <button data-id="fit" title="放大或还原窗口" aria-label="放大或还原窗口"><span class="ui-ico ui-ico-sm" data-ico="maximize"></span></button>
      <button data-id="close" aria-label="关闭当前方案" title="移除当前方案及其本地草稿"><span class="ui-ico ui-ico-sm" data-ico="close"></span></button>
    </header>
    <nav aria-label="切换方案"></nav>
    <div class="phrase-sheet"><canvas tabindex="0" aria-label="拖动播放线或时间尺定位，双击空白加音，拖音符改位置，拖右端调长度"></canvas><i></i></div>
    <div class="phrase-tools">
      <span></span>
      <button data-id="down" title="降低半音">−1</button>
      <button data-id="up" title="升高半音">+1</button>
      <label>力度 <input type="number" min="1" max="127" aria-label="音符力度"></label>
      <button data-id="remove">删除</button>
      <button data-id="undo" title="撤销草稿修改"><span class="ui-ico ui-ico-sm" data-ico="undo"></span></button>
      <button data-id="redo" title="重做草稿修改"><span class="ui-ico ui-ico-sm" data-ico="redo"></span></button>
    </div>
    <footer><button data-id="play"><span class="ui-ico ui-ico-sm" data-ico="play"></span><span>试听</span></button><select aria-label="试听方式" title="单听候选、带伴奏合奏，或对照同一段原谱">
        <option value="solo">单听</option><option value="mix">合奏</option><option value="original">原谱</option>
      </select><small></small><button data-id="replace">替换选区</button>
      <button data-id="add">加入新轨</button></footer>
    <div class="phrase-grip" title="拖动调整窗口大小"></div>`;
  document.body.append(card);
  hydrateIcons(card);
  const el = sel => card.querySelector(sel);
  const btn = key => el('[data-id="'+key+'"]');
  const velocity = el('[type="number"]');
  const nav = el("nav");
  const mode = el("select");
  const player = phrasePlayer(app,current,paintTime,() => mode.value);
  mode.onchange = () => {
    const resume = player.playing;
    player.pause();
    card.focus({preventScroll:true});
    refresh(false);
    if (resume) player.play();
  };
  const roll = bindPhraseRoll(el("canvas"),current,player,refresh,paintTime);
  let saved = null;
  const fmt = t => Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0")+"."+Math.floor(t*10%10);

  function paintTime(playing = player.playing) {
    const d = current();
    if (!d) return;
    const len = duration(d);
    const playBtn = btn("play");
    const modeKey = playing ? "pause" : "play";
    if (playBtn.dataset.playMode !== modeKey) {
      playBtn.dataset.playMode = modeKey;
      setIconButton(playBtn, modeKey, playing ? "暂停" : "试听", { extraClass: "ui-ico-sm" });
    }
    const text = fmt(d.cursor)+" / "+fmt(len);
    if (el("output").textContent !== text) el("output").textContent = text;
    el(".phrase-sheet i").style.transform = "translateX("+((el("canvas").clientWidth-51)*d.cursor/len)+"px)";
  }

  function summary() {
    return drafts.map((d,i) => ({id:d.params.preview_id || "", name:d.params.name,
      count:d.notes.length, picked:d.picked, active:i===active,
      folded:card.classList.contains("folded"), edited:d.edited, reference:!!d.params.reference}));
  }

  let savedVersions = "";
  function syncDrafts() {
    const versions = drafts.filter(d => !d.params.reference).map(d => d.version).join(",");
    const changed = versions !== savedVersions;
    savedVersions = versions;
    if (changed) app._pendingDrafts = true;
    app._scheduleUiContextSync(false, changed);
  }

  function refresh(sync = true) {
    const d = current();
    if (!d) return;
    const ref = !!d.params.reference;
    const titleEl = el("header b");
    if (d.restore) {
      titleEl.textContent = "暂存原音";
    } else if (ref) {
      titleEl.textContent = "补音参考";
    } else {
      setIconButton(titleEl, "sparkle", "AI 乐句", { extraClass: "ui-ico-sm" });
    }
    el("header span").textContent = d.params.name+" · "+d.notes.length+" 音 · "+d.origin.toFixed(2)+" 秒起";
    if (d.params.pitch_bends?.length) el("header span").textContent += " · 弯音";
    if (d.params.control_changes?.length) el("header span").textContent += " · CC";
    el("header span").title = el("header span").textContent;
    nav.hidden = drafts.length === 1;
    nav.replaceChildren();
    drafts.forEach((row,i) => {
      const tab = document.createElement("button");
      tab.textContent = (i+1)+"  "+row.params.name;
      if (row.edited) {
        const dot = document.createElement("span");
        dot.className = "phrase-edited-dot";
        tab.append(dot);
      }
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
    mode.hidden = ref;
    el("small").textContent = ref ? "单听参考，采纳前不改谱" :
      mode.value === "mix" ? (canReplace(app,d) ? "合奏 · 临时替换选区" : "合奏 · 叠加到原谱") :
      mode.value === "original" ? "同段原谱 · 不含候选" : "拖动播放线定位 · 双击空白加音";
    roll.draw();
    if (sync) syncDrafts();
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
  }
  function close() {
    if (drafts.length === 1) {
      destroy();
      drafts.length = 0;
      syncDrafts();
      return;
    }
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
    if (card.classList.contains("folded")) return;
    if (e.code === "Escape") {
      e.preventDefault(); e.stopPropagation();
      if (current().params.reference) close();
      else fold(true);
      return;
    }
    if (!card.contains(e.target)) return;
    e.stopPropagation();
    if (e.target === velocity || e.target === mode) return;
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
    if (card.classList.contains("folded")) return fold(false);
    if (saved) {
      const {x,y,w,h}=saved;
      saved=null;
      card.style.width=w+"px"; card.style.height=h+"px"; position(x,y);
      setIconButton(btn("fit"), "maximize", "", { extraClass: "ui-ico-sm" });
    } else {
      saved={x:card.offsetLeft,y:card.offsetTop,w:card.offsetWidth,h:card.offsetHeight};
      fit();
      setIconButton(btn("fit"), "restore", "", { extraClass: "ui-ico-sm" });
    }
  }
  function fold(value) {
    if (value) player.pause();
    card.classList.toggle("folded",value);
    setIconButton(btn("fold"), value ? "plus" : "minus", "", { extraClass: "ui-ico-sm" });
    btn("fold").title = value ? "展开乐句预览" : "收起预览，保留草稿";
    fit();
    app._scheduleUiContextSync(false);
  }
  btn("fold").onclick = () => fold(!card.classList.contains("folded"));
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
    find: id => drafts.find(d => d.params.preview_id === id),
    entries: () => savedPhrases(drafts),
    updateTarget() {
      const disabled = !canReplace(app,current());
      if (btn("replace").disabled === disabled) return;
      if (mode.value !== "solo") player.pause();
      refresh(false);
    },
    append(items) {
      if (card.classList.contains("folded")) fold(false);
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
