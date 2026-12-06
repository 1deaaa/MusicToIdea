/**
 * ScoreStem Studio · 校谱试听台主控逻辑与 PySide6 QWebChannel 双向桥接
 */

import { MidiAudioEngine } from "./audio_engine.js";
import { PianoRollRenderer, TRACK_COLORS } from "./piano_roll.js";

// 精选 General MIDI 128 常用乐器中英对照表
const GM_PROGRAMS = [
  [0, "000 · 三角钢琴 Acoustic Grand Piano"],
  [1, "001 · 明亮钢琴 Bright Acoustic Piano"],
  [2, "002 · 电三角钢琴 Electric Grand Piano"],
  [4, "004 · 经典电钢 Rhodes EP"],
  [5, "005 · 合唱电钢 Chorused EP"],
  [6, "006 · 羽管键琴 Harpsichord"],
  [11, "011 · 颤音琴 Vibraphone"],
  [12, "012 · 马林巴 Marimba"],
  [16, "016 · 爵士风琴 Drawbar Organ"],
  [19, "019 · 教堂管风琴 Church Organ"],
  [24, "024 · 尼龙弦吉他 Nylon Guitar"],
  [25, "025 · 民谣钢弦吉他 Steel Guitar"],
  [26, "026 · 爵士电吉他 Jazz Electric Guitar"],
  [27, "027 · 清音电吉他 Clean Electric Guitar"],
  [28, "028 · 闷音吉他 Muted Electric Guitar"],
  [29, "029 · 过载电吉他 Overdriven Guitar"],
  [30, "030 · 失真电吉他 Distortion Guitar"],
  [32, "032 · 原声贝斯 Acoustic Bass"],
  [33, "033 · 指弹电贝斯 Finger Electric Bass"],
  [34, "034 · 拨片电贝斯 Pick Electric Bass"],
  [35, "035 · 无品贝斯 Fretless Bass"],
  [38, "038 · 合成贝斯 Synth Bass 1"],
  [40, "040 · 小提琴 Violin"],
  [41, "041 · 中提琴 Viola"],
  [42, "042 · 大提琴 Cello"],
  [43, "043 · 低音提琴 Contrabass"],
  [45, "045 · 弦乐拨奏 Pizzicato Strings"],
  [46, "046 · 竖琴 Orchestral Harp"],
  [48, "048 · 弦乐合奏 String Ensemble 1"],
  [49, "049 · 慢弦乐合奏 String Ensemble 2"],
  [52, "052 · 人声合唱 Choir Aahs"],
  [53, "053 · 人声吟唱 Voice Oohs"],
  [54, "054 · 合成人声 Synth Voice"],
  [56, "056 · 小号 Trumpet"],
  [57, "057 · 长号 Trombone"],
  [60, "060 · 圆号 French Horn"],
  [65, "065 · 中音萨克斯 Alto Sax"],
  [66, "066 · 次中音萨克斯 Tenor Sax"],
  [68, "068 · 双簧管 Oboe"],
  [71, "071 · 单簧管 Clarinet"],
  [73, "073 · 长笛 Flute"],
  [80, "080 · 方波主音 Lead Square"],
  [81, "081 · 锯齿主音 Lead Sawtooth"],
  [88, "088 · 梦幻铺底 Pad New Age"],
  [89, "089 · 温暖铺底 Pad Warm"],
  [104, "104 · 西塔琴 Sitar"],
  [107, "107 · 古筝/日本筝 Koto"],
];

function programShortName(program, isDrum) {
  if (isDrum) return "GM 打击乐鼓组 (Ch.10)";
  const found = GM_PROGRAMS.find(([p]) => p === program);
  if (found) return found[1].replace(/^\d+\s*·\s*/, "");
  return `GM Program #${program}`;
}

class ScoreEditorApp {
  constructor() {
    this.token = new URLSearchParams(window.location.search).get("token") || "";
    this.bridge = null;
    this.doc = null;
    this.audioMeta = null;
    this.soundfonts = [];
    this.activeTrackIndex = 0;
    this.isDirty = false;
    this.nextNoteId = 10000;

    // 循环状态
    this.loopEnabled = false;
    this.loopStart = 0;
    this.loopEnd = 0;

    // 历史撤销栈（深拷贝 JSON 快照，最多 80 步）
    this.undoStack = [];
    this.redoStack = [];
    this._pendingUndoSnapshot = null;

    this.audioEngine = new MidiAudioEngine();
    this._bindDomRefs();
    this._populateProgramSelect();

    this.roll = new PianoRollRenderer({
      rollCanvas: this.el.rollCanvas,
      laneCanvas: this.el.laneCanvas,
      rollContainer: this.el.rollContainer,
      laneWrap: this.el.laneWrap,
    });

    this._wireCallbacks();
    this._bindControls();
    this._bindKeyboard();
    this._startClockTicker();

    // 暴露给 PySide6 主动调用
    window.__scoreStemEditor = {
      reloadBootstrap: () => this.fetchBootstrap({ preserveSoundFont: true }),
      refreshSoundFonts: () => this.refreshSoundFonts({ autoLoadFirst: true }),
      refreshWorkspaceMidis: () => this.refreshWorkspaceMidis(),
      saveDocument: (targetPath = "") => this.saveDocument(targetPath),
      stopPlayback: () => this.stopPlayback(),
      getDirtyState: () => this.isDirty,
    };

    this._initQtBridge().finally(() => {
      this.fetchBootstrap({ preserveSoundFont: false });
    });
  }

  _bindDomRefs() {
    const q = (id) => document.getElementById(id);
    this.el = {
      selectWorkspaceMidi: q("select-workspace-midi"),
      btnOpenMidi: q("btn-open-midi"),
      btnSave: q("btn-save"),
      btnSaveAs: q("btn-save-as"),
      btnReveal: q("btn-reveal"),
      fileTitle: q("file-title"),
      dirtyDot: q("dirty-dot"),

      btnRewind: q("btn-rewind"),
      btnPlay: q("btn-play"),
      btnLoop: q("btn-loop"),
      clockBar: q("clock-bar"),
      clockTime: q("clock-time"),
      inputBpm: q("input-bpm"),
      selectRate: q("select-rate"),

      sfDot: q("sf-status-dot"),
      selectSf: q("select-soundfont"),
      btnDownloadSf: q("btn-download-sf"),

      selectSnap: q("select-snap"),
      btnQuantize: q("btn-quantize"),
      btnDeleteSel: q("btn-delete-sel"),
      btnUndo: q("btn-undo"),
      btnRedo: q("btn-redo"),
      btnToggleGhost: q("btn-toggle-ghost"),
      btnToggleWave: q("btn-toggle-wave"),
      btnToggleMetro: q("btn-toggle-metro"),

      btnLinkAudio: q("btn-link-audio"),
      audioName: q("audio-name"),
      sliderMidiVol: q("slider-midi-vol"),
      sliderAudioVol: q("slider-audio-vol"),
      btnMoreMenu: q("btn-more-menu"),
      morePopover: q("more-popover"),

      btnAddTrack: q("btn-add-track"),
      trackList: q("track-list"),
      selectProgram: q("select-program"),
      chkIsDrum: q("chk-is-drum"),

      rollContainer: q("roll-container"),
      rollCanvas: q("roll-canvas"),
      emptyOverlay: q("empty-overlay"),
      lanePanel: q("lane-panel"),
      laneWrap: q("lane-canvas-wrap"),
      laneCanvas: q("lane-canvas"),
      laneHint: q("lane-hint"),
      btnCollapseLane: q("btn-collapse-lane"),

      statusMsg: q("status-message"),
      statusSel: q("status-selection"),
      statusCounts: q("status-counts"),
      statusZoom: q("status-zoom"),
      toast: q("toast"),
    };
  }

  _populateProgramSelect() {
    const frag = document.createDocumentFragment();
    const known = new Set();
    for (const [prog, label] of GM_PROGRAMS) {
      known.add(prog);
      const opt = document.createElement("option");
      opt.value = String(prog);
      opt.textContent = label;
      frag.appendChild(opt);
    }
    for (let p = 0; p < 128; p++) {
      if (known.has(p)) continue;
      const opt = document.createElement("option");
      opt.value = String(p);
      opt.textContent = `${String(p).padStart(3, "0")} · GM Instrument #${p}`;
      frag.appendChild(opt);
    }
    this.el.selectProgram.appendChild(frag);
  }

  _initQtBridge() {
    return new Promise((resolve) => {
      if (typeof window.QWebChannel === "function" && window.qt && window.qt.webChannelTransport) {
        try {
          new window.QWebChannel(window.qt.webChannelTransport, (channel) => {
            this.bridge = channel.objects.midiBridge || null;
            resolve();
          });
          return;
        } catch (_err) {
          // 降级为纯浏览器模式
        }
      }
      resolve();
    });
  }

  _wireCallbacks() {
    this.audioEngine.bindCallbacks({
      getDocument: () => this.doc,
      onPlaybackStop: () => this._syncPlayButton(false),
      onStatusChange: (state, label) => {
        this.el.sfDot.className = `sf-dot ${state}`;
        this.el.sfDot.title = label;
        this.setStatus(`音源状态：${label}`);
      },
    });

    this.roll.setCallbacks({
      getDocument: () => this.doc,
      getActiveTrackIndex: () => this.activeTrackIndex,
      getPlayheadTime: () => this.audioEngine.getPlayheadTime(),
      isPlaying: () => this.audioEngine.isPlaying,
      getLoopState: () => ({
        enabled: this.loopEnabled,
        start: this.loopStart,
        end: this.loopEnd,
      }),
      getWaveformPeaks: () => ({
        peaks: this.audioEngine.refWaveformPeaks,
        duration: this.audioEngine.refWaveformDuration,
      }),
      onSeek: (t) => {
        this.audioEngine.seek(t);
        this._updateClockUi();
      },
      onLoopChange: (enabled, start, end) => {
        this.loopEnabled = enabled;
        this.loopStart = start;
        this.loopEnd = end;
        this.audioEngine.setLoop(enabled, start, end);
        this.el.btnLoop.classList.toggle("active", enabled);
        this.roll.requestRender();
      },
      onSelectionChange: (selSet) => {
        this.el.statusSel.textContent = `已选 ${selSet.size} 音符`;
      },
      onMutateStart: () => {
        this._pendingUndoSnapshot = this._captureSnapshot();
      },
      onMutateEnd: () => {
        if (this._pendingUndoSnapshot) {
          this._commitSnapshot(this._pendingUndoSnapshot);
          this._pendingUndoSnapshot = null;
        }
        this._recalcDuration();
        this._markDirty(true);
        this._renderTrackList();
        this._updateCountsUi();
      },
      onAudition: (pitch, velocity) => {
        const tr = this._activeTrack();
        this.audioEngine.auditionNote(pitch, velocity, tr ? tr.program : 0, Boolean(tr?.is_drum));
      },
      onZoomChange: (pct) => {
        this.el.statusZoom.textContent = `缩放 ${pct}%`;
      },
      onCreateNote: (noteSpec, opts = {}) => {
        const tr = this._activeTrack();
        if (!tr) return null;
        if (!opts.silentHistory) this._pushUndoSnapshot();
        const note = {
          id: this.nextNoteId++,
          pitch: Math.max(0, Math.min(127, Math.round(noteSpec.pitch))),
          start: Math.max(0, Number(noteSpec.start) || 0),
          end: Math.max(0.03, Number(noteSpec.end) || 0.25),
          velocity: Math.max(1, Math.min(127, Math.round(noteSpec.velocity || 92))),
        };
        tr.notes.push(note);
        tr.notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
        if (!opts.silentHistory) {
          this._recalcDuration();
          this._markDirty(true);
          this._renderTrackList();
          this._updateCountsUi();
        }
        return note;
      },
      onDeleteNotes: (ids, opts = {}) => {
        const tr = this._activeTrack();
        if (!tr || !ids || ids.length === 0) return;
        const drop = new Set(ids);
        const before = tr.notes.length;
        if (!opts.silentHistory) this._pushUndoSnapshot();
        tr.notes = tr.notes.filter((n) => !drop.has(n.id));
        if (tr.notes.length !== before && !opts.silentHistory) {
          this._markDirty(true);
          this._renderTrackList();
          this._updateCountsUi();
        }
      },
    });
  }

  _bindControls() {
    window.addEventListener("resize", () => this.roll.resize());
    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => this.roll.resize());
      ro.observe(this.el.rollContainer);
      ro.observe(this.el.laneWrap);
    }

    this.el.selectWorkspaceMidi.addEventListener("change", async () => {
      const targetPath = this.el.selectWorkspaceMidi.value;
      if (!targetPath || targetPath === this.doc?.file_path) return;
      if (this.isDirty && !window.confirm("当前乐谱有未保存改动，确定放弃并切换另一份成谱吗？")) {
        this.el.selectWorkspaceMidi.value = this.doc?.file_path || "";
        return;
      }
      try {
        const resp = await fetch(`/api/open_workspace_midi?token=${encodeURIComponent(this.token)}`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Editor-Token": this.token },
          body: JSON.stringify({ path: targetPath }),
        });
        const res = await resp.json();
        if (!resp.ok || !res.ok) throw new Error(res.error || `HTTP ${resp.status}`);
        await this._applyBootstrapData(res.bootstrap, { preserveSoundFont: true });
      } catch (err) {
        this.showToast(`切换成谱失败：${err.message}`);
      }
    });

    this.el.btnMoreMenu.addEventListener("click", (e) => {
      e.stopPropagation();
      this.el.morePopover.classList.toggle("hidden");
    });

    document.addEventListener("click", (e) => {
      if (!this.el.morePopover.classList.contains("hidden")) {
        if (!this.el.morePopover.contains(e.target) && e.target !== this.el.btnMoreMenu) {
          this.el.morePopover.classList.add("hidden");
        }
      }
    });

    this.el.btnOpenMidi.addEventListener("click", () => {
      if (this.bridge) this.bridge.requestOpenMidiDialog();
      else this.showToast("请在桌面程序窗口内点击“打开”");
    });

    this.el.btnSave.addEventListener("click", () => this.saveDocument(""));
    this.el.btnSaveAs.addEventListener("click", () => {
      this.el.morePopover.classList.add("hidden");
      if (this.bridge) this.bridge.requestSaveAsDialog();
      else this.saveDocument("");
    });

    this.el.btnReveal.addEventListener("click", () => {
      this.el.morePopover.classList.add("hidden");
      if (this.bridge) this.bridge.requestRevealCurrentFile();
    });

    this.el.btnLinkAudio.addEventListener("click", () => {
      this.el.morePopover.classList.add("hidden");
      if (this.bridge) this.bridge.requestOpenAudioDialog();
      else this.showToast("请在桌面程序窗口内关联参考音频");
    });

    this.el.btnDownloadSf.addEventListener("click", () => {
      if (this.bridge && typeof this.bridge.requestQuickDownloadSoundFont === "function" && this.soundfonts.length === 0) {
        this.bridge.requestQuickDownloadSoundFont();
        this.showToast("已开始后台下载专业音源 MuseScore General (38 MB)…");
      } else if (this.bridge) {
        this.bridge.requestOpenSoundFontDownloader();
      } else {
        this.showToast("请在桌面端前往「引擎与音源」获取专业音源");
      }
    });

    this.el.btnRewind.addEventListener("click", () => {
      this.audioEngine.seek(this.loopEnabled ? this.loopStart : 0);
      this.roll.scrollX = Math.max(0, this.audioEngine.getPlayheadTime() - 0.3);
      this._updateClockUi();
      this.roll.requestRender();
    });

    this.el.btnPlay.addEventListener("click", () => this.togglePlay());

    this.el.btnLoop.addEventListener("click", () => {
      if (!this.loopEnabled && this.loopEnd <= this.loopStart + 0.05) {
        // 尚未画定区间时，默认设置当前位置起 4 小节循环
        const bpm = this.doc?.tempo_grid?.bpm || 120;
        const bpb = this.doc?.tempo_grid?.beats_per_bar || 4;
        const barSec = (60 / bpm) * bpb;
        const cur = this.audioEngine.getPlayheadTime();
        this.loopStart = Math.floor(cur / barSec) * barSec;
        this.loopEnd = this.loopStart + barSec * 4;
      }
      this.loopEnabled = !this.loopEnabled;
      this.audioEngine.setLoop(this.loopEnabled, this.loopStart, this.loopEnd);
      this.el.btnLoop.classList.toggle("active", this.loopEnabled);
      this.roll.requestRender();
    });

    this.el.inputBpm.addEventListener("change", () => {
      if (!this.doc) return;
      const val = Math.max(20, Math.min(300, Number(this.el.inputBpm.value) || 120));
      this.el.inputBpm.value = String(val);
      this._pushUndoSnapshot();
      this.doc.tempo_grid.bpm = val;
      this.doc.tempo_grid.steady = true;
      this.doc.tempo_grid.tempo_changes = [[0.0, val]];
      this._markDirty(true);
      this.roll.requestRender();
    });

    this.el.selectRate.addEventListener("change", () => {
      this.audioEngine.setPlaybackRate(Number(this.el.selectRate.value) || 1.0);
    });

    this.el.selectSf.addEventListener("change", async () => {
      const chosenId = this.el.selectSf.value;
      const sf = this.soundfonts.find((item) => item.id === chosenId) || null;
      await this.audioEngine.loadSoundFont(sf);
    });

    // 编辑工具切换
    document.querySelectorAll("[data-tool]").forEach((btn) => {
      btn.addEventListener("click", () => this.setTool(btn.dataset.tool));
    });

    // 吸附精度
    this.el.selectSnap.addEventListener("change", () => {
      const v = this.el.selectSnap.value;
      const map = { "0": 0, "0.25": 1.0, "0.5": 0.5, "0.25_16": 0.25, "0.125": 0.125 };
      this.roll.snapBeats = map[v] ?? 0.25;
      this.roll.requestRender();
    });

    this.el.btnQuantize.addEventListener("click", () => this.quantizeSelection());
    this.el.btnDeleteSel.addEventListener("click", () => this.deleteSelection());
    this.el.btnUndo.addEventListener("click", () => this.undo());
    this.el.btnRedo.addEventListener("click", () => this.redo());

    this.el.btnToggleGhost.addEventListener("click", () => {
      this.roll.showGhost = !this.roll.showGhost;
      this.el.btnToggleGhost.classList.toggle("active", this.roll.showGhost);
      this.roll.requestRender();
    });

    this.el.btnToggleWave.addEventListener("click", () => {
      this.roll.showWaveform = !this.roll.showWaveform;
      this.el.btnToggleWave.classList.toggle("active", this.roll.showWaveform);
      this.roll.requestRender();
    });

    this.el.btnToggleMetro.addEventListener("click", () => {
      const next = !this.audioEngine.metronomeEnabled;
      this.audioEngine.setMixer({ metronomeEnabled: next });
      this.el.btnToggleMetro.classList.toggle("active", next);
    });

    // A/B 混音快捷切换与推子
    document.querySelectorAll("[data-ab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-ab]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.audioEngine.setMixer({ abMode: btn.dataset.ab });
      });
    });

    this.el.sliderMidiVol.addEventListener("input", () => {
      this.audioEngine.setMixer({ midiVolume: Number(this.el.sliderMidiVol.value) / 100 });
    });

    this.el.sliderAudioVol.addEventListener("input", () => {
      this.audioEngine.setMixer({ audioVolume: Number(this.el.sliderAudioVol.value) / 100 });
    });

    // 轨道与乐器属性
    this.el.btnAddTrack.addEventListener("click", () => this.addNewTrack());

    this.el.selectProgram.addEventListener("change", () => {
      const tr = this._activeTrack();
      if (!tr) return;
      this._pushUndoSnapshot();
      tr.program = Number(this.el.selectProgram.value) || 0;
      this._markDirty(true);
      this._renderTrackList();
      this.audioEngine.auditionNote(60, 96, tr.program, tr.is_drum);
    });

    this.el.chkIsDrum.addEventListener("change", () => {
      const tr = this._activeTrack();
      if (!tr) return;
      this._pushUndoSnapshot();
      tr.is_drum = this.el.chkIsDrum.checked;
      this.el.selectProgram.disabled = tr.is_drum;
      this._markDirty(true);
      this._renderTrackList();
      this.roll.requestRender();
    });

    // 底部泳道切换与折叠
    document.querySelectorAll("[data-lane]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-lane]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.roll.laneMode = btn.dataset.lane;
        this.el.laneHint.textContent =
          this.roll.laneMode === "velocity"
            ? "在柱状区点击或划动即可精细调节音符力度（有选中时仅调节选中音符）"
            : "展示当前轨 CC64 延音踏板包络（踩下 >= 64）";
        this.roll.requestRender();
      });
    });

    this.el.btnCollapseLane.addEventListener("click", () => {
      this.roll.laneCollapsed = !this.roll.laneCollapsed;
      this.el.lanePanel.classList.toggle("collapsed", this.roll.laneCollapsed);
      this.el.btnCollapseLane.textContent = this.roll.laneCollapsed ? "展开泳道" : "收起泳道";
      requestAnimationFrame(() => this.roll.resize());
    });
  }

  _bindKeyboard() {
    window.addEventListener("keydown", (e) => {
      const tag = (e.target?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;

      const ctrl = e.ctrlKey || e.metaKey;

      if (e.code === "Space") {
        e.preventDefault();
        this.togglePlay();
        return;
      }
      if (e.code === "Home") {
        e.preventDefault();
        this.audioEngine.seek(0);
        this.roll.scrollX = 0;
        this._updateClockUi();
        this.roll.requestRender();
        return;
      }
      if (ctrl && e.key.toLowerCase() === "s") {
        e.preventDefault();
        this.saveDocument("");
        return;
      }
      if (ctrl && e.key.toLowerCase() === "z" && !e.shiftKey) {
        e.preventDefault();
        this.undo();
        return;
      }
      if ((ctrl && e.key.toLowerCase() === "y") || (ctrl && e.shiftKey && e.key.toLowerCase() === "z")) {
        e.preventDefault();
        this.redo();
        return;
      }
      if (ctrl && e.key.toLowerCase() === "a") {
        e.preventDefault();
        const tr = this._activeTrack();
        if (tr) {
          this.roll.selectedIds = new Set(tr.notes.map((n) => n.id));
          this.el.statusSel.textContent = `已选 ${this.roll.selectedIds.size} 音符`;
          this.roll.requestRender();
        }
        return;
      }
      if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        this.deleteSelection();
        return;
      }
      if (!ctrl && e.key.toLowerCase() === "v") {
        this.setTool("select");
        return;
      }
      if (!ctrl && e.key.toLowerCase() === "b") {
        this.setTool("draw");
        return;
      }
      if (!ctrl && e.key.toLowerCase() === "e") {
        this.setTool("erase");
        return;
      }
      if (!ctrl && e.key.toLowerCase() === "q") {
        this.quantizeSelection();
        return;
      }
      if (e.key === "ArrowUp" || e.key === "ArrowDown") {
        e.preventDefault();
        const step = (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 12 : 1);
        this.transposeSelection(step);
        return;
      }
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const bpm = this.doc?.tempo_grid?.bpm || 120;
        const unit = (60 / bpm) * (this.roll.snapBeats > 0 ? this.roll.snapBeats : 0.25);
        this.nudgeSelectionTime((e.key === "ArrowRight" ? 1 : -1) * unit);
      }
    });
  }

  setTool(toolName) {
    this.roll.tool = toolName;
    document.querySelectorAll("[data-tool]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tool === toolName);
    });
  }

  _activeTrack() {
    if (!this.doc || !Array.isArray(this.doc.tracks)) return null;
    return this.doc.tracks[this.activeTrackIndex] || this.doc.tracks[0] || null;
  }

  async fetchBootstrap({ preserveSoundFont = true } = {}) {
    try {
      const resp = await fetch(`/api/bootstrap?token=${encodeURIComponent(this.token)}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      await this._applyBootstrapData(data, { preserveSoundFont });
    } catch (err) {
      console.error("[ScoreEditor] bootstrap 失败:", err);
      this.showToast(`载入校谱数据失败：${err.message}`);
    }
  }

  async _applyBootstrapData(data, { preserveSoundFont = true } = {}) {
    this.stopPlayback();
    this.doc = data.document;
    this.audioMeta = data.audio;
    this.activeTrackIndex = 0;
    this.undoStack = [];
    this.redoStack = [];
    this.roll.selectedIds.clear();
    this._markDirty(false);
    this._syncNextNoteId();

    this.el.fileTitle.textContent = this.doc.file_name || "新建乐谱";
    this.el.inputBpm.value = String(this.doc.tempo_grid?.bpm || 120);
    this.el.btnReveal.disabled = !this.doc.file_path;
    this._renderWorkspaceMidiSelect(data.workspace_midis || []);

    if (this.audioMeta && this.audioMeta.url) {
      this.el.audioName.textContent = `♪ ${this.audioMeta.name}`;
      this.el.audioName.title = this.audioMeta.path;
      this.setStatus(`正在解码参考原声：${this.audioMeta.name}…`);
      const ok = await this.audioEngine.loadReferenceAudio(this.audioMeta.url);
      if (ok) {
        this.setStatus(`已同步参考原声：${this.audioMeta.name}`);
      } else {
        this.setStatus(`参考音频格式暂不支持浏览器直解：${this.audioMeta.name}`);
      }
    } else {
      this.el.audioName.textContent = "未关联原声";
      this.el.audioName.title = "点击「更多 → 关联参考原声」或直接拖入音频";
      await this.audioEngine.loadReferenceAudio(null);
    }

    await this._applySoundFontsList(data.soundfonts || [], {
      autoLoadFirst: !preserveSoundFont || !this.audioEngine.sfLoaded,
    });

    this._renderTrackList();
    this._syncTrackInspector();
    this._updateCountsUi();
    this._updateUndoRedoButtons();
    this.roll.scrollX = 0;
    this.roll.centerOnTrack(this._activeTrack());
    this.roll.requestRender();
  }

  async refreshWorkspaceMidis() {
    try {
      const resp = await fetch(`/api/workspace_midis?token=${encodeURIComponent(this.token)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      this._renderWorkspaceMidiSelect(data.workspace_midis || []);
    } catch (_err) {
      // 忽略瞬时异常
    }
  }

  _renderWorkspaceMidiSelect(items) {
    const sel = this.el.selectWorkspaceMidi;
    const curPath = this.doc?.file_path || "";
    sel.innerHTML = "";

    if (!curPath) {
      const blankOpt = document.createElement("option");
      blankOpt.value = "";
      blankOpt.textContent = items.length > 0 ? `选择工作区成谱（共 ${items.length} 份）` : "空白草稿（拖入 .mid 开始）";
      sel.appendChild(blankOpt);
    }

    let matched = false;
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item.path;
      opt.textContent = item.label || item.name;
      if (item.path === curPath) matched = true;
      sel.appendChild(opt);
    }

    if (curPath && !matched) {
      const curOpt = document.createElement("option");
      curOpt.value = curPath;
      curOpt.textContent = this.doc?.file_name || "当前 MIDI";
      sel.insertBefore(curOpt, sel.firstChild);
    }
    sel.value = curPath;
  }

  async refreshSoundFonts({ autoLoadFirst = false } = {}) {
    try {
      const resp = await fetch(`/api/soundfonts?token=${encodeURIComponent(this.token)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      await this._applySoundFontsList(data.soundfonts || [], {
        autoLoadFirst: autoLoadFirst && !this.audioEngine.sfLoaded,
      });
    } catch (_err) {
      // 忽略网络瞬时异常
    }
  }

  async _applySoundFontsList(list, { autoLoadFirst = false } = {}) {
    this.soundfonts = Array.isArray(list) ? list : [];
    const sel = this.el.selectSf;
    const prevVal = this.audioEngine.activeSoundFontId || sel.value;
    sel.innerHTML = "";

    const fallbackOpt = document.createElement("option");
    fallbackOpt.value = "";
    fallbackOpt.textContent =
      this.soundfonts.length > 0 ? "内置基础合成（零内存）" : "内置基础合成（建议下载专业音源）";
    sel.appendChild(fallbackOpt);

    for (const sf of this.soundfonts) {
      const opt = document.createElement("option");
      opt.value = sf.id;
      opt.textContent = `${sf.label} (${sf.size_mb} MB)`;
      sel.appendChild(opt);
    }

    this.el.btnDownloadSf.textContent = this.soundfonts.length > 0 ? "更多音源" : "下专业音源 (38M)";
    this.el.btnDownloadSf.classList.toggle("btn-brass", this.soundfonts.length === 0);
    this.el.btnDownloadSf.classList.toggle("btn-ghost", this.soundfonts.length > 0);

    if (prevVal && this.soundfonts.some((s) => s.id === prevVal)) {
      sel.value = prevVal;
    } else if (autoLoadFirst && this.soundfonts.length > 0) {
      const best = this.soundfonts[0];
      sel.value = best.id;
      await this.audioEngine.loadSoundFont(best);
    } else if (!this.audioEngine.sfLoaded) {
      sel.value = "";
      this.el.sfDot.className = "sf-dot fallback";
    }
  }

  _syncNextNoteId() {
    let maxId = 0;
    for (const tr of this.doc?.tracks || []) {
      for (const n of tr.notes || []) {
        if (n.id > maxId) maxId = n.id;
      }
    }
    this.nextNoteId = maxId + 1;
  }

  _renderTrackList() {
    const container = this.el.trackList;
    container.innerHTML = "";
    const tracks = this.doc?.tracks || [];

    tracks.forEach((tr, idx) => {
      const item = document.createElement("div");
      item.className = `track-item ${idx === this.activeTrackIndex ? "active" : ""}`;
      const pal = TRACK_COLORS[idx % TRACK_COLORS.length];

      item.innerHTML = `
        <div class="track-top">
          <span class="track-swatch" style="background:${pal.fill}"></span>
          <span class="track-name" title="${escapeHtml(tr.name)}">${escapeHtml(tr.name)}</span>
          <span class="track-count">${tr.notes.length}</span>
        </div>
        <div class="track-bottom">
          <span class="track-prog">${escapeHtml(programShortName(tr.program, tr.is_drum))}</span>
          <div class="track-ms">
            <button class="ms-btn ${tr.muted ? "muted" : ""}" data-act="mute" title="静音此轨">M</button>
            <button class="ms-btn ${tr.solo ? "solo" : ""}" data-act="solo" title="独奏此轨">S</button>
          </div>
        </div>
      `;

      item.addEventListener("click", (ev) => {
        const act = ev.target?.dataset?.act;
        if (act === "mute") {
          ev.stopPropagation();
          tr.muted = !tr.muted;
          if (tr.muted) tr.solo = false;
          this._renderTrackList();
          this.roll.requestRender();
          return;
        }
        if (act === "solo") {
          ev.stopPropagation();
          tr.solo = !tr.solo;
          if (tr.solo) tr.muted = false;
          this._renderTrackList();
          this.roll.requestRender();
          return;
        }
        this.activeTrackIndex = idx;
        this.roll.selectedIds.clear();
        this.el.statusSel.textContent = "已选 0 音符";
        this._renderTrackList();
        this._syncTrackInspector();
        this.roll.centerOnTrack(tr);
      });

      container.appendChild(item);
    });
  }

  _syncTrackInspector() {
    const tr = this._activeTrack();
    if (!tr) return;
    this.el.selectProgram.value = String(tr.program || 0);
    this.el.chkIsDrum.checked = Boolean(tr.is_drum);
    this.el.selectProgram.disabled = Boolean(tr.is_drum);
  }

  addNewTrack() {
    if (!this.doc) return;
    this._pushUndoSnapshot();
    const idx = this.doc.tracks.length;
    this.doc.tracks.push({
      id: `track-${idx}-${Date.now()}`,
      name: `新乐器轨 ${idx + 1}`,
      program: 0,
      is_drum: false,
      muted: false,
      solo: false,
      role: "other",
      notes: [],
      control_changes: [],
    });
    this.activeTrackIndex = idx;
    this._markDirty(true);
    this._renderTrackList();
    this._syncTrackInspector();
    this._updateCountsUi();
    this.roll.requestRender();
  }

  async togglePlay() {
    if (this.audioEngine.isPlaying) {
      this.audioEngine.pause();
      this._syncPlayButton(false);
    } else {
      await this.audioEngine.play();
      this._syncPlayButton(true);
    }
  }

  stopPlayback() {
    this.audioEngine.pause();
    this._syncPlayButton(false);
  }

  _syncPlayButton(playing) {
    this.el.btnPlay.classList.toggle("playing", playing);
    this.el.btnPlay.textContent = playing ? "⏸ 暂停" : "▶ 试听";
  }

  deleteSelection() {
    const tr = this._activeTrack();
    if (!tr || this.roll.selectedIds.size === 0) return;
    const ids = Array.from(this.roll.selectedIds);
    this._pushUndoSnapshot();
    const drop = new Set(ids);
    tr.notes = tr.notes.filter((n) => !drop.has(n.id));
    this.roll.selectedIds.clear();
    this.el.statusSel.textContent = "已选 0 音符";
    this._markDirty(true);
    this._renderTrackList();
    this._updateCountsUi();
    this.roll.requestRender();
  }

  transposeSelection(semitones) {
    const tr = this._activeTrack();
    if (!tr || this.roll.selectedIds.size === 0) return;
    this._pushUndoSnapshot();
    let sampleNote = null;
    for (const n of tr.notes) {
      if (this.roll.selectedIds.has(n.id)) {
        n.pitch = Math.max(0, Math.min(127, n.pitch + semitones));
        if (!sampleNote) sampleNote = n;
      }
    }
    if (sampleNote) {
      this.audioEngine.auditionNote(sampleNote.pitch, sampleNote.velocity, tr.program, tr.is_drum);
    }
    this._markDirty(true);
    this.roll.requestRender();
  }

  nudgeSelectionTime(deltaSec) {
    const tr = this._activeTrack();
    if (!tr || this.roll.selectedIds.size === 0) return;
    this._pushUndoSnapshot();
    for (const n of tr.notes) {
      if (this.roll.selectedIds.has(n.id)) {
        const dur = n.end - n.start;
        n.start = Math.max(0, Math.round((n.start + deltaSec) * 10000) / 10000);
        n.end = Math.round((n.start + dur) * 10000) / 10000;
      }
    }
    tr.notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
    this._recalcDuration();
    this._markDirty(true);
    this.roll.requestRender();
  }

  quantizeSelection() {
    const tr = this._activeTrack();
    if (!tr) return;
    if (this.roll.snapBeats <= 0) {
      this.showToast("当前为自由吸附，请先选择 1/4 ~ 1/32 拍网格再量化");
      return;
    }
    const targetNotes =
      this.roll.selectedIds.size > 0
        ? tr.notes.filter((n) => this.roll.selectedIds.has(n.id))
        : tr.notes;
    if (targetNotes.length === 0) return;

    this._pushUndoSnapshot();
    for (const n of targetNotes) {
      const dur = Math.max(0.03, n.end - n.start);
      n.start = Math.round(this.roll.snapTime(n.start) * 10000) / 10000;
      n.end = Math.round((n.start + dur) * 10000) / 10000;
    }
    tr.notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
    this._markDirty(true);
    this.roll.requestRender();
    this.showToast(`已量化对齐 ${targetNotes.length} 个音符起点`);
  }

  // ================= Undo / Redo 历史栈 =================
  _captureSnapshot() {
    return JSON.stringify({
      tempo_grid: this.doc.tempo_grid,
      tracks: this.doc.tracks,
      activeTrackIndex: this.activeTrackIndex,
    });
  }

  _pushUndoSnapshot() {
    if (!this.doc) return;
    this._commitSnapshot(this._captureSnapshot());
  }

  _commitSnapshot(snapStr) {
    this.undoStack.push(snapStr);
    if (this.undoStack.length > 80) this.undoStack.shift();
    this.redoStack = [];
    this._updateUndoRedoButtons();
  }

  undo() {
    if (this.undoStack.length === 0 || !this.doc) return;
    this.redoStack.push(this._captureSnapshot());
    const prev = JSON.parse(this.undoStack.pop());
    this.doc.tempo_grid = prev.tempo_grid;
    this.doc.tracks = prev.tracks;
    this.activeTrackIndex = Math.min(prev.activeTrackIndex || 0, Math.max(0, this.doc.tracks.length - 1));
    this.el.inputBpm.value = String(this.doc.tempo_grid?.bpm || 120);
    this.roll.selectedIds.clear();
    this._markDirty(true);
    this._renderTrackList();
    this._syncTrackInspector();
    this._updateCountsUi();
    this._updateUndoRedoButtons();
    this.roll.requestRender();
  }

  redo() {
    if (this.redoStack.length === 0 || !this.doc) return;
    this.undoStack.push(this._captureSnapshot());
    const next = JSON.parse(this.redoStack.pop());
    this.doc.tempo_grid = next.tempo_grid;
    this.doc.tracks = next.tracks;
    this.activeTrackIndex = Math.min(next.activeTrackIndex || 0, Math.max(0, this.doc.tracks.length - 1));
    this.el.inputBpm.value = String(this.doc.tempo_grid?.bpm || 120);
    this.roll.selectedIds.clear();
    this._markDirty(true);
    this._renderTrackList();
    this._syncTrackInspector();
    this._updateCountsUi();
    this._updateUndoRedoButtons();
    this.roll.requestRender();
  }

  _updateUndoRedoButtons() {
    this.el.btnUndo.disabled = this.undoStack.length === 0;
    this.el.btnRedo.disabled = this.redoStack.length === 0;
  }

  _recalcDuration() {
    if (!this.doc) return;
    let maxT = 8.0;
    for (const tr of this.doc.tracks || []) {
      for (const n of tr.notes || []) {
        if (n.end + 2.0 > maxT) maxT = n.end + 2.0;
      }
    }
    this.doc.duration = Math.round(maxT * 1000) / 1000;
  }

  _markDirty(dirty) {
    this.isDirty = Boolean(dirty);
    this.el.dirtyDot.classList.toggle("hidden", !this.isDirty);
    if (this.bridge && typeof this.bridge.setDirtyState === "function") {
      this.bridge.setDirtyState(this.isDirty);
    }
  }

  _updateCountsUi() {
    const tracks = this.doc?.tracks || [];
    const totalNotes = tracks.reduce((acc, t) => acc + (t.notes?.length || 0), 0);
    this.el.statusCounts.textContent = `${tracks.length} 轨 · ${totalNotes} 音符`;
    const isEmptyBlank = !this.doc?.file_path && totalNotes === 0;
    this.el.emptyOverlay.classList.toggle("hidden", !isEmptyBlank);
  }

  async saveDocument(targetPath = "") {
    if (!this.doc) return false;
    if (!targetPath && !this.doc.file_path) {
      if (this.bridge) {
        this.bridge.requestSaveAsDialog();
        return false;
      }
      this.showToast("尚未指定保存路径");
      return false;
    }

    try {
      const resp = await fetch(`/api/save?token=${encodeURIComponent(this.token)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Editor-Token": this.token },
        body: JSON.stringify({
          document: this.doc,
          target_path: targetPath || null,
        }),
      });
      const res = await resp.json();
      if (!resp.ok || !res.ok) {
        throw new Error(res.error || `HTTP ${resp.status}`);
      }
      this.doc.file_path = res.file_path;
      this.doc.file_name = res.file_name;
      this.el.fileTitle.textContent = res.file_name;
      this.el.fileTitle.title = res.file_path;
      this.el.btnReveal.disabled = false;
      this._markDirty(false);
      this.setStatus(`已保存至 ${res.file_name} (${res.saved_at})`);
      this.showToast(`✓ 已保存 ${res.file_name}`);
      return true;
    } catch (err) {
      this.showToast(`保存失败：${err.message}`);
      return false;
    }
  }

  _startClockTicker() {
    setInterval(() => this._updateClockUi(), 60);
  }

  _updateClockUi() {
    const t = this.audioEngine.getPlayheadTime();
    const bpm = this.doc?.tempo_grid?.bpm || 120;
    const bpb = this.doc?.tempo_grid?.beats_per_bar || 4;
    const totalBeats = t / (60 / bpm);
    const bar = Math.floor(totalBeats / bpb) + 1;
    const beat = Math.floor(totalBeats % bpb) + 1;
    const mins = Math.floor(t / 60);
    const secs = (t % 60).toFixed(1).padStart(4, "0");
    this.el.clockBar.textContent = `${String(bar).padStart(3, "0")}.${beat}`;
    this.el.clockTime.textContent = `${String(mins).padStart(2, "0")}:${secs}`;
  }

  setStatus(text) {
    this.el.statusMsg.textContent = text;
  }

  showToast(text) {
    const el = this.el.toast;
    el.textContent = text;
    el.classList.remove("hidden");
    requestAnimationFrame(() => el.classList.add("visible"));
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => {
      el.classList.remove("visible");
      setTimeout(() => el.classList.add("hidden"), 200);
    }, 2400);
  }
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

window.addEventListener("DOMContentLoaded", () => {
  new ScoreEditorApp();
});
