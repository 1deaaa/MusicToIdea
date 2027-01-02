import { buildTracks, ScorePreview } from "./score_preview.js";
import { Mixer } from "./mixer.js";
import { timeline } from "./meter.js";
import { bindReview } from "./review.js";
import { expression } from "./automation.js";
import { bindGlide } from "./glide.js";
import { showPhrase } from "./phrase_preview.js";
import { hydrateIcons, iconHtml, setIconButton } from "./icons.js";
/**
 * Music2Idea · 校谱试听台主控逻辑与 PySide6 QWebChannel / m2i 双向桥接
 */

import { editedTracks, movedTracks, rebuiltAgentIds } from "./note_edits.js";
import { MidiAudioEngine } from "./audio_engine.js";
import { PianoRollRenderer, TRACK_COLORS } from "./piano_roll.js";

// 按音乐人直觉分组的 GM 乐器目录（支持中文搜索、点击试听与实时切换）
const INSTRUMENT_CATEGORIES = [
  { id: "all", label: "全部" },
  { id: "piano", label: "钢琴键盘" },
  { id: "guitar", label: "吉他" },
  { id: "bass", label: "贝斯" },
  { id: "strings", label: "弦乐" },
  { id: "vocal", label: "人声" },
  { id: "wind", label: "管乐" },
  { id: "synth", label: "合成器" },
  { id: "drums", label: "鼓组打击乐" },
];

const INSTRUMENT_CATALOG = [
  { program: 0, isDrum: false, cat: "piano", name: "三角钢琴", en: "Acoustic Grand Piano" },
  { program: 1, isDrum: false, cat: "piano", name: "明亮钢琴", en: "Bright Acoustic Piano" },
  { program: 2, isDrum: false, cat: "piano", name: "电三角钢琴", en: "Electric Grand Piano" },
  { program: 4, isDrum: false, cat: "piano", name: "经典电钢 Rhodes", en: "Electric Piano 1" },
  { program: 5, isDrum: false, cat: "piano", name: "合唱电钢", en: "Electric Piano 2" },
  { program: 6, isDrum: false, cat: "piano", name: "羽管键琴", en: "Harpsichord" },
  { program: 8, isDrum: false, cat: "piano", name: "钢片琴", en: "Celesta" },
  { program: 9, isDrum: false, cat: "piano", name: "钟琴", en: "Glockenspiel" },
  { program: 11, isDrum: false, cat: "piano", name: "颤音琴", en: "Vibraphone" },
  { program: 12, isDrum: false, cat: "piano", name: "马林巴", en: "Marimba" },
  { program: 14, isDrum: false, cat: "piano", name: "管钟", en: "Tubular Bells" },
  { program: 16, isDrum: false, cat: "piano", name: "爵士风琴", en: "Drawbar Organ" },
  { program: 19, isDrum: false, cat: "piano", name: "教堂管风琴", en: "Church Organ" },
  { program: 24, isDrum: false, cat: "guitar", name: "古典尼龙吉他", en: "Nylon Guitar" },
  { program: 25, isDrum: false, cat: "guitar", name: "民谣钢弦吉他", en: "Steel Guitar" },
  { program: 26, isDrum: false, cat: "guitar", name: "爵士电吉他", en: "Jazz Electric Guitar" },
  { program: 27, isDrum: false, cat: "guitar", name: "清音电吉他", en: "Clean Electric Guitar" },
  { program: 28, isDrum: false, cat: "guitar", name: "闷音吉他", en: "Muted Guitar" },
  { program: 29, isDrum: false, cat: "guitar", name: "过载电吉他", en: "Overdriven Guitar" },
  { program: 30, isDrum: false, cat: "guitar", name: "失真电吉他", en: "Distortion Guitar" },
  { program: 32, isDrum: false, cat: "bass", name: "原声低音提琴", en: "Acoustic Bass" },
  { program: 33, isDrum: false, cat: "bass", name: "指弹电贝斯", en: "Finger Electric Bass" },
  { program: 34, isDrum: false, cat: "bass", name: "拨片电贝斯", en: "Pick Electric Bass" },
  { program: 35, isDrum: false, cat: "bass", name: "无品贝斯", en: "Fretless Bass" },
  { program: 38, isDrum: false, cat: "bass", name: "合成贝斯", en: "Synth Bass 1" },
  { program: 40, isDrum: false, cat: "strings", name: "小提琴", en: "Violin" },
  { program: 41, isDrum: false, cat: "strings", name: "中提琴", en: "Viola" },
  { program: 42, isDrum: false, cat: "strings", name: "大提琴", en: "Cello" },
  { program: 43, isDrum: false, cat: "strings", name: "低音提琴", en: "Contrabass" },
  { program: 45, isDrum: false, cat: "strings", name: "弦乐拨奏", en: "Pizzicato Strings" },
  { program: 46, isDrum: false, cat: "strings", name: "交响竖琴", en: "Orchestral Harp" },
  { program: 47, isDrum: false, cat: "drums", name: "定音鼓", en: "Timpani" },
  { program: 48, isDrum: false, cat: "strings", name: "弦乐合奏", en: "String Ensemble 1" },
  { program: 49, isDrum: false, cat: "strings", name: "慢弦乐合奏", en: "String Ensemble 2" },
  { program: 50, isDrum: false, cat: "synth", name: "合成弦乐", en: "Synth Strings 1" },
  { program: 52, isDrum: false, cat: "vocal", name: "人声合唱 Aahs", en: "Choir Aahs" },
  { program: 53, isDrum: false, cat: "vocal", name: "人声吟唱 Oohs", en: "Voice Oohs" },
  { program: 54, isDrum: false, cat: "vocal", name: "合成人声", en: "Synth Voice" },
  { program: 55, isDrum: false, cat: "synth", name: "管弦齐奏重音", en: "Orchestra Hit" },
  { program: 56, isDrum: false, cat: "wind", name: "小号", en: "Trumpet" },
  { program: 57, isDrum: false, cat: "wind", name: "长号", en: "Trombone" },
  { program: 58, isDrum: false, cat: "wind", name: "大号", en: "Tuba" },
  { program: 60, isDrum: false, cat: "wind", name: "圆号", en: "French Horn" },
  { program: 61, isDrum: false, cat: "wind", name: "铜管合奏组", en: "Brass Section" },
  { program: 64, isDrum: false, cat: "wind", name: "高音萨克斯", en: "Soprano Sax" },
  { program: 65, isDrum: false, cat: "wind", name: "中音萨克斯", en: "Alto Sax" },
  { program: 66, isDrum: false, cat: "wind", name: "次中音萨克斯", en: "Tenor Sax" },
  { program: 67, isDrum: false, cat: "wind", name: "上低音萨克斯", en: "Baritone Sax" },
  { program: 68, isDrum: false, cat: "wind", name: "双簧管", en: "Oboe" },
  { program: 69, isDrum: false, cat: "wind", name: "英国管", en: "English Horn" },
  { program: 70, isDrum: false, cat: "wind", name: "巴松管（大管）", en: "Bassoon" },
  { program: 71, isDrum: false, cat: "wind", name: "单簧管", en: "Clarinet" },
  { program: 72, isDrum: false, cat: "wind", name: "短笛", en: "Piccolo" },
  { program: 73, isDrum: false, cat: "wind", name: "长笛", en: "Flute" },
  { program: 80, isDrum: false, cat: "synth", name: "方波主音", en: "Lead Square" },
  { program: 81, isDrum: false, cat: "synth", name: "锯齿主音", en: "Lead Sawtooth" },
  { program: 88, isDrum: false, cat: "synth", name: "梦幻铺底 Pad", en: "Pad New Age" },
  { program: 89, isDrum: false, cat: "synth", name: "温暖铺底 Pad", en: "Pad Warm" },
  { program: 107, isDrum: false, cat: "strings", name: "古筝 / Koto", en: "Koto" },
  { program: 0, isDrum: true, cat: "drums", name: "标准鼓组 (Ch.10)", en: "Standard Drum Kit" },
];

// 完整 128 个标准 General MIDI (GM1) 音色中文名称表，彻底消除冰冷的 "GM 音色 #xx" 编号显示
const GM_PROGRAM_ZH = [
  "三角钢琴", "明亮钢琴", "电三角钢琴", "酒吧钢琴", "经典电钢 1", "合唱电钢 2", "羽管键琴", "击弦古钢琴",
  "钢片琴", "钟琴", "八音盒", "颤音琴", "马林巴", "木琴", "管钟", "扬琴",
  "爵士风琴", "打击风琴", "摇滚风琴", "教堂管风琴", "簧风琴", "手风琴", "口琴", "探戈手风琴",
  "古典尼龙吉他", "民谣钢弦吉他", "爵士电吉他", "清音电吉他", "闷音电吉他", "过载电吉他", "失真电吉他", "吉他泛音",
  "原声低音提琴", "指弹电贝斯", "拨片电贝斯", "无品贝斯", "击弦贝斯 1", "击弦贝斯 2", "合成贝斯 1", "合成贝斯 2",
  "小提琴", "中提琴", "大提琴", "低音提琴", "弦乐震音", "弦乐拨奏", "交响竖琴", "定音鼓",
  "弦乐合奏 1", "慢弦乐合奏 2", "合成弦乐 1", "合成弦乐 2", "人声合唱 Aahs", "人声吟唱 Oohs", "合成人声", "管弦齐奏重音",
  "小号", "长号", "大号", "弱音小号", "圆号", "铜管合奏组", "合成铜管 1", "合成铜管 2",
  "高音萨克斯", "中音萨克斯", "次中音萨克斯", "上低音萨克斯", "双簧管", "英国管", "巴松管（大管）", "单簧管",
  "短笛", "长笛", "竖笛", "排箫", "吹瓶", "尺八", "口哨", "陶笛",
  "方波主音", "锯齿主音", "蒸汽风琴主音", "金属主音", "电吉他主音", "人声主音", "五度主音", "贝斯主音",
  "梦幻铺底 Pad", "温暖铺底 Pad", "复音合成 Pad", "合唱铺底 Pad", "弓弦铺底 Pad", "金属铺底 Pad", "光环铺底 Pad", "扫频铺底 Pad",
  "雨声特效", "电影氛围音", "水晶特效", "大气氛围", "明亮特效", "精灵特效", "回声特效", "科幻特效",
  "西塔琴", "班卓琴", "三味线", "古筝 / Koto", "卡林巴琴", "风笛", "民间提琴", "唢呐 / 芦笛",
  "叮当铃", "阿戈戈铃", "钢鼓", "木鱼", "太鼓", "旋律通鼓", "合成鼓", "反向镲",
  "吉他擦弦声", "呼吸声", "海浪声", "鸟鸣声", "电话铃声", "直升机声", "掌声", "枪声",
];

function programShortName(program, isDrum) {
  if (isDrum) return "标准鼓组 (Ch.10)";
  const found = INSTRUMENT_CATALOG.find((item) => !item.isDrum && item.program === program);
  if (found) return found.name;
  const idx = Math.max(0, Math.min(127, Math.round(program || 0)));
  return GM_PROGRAM_ZH[idx] || `GM 音色 #${idx}`;
}

class ScoreEditorApp {
  constructor() {
    this.token = new URLSearchParams(window.location.search).get("token") || "";
    this.bridge = null;
    this.doc = null;
    this.audioMeta = null;
    this.audioBound = false;
    this.soundfonts = [];
    this.activeTrackIndex = 0;
    this.isDirty = false;
    this.isMaximized = false;
    this.sidebarCollapsed = false;
    this.nextNoteId = 10000;

    // 循环状态
    this.loopEnabled = false;
    this.loopStart = 0;
    this.loopEnd = 0;

    // 历史撤销栈（深拷贝 JSON 快照，最多 80 步）
    this.undoStack = [];
    this.redoStack = [];
    this._pendingUndoSnapshot = null;

    // Music2Idea (`m2i`) 实时选区同步与反向指令轮询状态
    this._uiSyncTimer = null;
    this._uiEventSeq = 0;
    this._uiPollTimer = null;

    this.audioEngine = new MidiAudioEngine();
    this._ctxTrackIdx = -1;
    this._instModalMode = "change"; // "add" | "change"
    this._instModalTargetIdx = 0;
    this._instModalCategory = "all";
    this._trackGlowEls = [];
    this._trackGlowLevels = [];
    this._meterRafId = 0;
    this._bindDomRefs();
    hydrateIcons(document);
    this._initInstrumentModal();

    this.roll = new PianoRollRenderer({
      rollCanvas: this.el.rollCanvas,
      laneCanvas: this.el.laneCanvas,
      rollContainer: this.el.rollContainer,
      laneWrap: this.el.laneWrap,
    });

    this.glide = bindGlide(this);
    this._wireCallbacks();
    this._bindControls();
    this.mixer = new Mixer(this, TRACK_COLORS);
    this._bindHorizontalScrollbar();
    this._bindKeyboard();
    this._startClockTicker();
    this._startActivityMeterLoop();
    this._startUiEventPolling();

    // 暴露给 PySide6 主动调用（保留 __scoreStemEditor 别名兼容既有桥接）
    const editorApi = {
      reloadBootstrap: () => this.fetchBootstrap({ preserveSoundFont: true }),
      refreshSoundFonts: () => this.refreshSoundFonts({ autoLoadFirst: true }),
      refreshWorkspaceMidis: () => this.refreshWorkspaceMidis(),
      saveDocument: (targetPath = "") => this.saveDocument(targetPath),
      stopPlayback: () => this.stopPlayback(),
      setMaximizedVisual: (active) => this._syncMaximizeButton(Boolean(active)),
      selectTrackNotes: () => this._selectTrackNotes(),
      getDirtyState: () => this.isDirty,
      getAudioEngine: () => this.audioEngine,
    };
    window.__music2IdeaEditor = editorApi;
    window.__scoreStemEditor = editorApi;

    this._initQtBridge().finally(() => {
      this.fetchBootstrap({ preserveSoundFont: false });
    });
  }

  _bindDomRefs() {
    const q = (id) => document.getElementById(id);
    this.el = {
      selectWorkspaceMidi: q("select-workspace-midi"),
      aiRepairTip: q("ai-repair-tip"),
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
      btnMaximize: q("btn-maximize"),

      selectSnap: q("select-snap"),
      btnQuantize: q("btn-quantize"),
      btnDeleteSel: q("btn-delete-sel"),

      btnUndo: q("btn-undo"),
      btnRedo: q("btn-redo"),
      btnToggleGhost: q("btn-toggle-ghost"),
      btnToggleWave: q("btn-toggle-wave"),
      btnToggleMetro: q("btn-toggle-metro"),

      btnBindAudio: q("btn-bind-audio"),
      btnLinkAudioMore: q("btn-link-audio-more"),
      sliderMidiVol: q("slider-midi-vol"),
      audioVolWrap: q("audio-vol-wrap"),
      sliderAudioVol: q("slider-audio-vol"),
      btnMoreMenu: q("btn-more-menu"),
      morePopover: q("more-popover"),

      trackSidebar: q("track-sidebar"),
      btnCollapseSidebar: q("btn-collapse-sidebar"),
      btnExpandSidebar: q("btn-expand-sidebar"),
      btnAddTrack: q("btn-add-track"),
      msSummaryBar: q("ms-summary-bar"),
      msSummaryText: q("ms-summary-text"),
      btnResetMs: q("btn-reset-ms"),
      trackList: q("track-list"),
      trackContextMenu: q("track-context-menu"),
      instModal: q("instrument-modal"),
      instModalTitle: q("inst-modal-title"),
      btnCloseInstModal: q("btn-close-inst-modal"),
      instSearchInput: q("inst-search-input"),
      instCatTabs: q("inst-cat-tabs"),
      instGrid: q("inst-grid"),

      rollContainer: q("roll-container"),
      rollCanvas: q("roll-canvas"),
      emptyOverlay: q("empty-overlay"),
      hscrollBar: q("roll-hscroll-bar"),
      hscrollTrack: q("roll-hscroll-track"),
      hscrollMinimap: q("roll-hscroll-minimap"),
      hscrollThumb: q("roll-hscroll-thumb"),
      hscrollPlayhead: q("roll-hscroll-playhead"),
      hscrollLabel: q("roll-hscroll-label"),
      btnFollowPlayhead: q("btn-follow-playhead"),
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

  _initInstrumentModal() {
    this.el.instCatTabs.innerHTML = "";
    for (const cat of INSTRUMENT_CATEGORIES) {
      const btn = document.createElement("button");
      btn.className = `inst-cat-btn ${cat.id === "all" ? "active" : ""}`;
      btn.dataset.cat = cat.id;
      btn.textContent = cat.label;
      btn.addEventListener("click", () => {
        this._instModalCategory = cat.id;
        this.el.instCatTabs.querySelectorAll(".inst-cat-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.cat === cat.id);
        });
        this._renderInstrumentGrid();
      });
      this.el.instCatTabs.appendChild(btn);
    }

    this.el.btnCloseInstModal.addEventListener("click", () => this._closeInstrumentModal());
    this.el.instModal.addEventListener("click", (e) => {
      if (e.target === this.el.instModal) this._closeInstrumentModal();
    });
    this.el.instSearchInput.addEventListener("input", () => this._renderInstrumentGrid());

    // 右键菜单动作绑定
    this.el.trackContextMenu.querySelectorAll("[data-ctx]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const act = btn.dataset.ctx;
        const idx = this._ctxTrackIdx;
        this._hideTrackContextMenu();
        if (idx < 0 || !this.doc?.tracks?.[idx]) return;
        if (act === "change-inst") {
          this.openInstrumentPicker("change", idx);
        } else if (act === "rename-track") {
          const cur = this.doc.tracks[idx].name || "";
          const next = window.prompt("请输入新的乐器轨道名称：", cur);
          if (next !== null && next.trim()) {
            this._pushUndoSnapshot();
            this.doc.tracks[idx].name = next.trim();
            this._markDirty(true);
            this._renderTrackList();
          }
        } else if (act === "clear-notes") {
          if (this.doc.tracks[idx].notes.length > 0) {
            this._pushUndoSnapshot();
            if (idx === this.activeTrackIndex) {
              this.roll.spawnDeleteAnimations(this.doc.tracks[idx].notes, this.roll.getTrackColor(idx));
            }
            this.doc.tracks[idx].notes = [];
            this.roll.selectedIds.clear();
            this._markDirty(true);
            this._renderTrackList();
            this._updateCountsUi();
            this.roll.requestRender();
            this.showToast("已清空该轨音符（Ctrl+Z 可撤销）");
          }
        } else if (act === "delete-track") {
          this.deleteTrack(idx);
        }
      });
    });

    document.addEventListener("click", () => this._hideTrackContextMenu());
  }

  openInstrumentPicker(mode = "change", trackIdx = 0) {
    this._instModalMode = mode;
    this._instModalTargetIdx = trackIdx;
    this._instModalCategory = "all";
    this.el.instSearchInput.value = "";
    this.el.instCatTabs.querySelectorAll(".inst-cat-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.cat === "all");
    });
    const tr = this.doc?.tracks?.[trackIdx];
    this.el.instModalTitle.textContent =
      mode === "add"
        ? "添加新乐器轨道 · 请选择音色"
        : `切换乐器音色 · ${tr ? tr.name : "当前轨"}`;
    this._renderInstrumentGrid();
    this.el.instModal.classList.remove("hidden");
    setTimeout(() => this.el.instSearchInput.focus(), 20);
  }

  _closeInstrumentModal() {
    this.el.instModal.classList.add("hidden");
  }

  _renderInstrumentGrid() {
    const kw = (this.el.instSearchInput.value || "").trim().toLowerCase();
    const cat = this._instModalCategory;
    const curTr = this._instModalMode === "change" ? this.doc?.tracks?.[this._instModalTargetIdx] : null;
    const grid = this.el.instGrid;
    grid.innerHTML = "";

    const filtered = INSTRUMENT_CATALOG.filter((item) => {
      if (cat !== "all" && item.cat !== cat) return false;
      if (!kw) return true;
      return item.name.toLowerCase().includes(kw) || item.en.toLowerCase().includes(kw);
    });

    for (const item of filtered) {
      const isCurrent =
        curTr && Boolean(curTr.is_drum) === Boolean(item.isDrum) && (item.isDrum || curTr.program === item.program);
      const btn = document.createElement("button");
      btn.className = `inst-option ${isCurrent ? "current" : ""}`;
      btn.title = `${item.name} (${item.en})`;
      btn.innerHTML = `<span class="inst-opt-name">${escapeHtml(item.name)}</span><span class="inst-opt-aud" title="试听此音色">${iconHtml("play", "ui-ico-xs")}</span>`;

      btn.addEventListener("click", (e) => {
        if (e.target.closest(".inst-opt-aud")) {
          e.stopPropagation();
          this.audioEngine.auditionNote(item.isDrum ? 38 : 60, 102, item.program, item.isDrum, 0.42);
          return;
        }
        if (this._instModalMode === "add") {
          this.addNewTrackWithInstrument(item);
        } else {
          this.changeTrackInstrument(this._instModalTargetIdx, item);
        }
        this._closeInstrumentModal();
      });
      grid.appendChild(btn);
    }

    if (filtered.length === 0) {
      const empty = document.createElement("div");
      empty.style.gridColumn = "1 / -1";
      empty.style.color = "#8E8472";
      empty.style.padding = "18px 0";
      empty.style.textAlign = "center";
      empty.textContent = "未找到匹配乐器，可换个关键词试试";
      grid.appendChild(empty);
    }
  }

  _showTrackContextMenu(x, y, trackIdx) {
    this._ctxTrackIdx = trackIdx;
    const menu = this.el.trackContextMenu;
    menu.classList.remove("hidden");
    const mw = menu.offsetWidth || 170;
    const mh = menu.offsetHeight || 150;
    const left = Math.min(x, window.innerWidth - mw - 8);
    const top = Math.min(y, window.innerHeight - mh - 8);
    menu.style.left = `${Math.max(6, left)}px`;
    menu.style.top = `${Math.max(6, top)}px`;
  }

  _hideTrackContextMenu() {
    this.el.trackContextMenu.classList.add("hidden");
  }

  _initQtBridge() {
    return new Promise((resolve) => {
      if (typeof window.QWebChannel === "function" && window.qt && window.qt.webChannelTransport) {
        try {
          new window.QWebChannel(window.qt.webChannelTransport, (channel) => {
            this.bridge = channel.objects.midiBridge || null;
            if (this.bridge?.requestDefaultMidiApp && navigator.userAgent.includes("Windows")) {
              document.getElementById("default-midi-row").classList.remove("hidden");
            }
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
    this.scorePreview = new ScorePreview(this, document.getElementById("score-preview"));
    this.review = bindReview(this, showPhrase, programShortName);
    this.audioEngine.bindCallbacks({
      getDocument: () => this.scorePreview.playback || this.review.playback(this.doc),
      onPlaybackStop: () => this._syncPlayButton(false),
      onStatusChange: (state, label) => {
        this.el.selectSf.disabled = this.audioEngine.sfLoading;
        this._syncPlayButton(this.audioEngine.isPlaying);
        this.el.sfDot.className = `sf-dot ${state}`;
        this.el.sfDot.title = label;
        this.setStatus(`音源状态：${label}`);
      },
    });

    window.addEventListener("blur", () => this._scheduleUiContextSync(false, true));
    this.roll.setCallbacks({
      getDocument: () => this.doc,
      getActiveTrackIndex: () => this.activeTrackIndex,
      getPlayheadTime: frameMs => this.audioEngine.getPlayheadTime(frameMs),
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
        this._scheduleUiContextSync(false);
      },
      onLoopChange: (enabled, start, end) => {
        this.loopEnabled = enabled;
        this.loopStart = start;
        this.loopEnd = end;
        this.audioEngine.setLoop(enabled, start, end);
        this.el.btnLoop.classList.toggle("active", enabled);
        this.roll.requestRender();
        this._scheduleUiContextSync(false);
      },
      onSelectionChange: (selSet) => {
        if (this.roll.laneMode === "glide") this.glide.choose();
        this.el.statusSel.textContent = `已选 ${selSet.size} 音符`;
        this._scheduleUiContextSync(false);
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
        this._scheduleUiContextSync(true);
      },
      onAudition: (pitch, velocity) => {
        const tr = this._activeTrack();
        this.audioEngine.auditionNote(pitch, velocity, tr ? tr.program : 0, Boolean(tr?.is_drum));
      },
      onZoomChange: (pct) => {
        this.el.statusZoom.textContent = `缩放 ${pct}%`;
        this._syncHorizontalScrollbar();
      },
      onViewChange: (metrics) => {
        this._syncHorizontalScrollbar(metrics);
      },
      onPlayhead: (time) => this._moveMinimapCursor(time),
      onFollowChange: (following) => {
        this._syncFollowButton(following);
      },
      onCreateNote: (noteSpec, opts = {}) => {
        const tr = this._activeTrack();
        if (!tr) return null;
        if (!opts.silentHistory) this._pushUndoSnapshot();
        const note = {
          id: ++this.nextNoteId,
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

    this.el.aiRepairTip.addEventListener("click", () => this.el.aiRepairTip.remove());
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

    document.getElementById("btn-default-midi").onclick = () => {
      this.el.morePopover.classList.add("hidden");
      this.showToast("请在系统设置中为 .mid 和 .midi 选择 Music2Idea");
      this.bridge?.requestDefaultMidiApp();
    };

    this.el.btnReveal.addEventListener("click", () => {
      this.el.morePopover.classList.add("hidden");
      if (this.bridge) this.bridge.requestRevealCurrentFile();
    });

    this.el.btnDownloadSf.addEventListener("click", () => {
      if (this.soundfonts.length === 0 && this.bridge && typeof this.bridge.requestSoundFontRequired === "function") {
        this.bridge.requestSoundFontRequired();
      } else if (this.bridge) {
        this.bridge.requestOpenSoundFontDownloader();
      } else {
        this.showToast("请在桌面端前往「组件下载」获取专业音源");
      }
    });

    this.el.btnMaximize.addEventListener("click", () => this.toggleMaximize());

    this.el.btnCollapseSidebar.addEventListener("click", () => this.setSidebarCollapsed(true));
    this.el.btnExpandSidebar.addEventListener("click", () => this.setSidebarCollapsed(false));

    this.el.btnRewind.addEventListener("click", () => {
      this.audioEngine.seek(this.loopEnabled ? this.loopStart : 0);
      this.roll.setFollowPlayhead(true, { snapToPlayhead: true });
      this._updateClockUi();
      this.roll.requestRender();
    });

    this.el.btnFollowPlayhead?.addEventListener("click", () => {
      if (!this.roll) return;
      if (this.roll.followPlayhead) {
        // 已开启跟随时点击：若当前正在播放则关闭自动跟随，方便自由浏览
        this.roll.setFollowPlayhead(false);
      } else {
        // 已暂停跟随时点击：立刻将视野拉回播放头并恢复自动跟随
        this.roll.setFollowPlayhead(true, { snapToPlayhead: true });
      }
      this._syncHorizontalScrollbar();
    });

    this.el.btnPlay.addEventListener("click", () => this.togglePlay());

    this.el.btnLoop.addEventListener("click", () => {
      if (!this.loopEnabled && this.loopEnd <= this.loopStart + 0.05) {
        // 尚未画定区间时，默认设置当前位置起 4 小节循环
        const map = timeline(this.doc?.tempo_grid);
        const {bar} = map.at(this.audioEngine.getPlayheadTime());
        this.loopStart = map.time(map.start(bar));
        this.loopEnd = map.time(map.start(bar+4));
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
      this.bridge?.setBpm?.(val);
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

    const openBindAudioDialog = () => {
      this.el.morePopover.classList.add("hidden");
      if (this.bridge && typeof this.bridge.requestOpenAudioDialog === "function") {
        this.bridge.requestOpenAudioDialog();
      } else {
        this.showToast("请在桌面程序窗口内点击“绑定原声对照”或直接拖入音频文件");
      }
    };
    this.el.btnBindAudio.addEventListener("click", openBindAudioDialog);
    this.el.btnLinkAudioMore.addEventListener("click", openBindAudioDialog);

    // 听音模式切换：默认「仅听 MIDI」，切换含原声模式时若未绑定原声则给予温和清晰引导
    document.querySelectorAll("[data-listen]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.listen;
        if (mode !== "midi" && !this.audioBound) {
          this.showToast(
            "尚未绑定原声：从「分轨扒谱」转出的乐谱会自动绑定原声；手动打开的 MIDI 请点右侧「绑定原声对照」或直接拖入音频文件。"
          );
          this.el.btnBindAudio.classList.add("btn-brass");
          setTimeout(() => this.el.btnBindAudio.classList.remove("btn-brass"), 1800);
          return;
        }
        this._setListenMode(mode);
      });
    });

    this.el.sliderMidiVol.addEventListener("input", () => {
      this.audioEngine.setMixer({ midiVolume: Number(this.el.sliderMidiVol.value) / 100 });
      this._scheduleUiContextSync();
    });

    this.el.sliderAudioVol.addEventListener("input", () => {
      this.audioEngine.setMixer({ audioVolume: Number(this.el.sliderAudioVol.value) / 100 });
    });

    // 点击「+ 添加乐器」直接弹出分类乐器选择器
    this.el.btnAddTrack.addEventListener("click", () => this.openInstrumentPicker("add", this.activeTrackIndex));

    // 一键重置全部静音与独奏
    this.el.btnResetMs.addEventListener("click", () => {
      if (!this.doc || !Array.isArray(this.doc.tracks)) return;
      if (this.doc.tracks.length) this.mixer.run("apply",
        this.doc.tracks.map((_,track) => ({track,muted:false,solo:false})));
      this.showToast("已恢复全部乐器轨发声");
    });

    // 底部泳道切换与折叠
    document.querySelectorAll("[data-lane]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-lane]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.roll.laneMode = btn.dataset.lane;
        const glide = this.roll.laneMode === "glide";
        document.getElementById("glide-tools").classList.toggle("hidden", !glide);
        if (glide) {
          this.glide.choose();
          if (this.roll.laneCollapsed) this.el.btnCollapseLane.click();
        } else this.glide.pause();
        this.el.laneHint.textContent =
          glide ? "选一个音滑入或滑出，框选两个相邻音连接 · 先试听再写入"
          : this.roll.laneMode === "velocity"
            ? "在柱状区点击或划动即可精细调节音符力度（有选中时仅调节选中音符）"
            : "展示当前轨 CC64 延音踏板包络（踩下 >= 64）";
        this.roll.resize();
        this.roll.requestRender();
      });
    });

    this.el.btnCollapseLane.addEventListener("click", () => {
      this.glide.pause();
      this.roll.laneCollapsed = !this.roll.laneCollapsed;
      this.el.lanePanel.classList.toggle("collapsed", this.roll.laneCollapsed);
      this.el.btnCollapseLane.textContent = this.roll.laneCollapsed ? "展开泳道" : "收起泳道";
      requestAnimationFrame(() => this.roll.resize());
    });
  }

  _selectTrackNotes() {
    const tr = this._activeTrack();
    if (!tr) return;
    this.roll.selectedIds = new Set(tr.notes.map(n => n.id));
    if (this.roll.laneMode === "glide") this.glide.choose();
    this.el.statusSel.textContent = `已选 ${this.roll.selectedIds.size} 音符`;
    this.roll.requestRender();
    this._scheduleUiContextSync(false, true);
  }

  _bindKeyboard() {
    window.addEventListener("keydown", (e) => {
      if (e.code === "F3") { e.preventDefault(); this.mixer.open(this.mixer.panel.hidden); return; }
      if (e.code === "Escape" && !this.mixer.panel.hidden) { this.mixer.open(false); return; }
      const tag = (e.target?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;

      const ctrl = e.ctrlKey || e.metaKey;

      if (e.code === "F11") {
        e.preventDefault();
        this.toggleMaximize();
        return;
      }
      if (e.code === "Escape") {
        if (!this.el.instModal.classList.contains("hidden")) {
          this._closeInstrumentModal();
          return;
        }
        if (this.isMaximized) {
          this.toggleMaximize();
          return;
        }
      }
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
        this._selectTrackNotes();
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
      this._scheduleUiContextSync(false);
    } catch (err) {
      console.error("[ScoreEditor] bootstrap 失败:", err);
      this.showToast(`载入乐谱数据失败：${err.message}`);
    }
  }

  setSidebarCollapsed(collapsed) {
    this.sidebarCollapsed = Boolean(collapsed);
    this.el.trackSidebar.classList.toggle("collapsed", this.sidebarCollapsed);
    this.el.btnExpandSidebar.classList.toggle("hidden", !this.sidebarCollapsed);
    // 立即同步重排并重绘 Canvas，避免任何一帧黑屏
    this.roll.resize();
    requestAnimationFrame(() => this.roll.resize());
  }

  toggleMaximize() {
    const next = !this.isMaximized;
    this._syncMaximizeButton(next);
    if (this.bridge && typeof this.bridge.requestToggleMaximize === "function") {
      this.bridge.requestToggleMaximize(next);
    } else if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => { });
    } else {
      document.documentElement.requestFullscreen?.().catch(() => { });
    }
  }

  _syncMaximizeButton(active) {
    this.isMaximized = Boolean(active);
    setIconButton(
      this.el.btnMaximize,
      this.isMaximized ? "restore" : "maximize",
      this.isMaximized ? "还原" : "最大化",
      { extraClass: "ui-ico-sm" }
    );
    this.el.btnMaximize.classList.toggle("btn-ink", this.isMaximized);
    this.el.btnMaximize.classList.toggle("btn-secondary", !this.isMaximized);
  }

  _setListenMode(mode) {
    const clean = mode === "both" || mode === "audio" ? mode : "midi";
    document.querySelectorAll("[data-listen]").forEach((b) => {
      b.classList.toggle("active", b.dataset.listen === clean);
    });
    this.audioEngine.setMixer({ listenMode: clean });
    this._scheduleUiContextSync();
  }

  _updateAudioBindingUi() {
    if (this.audioBound && this.audioMeta) {
      const shortName = this.audioMeta.name.length > 16 ? `${this.audioMeta.name.slice(0, 15)}…` : this.audioMeta.name;
      setIconButton(this.el.btnBindAudio, "note", shortName, { extraClass: "ui-ico-xs" });
      this.el.btnBindAudio.title = `已绑定对照原声：${this.audioMeta.path}\n点击可更换其他音频，切至「MIDI + 原声」即可边听原声边修音`;
      this.el.audioVolWrap.classList.remove("hidden");
    } else {
      this.el.btnBindAudio.textContent = "绑定原声对照";
      this.el.btnBindAudio.title =
        "尚未绑定原声：从「分轨扒谱」转出的乐谱会自动匹配对应原声；手动打开的 MIDI 可点此选择或直接拖入音频文件，实现边听原声边修音。";
      this.el.audioVolWrap.classList.add("hidden");
      this._setListenMode("midi");
    }
  }

  async _applyBootstrapData(data, { preserveSoundFont = true } = {}) {
    this.glide.pause();
    this.stopPlayback();
    this.closePhrase?.();
    clearTimeout(this._uiSyncTimer);
    this._pendingSyncDoc = this._pendingDrafts = false;
    this.scorePreview.close();
    this._scoreId = data.score_id;
    this._uiEventSeq = data.ui_event_seq ?? this._uiEventSeq;
    this.doc = data.document;
    this.mixer.reset();
    this.roll.agentIds.clear();
    this.review.refresh(true);
    this.audioMeta = data.audio || null;
    this.audioBound = false;
    this.activeTrackIndex = 0;
    this.undoStack = [];
    this.redoStack = [];
    this.roll.selectedIds.clear();
    this._markDirty(false);
    this._syncNextNoteId();

    this.el.fileTitle.textContent = this.doc.file_name || "新建乐谱";
    const currentBpm = Number(this.doc.tempo_grid?.bpm) || 120;
    this.el.inputBpm.value = String(currentBpm);
    this.bridge?.setBpm?.(currentBpm);
    this.el.btnReveal.disabled = !this.doc.file_path;
    this._renderWorkspaceMidiSelect(data.workspace_midis || []);

    // 默认保持「仅听 MIDI」；若存在自动/手动关联的原声，则后台解码就绪供随时切换对照
    this._setListenMode("midi");
    if (this.audioMeta && this.audioMeta.url) {
      this.setStatus(`正在准备对照原声：${this.audioMeta.name}…`);
      const ok = await this.audioEngine.loadReferenceAudio(this.audioMeta.url);
      this.audioBound = Boolean(ok);
      this._updateAudioBindingUi();
      if (ok) {
        this.setStatus(`已自动绑定原声「${this.audioMeta.name}」· 当前默认仅听 MIDI，切至「MIDI + 原声」可边听边修`);
      } else {
        this.setStatus(`原声音频格式暂不支持直接解码：${this.audioMeta.name}`);
      }
    } else {
      await this.audioEngine.loadReferenceAudio(null);
      this._updateAudioBindingUi();
    }

    await this._applySoundFontsList(data.soundfonts || [], {
      autoLoadFirst: !preserveSoundFont || !this.audioEngine.sfLoaded,
    });

    this._renderTrackList();
    this._syncTrackInspector();
    this._updateCountsUi();
    this._updateUndoRedoButtons();
    this.audioEngine.syncTrackMuteSolo({ force: true });
    this._scheduleUiContextSync(true);
    // 默认聚焦第一条未静音的主奏轨，若存在智能静音的辅助轨给予温和提示
    const firstActiveIdx = (this.doc?.tracks || []).findIndex((t) => !t.muted);
    if (firstActiveIdx > 0) {
      this.activeTrackIndex = firstActiveIdx;
      this._renderTrackList();
    }
    const auxMutedCount = (this.doc?.tracks || []).filter((t) => Boolean(t.is_aux && t.muted)).length;
    if (auxMutedCount > 0) {
      this.setStatus(`已智能静音 ${auxMutedCount} 条残余/泛音辅助轨以贴近原曲听感（左侧点击 M 可随时开启）`);
    }
    this.roll.scrollX = 0;
    this.roll.setFollowPlayhead(true);
    this._minimapVersion = (this._minimapVersion || 0) + 1;
    this.roll.centerOnTrack(this._activeTrack(), { resetScrollX: true });
    this.roll.requestRender();
    if (data.drafts?.length && this._scoreId === data.score_id) {
      showPhrase(this, {variants:data.drafts});
      this.showToast("已找回 " + data.drafts.length + " 份未采纳的乐句，可试听或加入新轨");
    }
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

    if (this.soundfonts.length === 0) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.disabled = true;
      emptyOpt.selected = true;
      emptyOpt.textContent = "未下载音源（请先下载）";
      sel.appendChild(emptyOpt);
      sel.disabled = true;
      this.el.btnDownloadSf.textContent = "下载音源";
      this.el.btnDownloadSf.classList.add("btn-brass");
      this.el.btnDownloadSf.classList.remove("btn-ghost");
      this.el.sfDot.className = "sf-dot fallback";
      this.setStatus("音源状态：尚未下载音源，请先下载");
      return;
    }

    sel.disabled = false;
    for (const sf of this.soundfonts) {
      const opt = document.createElement("option");
      opt.value = sf.id;
      opt.textContent = `${sf.label} (${sf.size_mb} MB)`;
      sel.appendChild(opt);
    }

    this.el.btnDownloadSf.textContent = "下载音源";
    this.el.btnDownloadSf.classList.remove("btn-brass");
    this.el.btnDownloadSf.classList.add("btn-ghost");

    if (prevVal && this.soundfonts.some((s) => s.id === prevVal)) {
      sel.value = prevVal;
    } else if (autoLoadFirst || !this.audioEngine.sfLoaded) {
      const best = this.soundfonts[0];
      sel.value = best.id;
      await this.audioEngine.loadSoundFont(best);
    }
  }

  _syncNextNoteId() {
    let maxId = 0;
    for (const tr of this.doc?.tracks || []) {
      for (const n of tr.notes || []) {
        if (n.id > maxId) maxId = n.id;
      }
    }
    this.nextNoteId = Math.max(this.nextNoteId, maxId);
  }

  _renderTrackList({keepMixer = false} = {}) {
    if (!keepMixer) this.mixer?.render();
    const container = this.el.trackList;
    const prevScrollTop = container.scrollTop;
    container.innerHTML = "";
    this._trackGlowEls = [];
    const tracks = this.doc?.tracks || [];
    const hasSolo = tracks.some((t) => Boolean(t.solo));
    const mutedCount = tracks.filter((t) => Boolean(t.muted)).length;
    const soloCount = tracks.filter((t) => Boolean(t.solo)).length;

    // 同步顶部静音/独奏状态汇总条，避免滚动在下方某轨开启独奏时造成困惑
    if (this.el.msSummaryBar) {
      if (soloCount > 0 || mutedCount > 0) {
        const parts = [];
        if (soloCount > 0) parts.push(`${soloCount} 轨独奏`);
        if (mutedCount > 0) parts.push(`${mutedCount} 轨静音`);
        this.el.msSummaryText.textContent = parts.join(" · ");
        this.el.msSummaryBar.classList.remove("hidden");
      } else {
        this.el.msSummaryBar.classList.add("hidden");
      }
    }

    if (this._trackGlowLevels.length !== tracks.length) {
      this._trackGlowLevels = new Array(tracks.length).fill(0);
    }

    tracks.forEach((tr, idx) => {
      const item = document.createElement("div");
      const effectiveMuted = Boolean(tr.muted) || (hasSolo && !tr.solo);
      item.className = [
        "track-item",
        idx === this.activeTrackIndex ? "active" : "",
        effectiveMuted ? "is-muted" : "",
        tr.solo ? "is-solo" : "",
      ]
        .filter(Boolean)
        .join(" ");

      const pal = TRACK_COLORS[idx % TRACK_COLORS.length];
      item.style.setProperty("--tr-color", pal.fill);
      item.style.setProperty("--tr-border", pal.border);
      item.style.setProperty("--tr-border-soft", hexToRgbaSafe(pal.fill, 0.34));
      item.style.setProperty("--tr-tint", pal.tint);
      item.style.setProperty("--tr-tint-active", pal.tintActive);
      item.style.setProperty("--tr-glow", pal.glow);

      const auxBadgeHtml = tr.is_aux
        ? `<span class="track-aux-badge" title="${escapeHtml(tr.aux_reason || "残余/辅助轨，默认静音，点击 M 可随时开启")}">辅助</span>`
        : "";
      const volPct = Number.isFinite(Number(tr.volume)) ? Math.max(0, Math.min(150, Math.round(Number(tr.volume)))) : 100;
      const isActive = idx === this.activeTrackIndex;
      const volChipHtml = !isActive && volPct !== 100
        ? `<span class="track-vol-chip" title="此轨单轨音量">${volPct}%</span>`
        : "";
      const volRowHtml = isActive
        ? `<div class="track-vol-row" data-act="vol-row">
             <span class="track-vol-lbl" data-act="vol-reset" title="双击重置此轨音量为 100%">音量</span>
             <input class="track-vol-slider" data-act="vol-slider" type="range" min="0" max="150" value="${volPct}" title="调节此乐器单轨音量（0% ~ 150%，双击恢复 100%）" />
             <span class="track-vol-val">${volPct}%</span>
           </div>`
        : "";
      item.innerHTML = `
        <div class="track-play-glow"></div>
        <div class="track-top">
          <span class="track-swatch" style="background:${pal.fill}"></span>
          <span class="track-name" title="${escapeHtml(tr.name)}">${escapeHtml(tr.name)}</span>
          ${auxBadgeHtml}
          ${volChipHtml}
          <span class="track-count">${tr.notes.length}</span>
          <button class="track-del-btn" data-act="delete" title="删除此乐器轨 (可 Ctrl+Z 撤销)">${iconHtml("close", "ui-ico-xs")}</button>
        </div>
        <div class="track-bottom">
          <button class="track-inst-pill" data-act="pick-inst" title="点击切换此轨乐器音色"><span>${escapeHtml(programShortName(tr.program, tr.is_drum))}</span>${iconHtml("chevron_down", "ui-ico-xs")}</button>
          <div class="track-ms">
            <button class="ms-btn ${tr.muted ? "muted" : ""}" data-act="mute" title="静音此轨">M</button>
            <button class="ms-btn ${tr.solo ? "solo" : ""}" data-act="solo" title="独奏此轨">S</button>
          </div>
        </div>
        ${volRowHtml}
      `;

      // 单轨音量滑块实时响应（阻止冒泡避免触发卡片重绘，支持双击复位 100%）
      const volSlider = item.querySelector(".track-vol-slider");
      const volValEl = item.querySelector(".track-vol-val");
      const volLblEl = item.querySelector(".track-vol-lbl");
      if (volSlider) {
        this.mixer.bind(volSlider,idx,"volume",v => { volValEl.textContent = v+"%"; });
        for (const target of [volSlider,volLblEl]) {
          if (!target) continue;
          target.onclick = target.onpointerdown = e => e.stopPropagation();
        }
        if (volLblEl) volLblEl.ondblclick = volSlider.ondblclick;
      }

      const glowEl = item.querySelector(".track-play-glow");
      if (glowEl && this._trackGlowLevels[idx] > 0.01) {
        glowEl.style.opacity = this._trackGlowLevels[idx].toFixed(3);
      }
      this._trackGlowEls.push(glowEl);

      item.addEventListener("contextmenu", (ev) => {
        ev.preventDefault();
        this.activeTrackIndex = idx;
        this._renderTrackList();
        this._showTrackContextMenu(ev.clientX, ev.clientY, idx);
      });

      item.addEventListener("click", (ev) => {
        const act = ev.target?.closest?.("[data-act]")?.dataset?.act;
        if (act === "delete") {
          ev.stopPropagation();
          this.deleteTrack(idx);
          return;
        }
        if (act === "pick-inst") {
          ev.stopPropagation();
          this.activeTrackIndex = idx;
          this._renderTrackList();
          this.openInstrumentPicker("change", idx);
          return;
        }
        if (act === "mute" || act === "solo") {
          ev.stopPropagation();
          const key = act === "mute" ? "muted" : "solo";
          this.mixer.run("apply",[{track:idx,[key]:!tr[key]}]);
          return;
        }
        if (act === "vol-row" || act === "vol-slider" || act === "vol-reset") {
          ev.stopPropagation();
          return;
        }
        this.activeTrackIndex = idx;
        this.roll.selectedIds.clear();
        if (this.roll.laneMode === "glide") this.glide.choose();
        this._scheduleUiContextSync(false);
        this.el.statusSel.textContent = "已选 0 音符";
        this._minimapVersion = (this._minimapVersion || 0) + 1;
        this._renderTrackList();
        this.roll.centerOnTrack(tr, { resetScrollX: false });
        this._syncHorizontalScrollbar();
      });

      container.appendChild(item);
    });

    container.scrollTop = prevScrollTop;
  }

  _syncTrackInspector() {
    // 乐器属性已直接融合到每张轨道卡片与右键选择器中
  }

  _syncFollowButton(following = this.roll?.followPlayhead) {
    const btn = this.el.btnFollowPlayhead;
    if (!btn) return;
    const isFollow = Boolean(following);
    const isPlaying = Boolean(this.audioEngine?.isPlaying);
    btn.classList.toggle("active", isFollow);
    btn.classList.toggle("paused-playing", !isFollow && isPlaying);
    btn.setAttribute("aria-pressed", isFollow ? "true" : "false");
    btn.textContent = !isFollow && isPlaying ? "回播放头" : "跟随";
    btn.title = isFollow
      ? "播放自动跟随已开启（拖动/滚轮浏览其他段落时会自动暂停跟随，绝不抢手）"
      : "播放自动跟随已暂停，点击立刻回到播放头并恢复自动跟随";
  }

  _bindHorizontalScrollbar() {
    const track = this.el.hscrollTrack;
    const thumb = this.el.hscrollThumb;
    if (!track || !thumb) return;

    this._minimapVersion = 1;
    this._minimapCacheKey = "";
    let dragState = null;

    const getThumbGeom = (m, rectW) => {
      const visRatio = Math.max(0.025, Math.min(1, m.visibleSec / Math.max(1, m.totalSec)));
      const thumbW = Math.max(26, Math.min(rectW, Math.round(rectW * visRatio)));
      const travel = Math.max(0, rectW - thumbW);
      const posRatio = m.maxScrollX > 1e-4 ? Math.max(0, Math.min(1, m.scrollX / m.maxScrollX)) : 0;
      const leftPx = travel * posRatio;
      return { thumbW, travel, leftPx };
    };

    const panToClientX = (clientX, grabOffsetPx) => {
      const rect = track.getBoundingClientRect();
      if (rect.width <= 4) return;
      const m = this.roll.getHorizontalViewMetrics();
      const { thumbW, travel } = getThumbGeom(m, rect.width);
      const leftPx = clientX - rect.left - grabOffsetPx;
      const ratio = travel > 0 ? Math.max(0, Math.min(1, leftPx / travel)) : 0;
      this.roll.pauseFollowIfPlaying();
      this.roll.scrollX = ratio * m.maxScrollX;
      // 同步刷新滑块位置，确保拖拽手感与鼠标 1:1 零延迟跟手
      this._syncHorizontalScrollbar(this.roll.getHorizontalViewMetrics());
      this.roll.requestRender();
    };

    const zoomEdgeToClientX = (clientX, st) => {
      const rect = track.getBoundingClientRect();
      if (rect.width <= 4) return;
      const viewW = Math.max(80, this.roll._width - this.roll.KEYS_WIDTH);
      const minVisSec = viewW / 720;
      const maxVisSec = Math.min(st.totalSec, viewW / 24);
      const curTime = Math.max(0, Math.min(st.totalSec, ((clientX - rect.left) / rect.width) * st.totalSec));

      let newStart = st.origStart;
      let newEnd = st.origEnd;
      if (st.mode === "zoom-left") {
        newStart = Math.max(0, Math.min(st.origEnd - minVisSec, curTime));
        if (st.origEnd - newStart > maxVisSec) newStart = st.origEnd - maxVisSec;
      } else {
        newEnd = Math.min(st.totalSec, Math.max(st.origStart + minVisSec, curTime));
        if (newEnd - st.origStart > maxVisSec) newEnd = st.origStart + maxVisSec;
      }
      const newVis = Math.max(minVisSec, newEnd - newStart);
      this.roll.pauseFollowIfPlaying();
      this.roll.pxPerSec = Math.max(24, Math.min(720, viewW / newVis));
      this.roll.scrollX = Math.max(0, newStart);
      this.el.statusZoom.textContent = `缩放 ${Math.round((this.roll.pxPerSec / 135) * 100)}%`;
      this._syncHorizontalScrollbar(this.roll.getHorizontalViewMetrics());
      this.roll.requestRender();
    };

    const startCapture = (el, pointerId) => {
      try {
        el.setPointerCapture(pointerId);
      } catch (_err) {
        // 忽略
      }
    };

    const endDrag = (e) => {
      if (!dragState || e.pointerId !== dragState.pointerId) return;
      const capEl = dragState.captureEl;
      dragState = null;
      thumb.classList.remove("dragging", "zooming");
      try {
        capEl?.releasePointerCapture(e.pointerId);
      } catch (_err) {
        // 忽略
      }
    };

    thumb.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      const grip = e.target?.dataset?.grip;
      const m = this.roll.getHorizontalViewMetrics();
      if (grip === "left" || grip === "right") {
        dragState = {
          mode: grip === "left" ? "zoom-left" : "zoom-right",
          pointerId: e.pointerId,
          captureEl: thumb,
          totalSec: m.totalSec,
          origStart: m.scrollX,
          origEnd: Math.min(m.totalSec, m.scrollX + m.visibleSec),
        };
        thumb.classList.add("zooming");
        this.roll.pauseFollowIfPlaying();
        startCapture(thumb, e.pointerId);
        return;
      }

      const rect = track.getBoundingClientRect();
      const { leftPx } = getThumbGeom(m, rect.width);
      dragState = {
        mode: "pan",
        pointerId: e.pointerId,
        captureEl: thumb,
        grabOffsetPx: e.clientX - (rect.left + leftPx),
      };
      thumb.classList.add("dragging");
      this.roll.pauseFollowIfPlaying();
      startCapture(thumb, e.pointerId);
    });

    const onMove = (e) => {
      if (!dragState || e.pointerId !== dragState.pointerId) return;
      if (dragState.mode === "pan") {
        panToClientX(e.clientX, dragState.grabOffsetPx);
      } else {
        zoomEdgeToClientX(e.clientX, dragState);
      }
    };

    thumb.addEventListener("pointermove", onMove);
    thumb.addEventListener("pointerup", endDrag);
    thumb.addEventListener("pointercancel", endDrag);

    track.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      if (thumb.contains(e.target)) return;
      e.preventDefault();
      const rect = track.getBoundingClientRect();
      if (rect.width <= 4) return;
      const m = this.roll.getHorizontalViewMetrics();
      const { thumbW } = getThumbGeom(m, rect.width);
      const grabCenter = thumbW * 0.5;
      panToClientX(e.clientX, grabCenter);
      dragState = {
        mode: "pan",
        pointerId: e.pointerId,
        captureEl: track,
        grabOffsetPx: grabCenter,
      };
      thumb.classList.add("dragging");
      startCapture(track, e.pointerId);
    });

    track.addEventListener("pointermove", onMove);
    track.addEventListener("pointerup", endDrag);
    track.addEventListener("pointercancel", endDrag);

    // 双击缩略图任意位置：立刻将播放头与视野同步跳至该时间点，快速试听目标乐段
    track.addEventListener("dblclick", (e) => {
      if (e.target?.dataset?.grip) return;
      const rect = track.getBoundingClientRect();
      if (rect.width <= 4) return;
      const m = this.roll.getHorizontalViewMetrics();
      const targetSec = Math.max(0, Math.min(m.totalSec, ((e.clientX - rect.left) / rect.width) * m.totalSec));
      this.audioEngine.seek(targetSec);
      this.roll.scrollX = Math.max(0, Math.min(m.maxScrollX, targetSec - m.visibleSec * 0.25));
      this._updateClockUi();
      this._syncHorizontalScrollbar(this.roll.getHorizontalViewMetrics());
      this.roll.requestRender();
    });

    // 在滑块栏上滚轮：Ctrl+滚轮以鼠标所在时间点为中心缩放；普通滚轮顺滑横向浏览并暂停自动跟随
    this.el.hscrollBar?.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const m = this.roll.getHorizontalViewMetrics();
        this.roll.pauseFollowIfPlaying();
        if (e.ctrlKey) {
          const rect = track.getBoundingClientRect();
          const anchorRatio = rect.width > 4 ? Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) : 0.5;
          const anchorTime = anchorRatio * m.totalSec;
          const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
          this.roll.pxPerSec = Math.max(24, Math.min(720, this.roll.pxPerSec * factor));
          const m2 = this.roll.getHorizontalViewMetrics();
          this.roll.scrollX = Math.max(0, Math.min(m2.maxScrollX, anchorTime - m2.visibleSec * 0.5));
          this.el.statusZoom.textContent = `缩放 ${Math.round((this.roll.pxPerSec / 135) * 100)}%`;
        } else {
          const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
          const stepSec = Math.max(0.4, m.visibleSec * 0.22) * Math.sign(delta);
          this.roll.scrollX = Math.max(0, Math.min(m.maxScrollX, this.roll.scrollX + stepSec));
        }
        this._syncHorizontalScrollbar(this.roll.getHorizontalViewMetrics());
        this.roll.requestRender();
      },
      { passive: false }
    );

    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => {
        this._minimapCacheKey = "";
        this._syncHorizontalScrollbar();
      });
      ro.observe(track);
    }

    this._syncFollowButton(this.roll?.followPlayhead ?? true);
  }

  _renderHorizontalMinimap(metrics) {
    const canvas = this.el.hscrollMinimap;
    const trackEl = this.el.hscrollTrack;
    if (!canvas || !trackEl || !this.roll) return;

    const cssW = trackEl.clientWidth;
    const cssH = trackEl.clientHeight;
    if (cssW <= 8 || cssH <= 6) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const tracks = this.doc?.tracks || [];
    const activeIdx = this.activeTrackIndex;
    const activeTr = tracks[activeIdx] || null;
    const totalSec = Math.max(1, metrics.totalSec);
    const activeLen = activeTr?.notes?.length || 0;
    const muteSig = tracks.map((t) => (t.muted ? "1" : "0")).join("");
    const cacheKey = [
      this._minimapVersion || 0,
      cssW,
      cssH,
      dpr,
      activeIdx,
      activeLen,
      tracks.length,
      muteSig,
      this.roll.showGhost ? 1 : 0,
      this.loopEnabled ? 1 : 0,
      Math.round(this.loopStart * 10),
      Math.round(this.loopEnd * 10),
      Math.round(totalSec * 10),
      Math.round((this.doc?.tempo_grid?.bpm || 120) * 10),
    ].join("|");

    if (cacheKey === this._minimapCacheKey) return;
    this._minimapCacheKey = cacheKey;

    const targetW = Math.max(1, Math.round(cssW * dpr));
    const targetH = Math.max(1, Math.round(cssH * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 1. 象牙谱纸底板
    ctx.fillStyle = "#FAF6EC";
    ctx.fillRect(0, 0, cssW, cssH);

    // 2. 轻量自适应小节网格参考线（保证线距 28–60px 疏密舒适）
    const bpm = Math.max(20, this.doc?.tempo_grid?.bpm || 120);
    const bpb = Math.max(1, this.doc?.tempo_grid?.beats_per_bar || 4);
    const barSec = (60 / bpm) * bpb;
    const pxPerSecMini = cssW / totalSec;
    const barPx = barSec * pxPerSecMini;
    let barStep = 1;
    while (barPx * barStep < 32 && barStep < 64) {
      barStep *= 2;
    }
    ctx.fillStyle = "rgba(154, 138, 112, 0.22)";
    const map = timeline(this.doc?.tempo_grid);
    const lastBar = map.at(totalSec).bar;
    for (let i = barStep; i <= lastBar; i += barStep) {
      const t = map.time(map.start(i));
      const gx = Math.round(t * pxPerSecMini);
      ctx.fillRect(gx, 0, 1, cssH);
    }

    // 3. 循环区间暖金高亮带
    if (this.loopEnabled && this.loopEnd > this.loopStart + 0.05) {
      const lx0 = Math.max(0, Math.min(cssW, this.loopStart * pxPerSecMini));
      const lx1 = Math.max(lx0, Math.min(cssW, this.loopEnd * pxPerSecMini));
      ctx.fillStyle = "rgba(181, 124, 0, 0.16)";
      ctx.fillRect(lx0, 0, Math.max(2, lx1 - lx0), cssH);
    }

    const padY = 3;
    const innerH = Math.max(4, cssH - padY * 2);

    // 4. 其他未静音轨道的淡淡透视层（一眼看清全曲其他乐器伴奏区与空档）
    if (this.roll.showGhost && tracks.length > 1) {
      ctx.fillStyle = "rgba(92, 80, 64, 0.17)";
      const gMinP = 24;
      const gSpan = 84;
      for (let ti = 0; ti < tracks.length; ti++) {
        if (ti === activeIdx) continue;
        const tr = tracks[ti];
        if (!tr || tr.muted || !tr.notes || tr.notes.length === 0) continue;
        const notes = tr.notes;
        // 超过 2500 音符时温和抽样，保证缩略图重绘 < 1ms
        const step = notes.length > 2500 ? Math.ceil(notes.length / 2500) : 1;
        for (let i = 0; i < notes.length; i += step) {
          const n = notes[i];
          const x0 = n.start * pxPerSecMini;
          if (x0 > cssW) break;
          const w = Math.max(1.5, (n.end - n.start) * pxPerSecMini);
          const normY = 1 - Math.max(0, Math.min(1, (n.pitch - gMinP) / gSpan));
          const y = padY + normY * (innerH - 1.5);
          ctx.fillRect(x0, y, w, 1.4);
        }
      }
    }

    // 5. 当前选中乐器轨的醒目音符概览（按自身实际音域自适应撑满高度，轮廓如 FL Studio 般一目了然）
    if (activeTr && activeTr.notes && activeTr.notes.length > 0) {
      const notes = activeTr.notes;
      let minP = 127;
      let maxP = 0;
      for (let i = 0; i < notes.length; i++) {
        const p = notes[i].pitch;
        if (p < minP) minP = p;
        if (p > maxP) maxP = p;
      }
      const centerP = 0.5 * (minP + maxP);
      const spanP = Math.max(22, maxP - minP + 6);
      const loP = centerP - spanP * 0.5;
      const pal = this.roll.getTrackColor(activeIdx);

      ctx.fillStyle = pal.fill || "#1D5FD6";
      ctx.globalAlpha = activeTr.muted ? 0.36 : 0.92;
      const noteH = activeTr.is_drum ? 2.2 : 2.0;
      for (let i = 0; i < notes.length; i++) {
        const n = notes[i];
        const x0 = n.start * pxPerSecMini;
        if (x0 > cssW) break;
        const w = Math.max(2.0, (n.end - n.start) * pxPerSecMini);
        const normY = 1 - Math.max(0, Math.min(1, (n.pitch - loP) / spanP));
        const y = padY + normY * Math.max(1, innerH - noteH);
        ctx.fillRect(x0, y, w, noteH);
      }
      ctx.globalAlpha = 1;
    }
  }

  _moveMinimapCursor(time) {
    const cursor = this.el.hscrollPlayhead;
    if (!cursor || !this._minimapScale) return;
    const { width, total } = this._minimapScale;
    const x = Math.round(width * Math.max(0, Math.min(1, time / total)));
    cursor.style.transform = `translate3d(${x}px, 0, 0)`;
  }

  _syncHorizontalScrollbar(metrics = null) {
    const track = this.el.hscrollTrack;
    const thumb = this.el.hscrollThumb;
    const lblEl = this.el.hscrollLabel;
    if (!track || !thumb || !this.roll) return;

    const m = metrics || this.roll.getHorizontalViewMetrics();
    const trackW = track.clientWidth;
    if (trackW <= 4) return;

    // 仅在文档/切轨/缩放尺寸变化时重绘缩略图，144Hz 播放期间 0 开销
    this._renderHorizontalMinimap(m);

    const visRatio = Math.max(0.025, Math.min(1, m.visibleSec / Math.max(1, m.totalSec)));
    const thumbW = Math.max(26, Math.min(trackW, Math.round(trackW * visRatio)));
    const travel = Math.max(0, trackW - thumbW);
    const posRatio = m.maxScrollX > 1e-4 ? Math.max(0, Math.min(1, m.scrollX / m.maxScrollX)) : 0;
    const leftPx = Math.round(travel * posRatio);

    thumb.style.width = `${thumbW}px`;
    thumb.style.transform = `translate3d(${leftPx}px, 0, 0)`;

    this._minimapScale = {width:trackW, total:Math.max(1, m.totalSec)};
    this._moveMinimapCursor(this.audioEngine?.getPlayheadTime() ?? 0);

    if (lblEl) {
      const fmt = (sec) => {
        const s = Math.max(0, Math.floor(sec));
        return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
      };
      const songDur = Math.max(0, Number(this.doc?.duration || 0), Number(this.audioEngine?.refWaveformDuration || 0));
      lblEl.textContent = `${fmt(m.scrollX)} / ${fmt(songDur)}`;
    }
  }

  addNewTrackWithInstrument(inst) {
    if (!this.doc) return;
    this._pushUndoSnapshot();
    const idx = this.doc.tracks.length;
    this.doc.tracks.push({
      id: `track-${idx}-${Date.now()}`,
      name: inst.name,
      program: inst.isDrum ? 0 : inst.program,
      is_drum: Boolean(inst.isDrum),
      muted: false,
      solo: false,
      role: inst.isDrum ? "drums" : "other",
      notes: [],
      control_changes: [],
    });
    this.activeTrackIndex = idx;
    this._markDirty(true);
    this._renderTrackList();
    this._updateCountsUi();
    this.audioEngine.applyTrackInstrumentChange();
    this.audioEngine.auditionNote(inst.isDrum ? 38 : 60, 100, inst.program, inst.isDrum, 0.36);
    this.roll.centerOnTrack(this._activeTrack());
    this.showToast(`已添加乐器轨：${inst.name}`);
  }

  changeTrackInstrument(trackIdx, inst) {
    const tr = this.doc?.tracks?.[trackIdx];
    if (!tr) return;
    this._pushUndoSnapshot();
    tr.program = inst.isDrum ? 0 : inst.program;
    tr.is_drum = Boolean(inst.isDrum);
    this._markDirty(true);
    this._renderTrackList();
    this.audioEngine.applyTrackInstrumentChange();
    if (!this.audioEngine.isPlaying) {
      this.audioEngine.auditionNote(tr.is_drum ? 38 : 60, 102, tr.program, tr.is_drum, 0.38);
    }
    this.roll.requestRender();
    this.showToast(`已切换为：${inst.name}`);
  }

  deleteTrack(trackIdx) {
    if (!this.doc || !Array.isArray(this.doc.tracks)) return;
    const tr = this.doc.tracks[trackIdx];
    if (!tr) return;
    if (this.doc.tracks.length <= 1) {
      // 仅剩最后一轨时清空音符并重置为空白钢琴，防止文档变成 0 轨无法编辑
      this._pushUndoSnapshot();
      tr.notes = [];
      tr.control_changes = [];
      this.roll.selectedIds.clear();
      this._markDirty(true);
      this._renderTrackList();
      this._updateCountsUi();
      this.roll.requestRender();
      this.showToast("已清空最后一条乐器轨（Ctrl+Z 可撤销）");
      return;
    }
    this._pushUndoSnapshot();
    const removedName = tr.name;
    this.doc.tracks.splice(trackIdx, 1);
    this.activeTrackIndex = Math.max(0, Math.min(this.activeTrackIndex, this.doc.tracks.length - 1));
    this.roll.selectedIds.clear();
    this._markDirty(true);
    this._renderTrackList();
    this._updateCountsUi();
    this.audioEngine.applyTrackInstrumentChange();
    this.roll.centerOnTrack(this._activeTrack());
    this.showToast(`已删除乐器轨：${removedName}（Ctrl+Z 可撤销）`);
  }

  async togglePlay() {
    if (this.audioEngine.sfLoading) return;
    this.glide.pause();
    this.phraseDesk?.pause();
    if (this.audioEngine.isPlaying) {
      this.audioEngine.pause();
      this._syncPlayButton(false);
    } else {
      if (
        !this.audioEngine.sfLoaded &&
        this.soundfonts.length === 0 &&
        this.audioEngine.listenMode !== "audio" &&
        this.bridge &&
        typeof this.bridge.requestSoundFontRequired === "function"
      ) {
        this.bridge.requestSoundFontRequired();
        this.showToast("请先下载 MIDI 试听音源后再播放");
        return;
      }
      await this.audioEngine.play();
      this._syncPlayButton(this.audioEngine.isPlaying);
    }
  }

  stopPlayback() {
    this.audioEngine.pause();
    this._syncPlayButton(false);
  }

  _syncPlayButton(playing) {
    const button = this.el.btnPlay;
    const loading = this.audioEngine.sfLoading;
    button.disabled = loading;
    button.setAttribute("aria-busy", String(loading));
    button.classList.toggle("playing", playing && !loading);
    button.title = loading ? "正在加载音源，请稍候" : "播放 / 暂停 (Space)";
    const modeKey = loading ? "loading" : playing ? "pause" : "play";
    if (button.dataset.playMode !== modeKey) {
      button.dataset.playMode = modeKey;
      if (loading) {
        button.textContent = "加载中";
      } else {
        setIconButton(button, playing ? "pause" : "play", playing ? "暂停" : "试听", {
          extraClass: "ui-ico-sm",
        });
      }
    }
    this._syncFollowButton(this.roll?.followPlayhead ?? true);
  }

  deleteSelection() {
    const tr = this._activeTrack();
    if (!tr || this.roll.selectedIds.size === 0) return;
    const ids = Array.from(this.roll.selectedIds);
    this._pushUndoSnapshot();
    const drop = new Set(ids);
    const removedNotes = tr.notes.filter((n) => drop.has(n.id));
    if (removedNotes.length > 0) {
      this.roll.spawnDeleteAnimations(removedNotes, this.roll.getTrackColor(this.activeTrackIndex));
    }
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
      review: this.doc.review,
      agentIds: [...this.roll.agentIds],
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
    if (this.undoStack.at(-1)?.mix) {
      this.redoStack.push(this.mixer.snapshot());
      this.mixer.restore(this.undoStack.pop());
      this._updateUndoRedoButtons();
      return;
    }
    this.redoStack.push(this._captureSnapshot());
    const prev = JSON.parse(this.undoStack.pop());
    this.doc.tempo_grid = prev.tempo_grid;
    this.doc.tracks = prev.tracks;
    this.mixer.changed();
    this.audioEngine.applyTrackInstrumentChange();
    this.doc.review = prev.review || {};
    this._recalcDuration();
    this.activeTrackIndex = Math.min(prev.activeTrackIndex || 0, Math.max(0, this.doc.tracks.length - 1));
    const currentBpm = Number(this.doc.tempo_grid?.bpm) || 120;
    this.el.inputBpm.value = String(currentBpm);
    this.bridge?.setBpm?.(currentBpm);
    this.roll.agentIds = new Set(prev.agentIds);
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
    if (this.redoStack.at(-1)?.mix) {
      this.undoStack.push(this.mixer.snapshot());
      this.mixer.restore(this.redoStack.pop());
      this._updateUndoRedoButtons();
      return;
    }
    this.undoStack.push(this._captureSnapshot());
    const next = JSON.parse(this.redoStack.pop());
    this.doc.tempo_grid = next.tempo_grid;
    this.doc.tracks = next.tracks;
    this.mixer.changed();
    this.audioEngine.applyTrackInstrumentChange();
    this.doc.review = next.review || {};
    this._recalcDuration();
    this.activeTrackIndex = Math.min(next.activeTrackIndex || 0, Math.max(0, this.doc.tracks.length - 1));
    const currentBpm = Number(this.doc.tempo_grid?.bpm) || 120;
    this.el.inputBpm.value = String(currentBpm);
    this.bridge?.setBpm?.(currentBpm);
    this.roll.agentIds = new Set(next.agentIds);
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
    if (dirty && this.doc) {
      this.scorePreview.close();
      this.doc.edit_version = crypto.randomUUID();
      this.mixer.invalidate();
      this.review.refresh();
      this._scheduleUiContextSync(true);
    }
    this.isDirty = Boolean(dirty);
    this._minimapVersion = (this._minimapVersion || 0) + 1;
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
      if (res.draft_error) this.showToast("主谱已保存，乐句草稿未能写入本地");
      this.doc.file_path = res.file_path;
      this.doc.file_name = res.file_name;
      this.el.fileTitle.textContent = res.file_name;
      this.el.fileTitle.title = res.file_path;
      this.el.btnReveal.disabled = false;
      this._markDirty(false);
      this.setStatus(`已保存至 ${res.file_name} (${res.saved_at})`);
      this.showToast(`已保存 ${res.file_name}`, "check");
      return true;
    } catch (err) {
      this.showToast(`保存失败：${err.message}`);
      return false;
    }
  }

  _startClockTicker() {
    setInterval(() => this._updateClockUi(), 60);
  }

  /**
   * FL Studio 风格实时演奏律动闪烁循环：
   * 仅更新独立 GPU 合成层 (.track-play-glow) 的 opacity，零重排零重绘，停止播放时自动衰减归零休眠。
   */
  _startActivityMeterLoop() {
    let lastTs = performance.now();
    const step = (now) => {
      const dt = Math.min(0.05, Math.max(0.004, (now - lastTs) * 0.001));
      lastTs = now;

      const glowEls = this._trackGlowEls;
      if (glowEls && glowEls.length > 0) {
        const playing = this.audioEngine.isPlaying;
        const energies = playing ? this.audioEngine.getActiveTrackEnergies() : null;
        const decay = Math.exp(-dt * 11.0); // 丝滑指数余辉（~90ms 衰减常数）

        for (let i = 0; i < glowEls.length; i++) {
          const el = glowEls[i];
          if (!el) continue;
          const target = energies && i < energies.length ? energies[i] * 0.82 : 0;
          const prev = this._trackGlowLevels[i] || 0;
          let next = target > prev ? prev + (target - prev) * Math.min(1, dt * 28.0) : prev * decay;
          if (next < 0.008) next = 0;

          if (Math.abs(next - prev) >= 0.004 || (next === 0 && prev !== 0)) {
            this._trackGlowLevels[i] = next;
            el.style.opacity = next === 0 ? "0" : next.toFixed(3);
          }
        }
      }
      this.mixer.meter(now,this._trackGlowLevels);
      this._meterRafId = requestAnimationFrame(step);
    };
    this._meterRafId = requestAnimationFrame(step);
  }

  _updateClockUi() {
    const t = this.audioEngine.getPlayheadTime();
    const pos = timeline(this.doc?.tempo_grid).at(t);
    const bar = pos.bar + 1;
    const beat = pos.beat;
    const mins = Math.floor(t / 60);
    const secs = (t % 60).toFixed(1).padStart(4, "0");
    this.el.clockBar.textContent = `${String(bar).padStart(3, "0")}.${beat}`;
    this.el.clockTime.textContent = `${String(mins).padStart(2, "0")}:${secs}`;
  }

  setStatus(text) {
    this.el.statusMsg.textContent = text;
  }

  _buildUiContextPayload(includeDocument = false) {
    const payload = {
      active_track_index: this.activeTrackIndex,
      score_id: this._scoreId,
      previews: this.phraseDesk?.summary() || [],
      score_preview: this.scorePreview?.params ? {
        id: this.scorePreview.params.preview_id, name: this.scorePreview.params.name,
        listening: this.scorePreview.playback ? "B" : "A",
      } : null,
      selected_note_ids: Array.from(this.roll.selectedIds || []).map((id) => String(id)),
      playhead_sec: this.audioEngine ? this.audioEngine.getPlayheadTime() : 0,
      loop: {
        enabled: !!this.loopEnabled,
        start: Number(this.loopStart || 0),
        end: Number(this.loopEnd || 0),
      },
    };
    if (includeDocument && this.doc) {
      payload.document = this.doc;
    }
    if (this.doc) payload.mixer = this.mixer.report();
    return payload;
  }

  _scheduleUiContextSync(includeDocument = false, immediate = false) {
    this.phraseDesk?.updateTarget();
    if (!this.token) return;
    if (includeDocument) this._pendingSyncDoc = true;
    clearTimeout(this._uiSyncTimer);
    const flush = () => {
      const sendDoc = !!this._pendingSyncDoc;
      this._pendingSyncDoc = false;
      const payload = this._buildUiContextPayload(sendDoc);
      const saveDrafts = this._pendingDrafts;
      if (saveDrafts) {
        payload.drafts = this.phraseDesk?.entries() || [];
        this._pendingDrafts = false;
      }
      const body = JSON.stringify(payload);
      this._syncQueue = (this._syncQueue || Promise.resolve()).then(() => fetch(`/api/ui-context?token=${encodeURIComponent(this.token)}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Editor-Token": this.token,
        },
        body,
      })).then(async response => {
        if (!response.ok || (saveDrafts && (await response.json()).draft_error))
          throw new Error("同步失败");
      }).catch(() => {
        if (payload.score_id !== this._scoreId) return;
        if (sendDoc) this._pendingSyncDoc = true;
        if (saveDrafts) {
          this._pendingDrafts = true;
          this.showToast("草稿未能保存，将在下次同步时重试");
        }
      });
    };
    if (immediate) flush();
    else this._uiSyncTimer = setTimeout(flush, 65);
  }

  _startUiEventPolling() {
    if (!this.token || this._uiPollTimer) return;
    this._uiPollTimer = setInterval(async () => {
      if (this._uiPolling) return;
      this._uiPolling = true;
      try {
        const resp = await fetch(
          `/api/ui-events?since=${this._uiEventSeq}&token=${encodeURIComponent(this.token)}`,
          { headers: { "X-Editor-Token": this.token } }
        );
        if (!resp.ok) return;
        const data = await resp.json();
        if (!data || !data.ok) return;
        if (typeof data.latest_seq === "number" && data.latest_seq > this._uiEventSeq) {
          this._uiEventSeq = data.latest_seq;
        }
        const events = Array.isArray(data.events) ? data.events : [];
        for (const ev of events) {
          this._handleRemoteUiCommand(ev.action, ev.params || {});
        }
      } catch (_err) {
        // 忽略偶发轮询抖动
      } finally {
        this._uiPolling = false;
      }
    }, 250);
  }

  _handleRemoteUiCommand(action, params) {
    if (!this.doc || !Array.isArray(this.doc.tracks)) return;

    const version = this.doc.edit_version || this.doc.file_path || this.doc.file_name || "";
    if (params.document_version && params.document_version !== version) {
      this.showToast("乐谱已变化，请让 AI 重新读取后再应用。");
      return;
    }

    if (action === "preview_score") return this.scorePreview.show(params);
    if (action === "mix") return this.mixer.remote(params);
    if (action === "restore_held") return this.review.held.remote(params, true);
    if (action === "preview_held") return this.review.held.remote(params);
    if (action === "focus_range") {
      const tIdx = typeof params.track_index === "number" ? params.track_index : this.activeTrackIndex;
      if (tIdx >= 0 && tIdx < this.doc.tracks.length && tIdx !== this.activeTrackIndex) {
        this.activeTrackIndex = tIdx;
        this._renderTrackList();
      }
      const tr = this._activeTrack();
      const sSec = Math.max(0, Number(params.start_sec || 0));
      const eSec = Math.max(sSec + 0.05, Number(params.end_sec || sSec + 2));
      if (tr && Array.isArray(tr.notes)) {
        const hitIds = tr.notes
          .filter((n) => Number(n.start) >= sSec - 0.04 && Number(n.start) < eSec - 0.02)
          .map((n) => n.id);
        this.roll.selectedIds = new Set(hitIds);
        this.el.statusSel.textContent = `已选 ${hitIds.length} 音符`;
      }
      this.roll.scrollX = Math.max(0, sSec - 0.6);
      this.audioEngine.seek(sSec);
      this._updateClockUi();
      this.roll.requestRender();
      if (params.label) {
        this.setStatus(params.label);
        this.showToast(params.label);
      }
      return;
    }

    if (action === "add_draft_track" && params.preview) return showPhrase(this, params);
    if (action === "add_draft_track") {
      const rawNotes = Array.isArray(params.notes) ? params.notes : [];
      if (!rawNotes.length || rawNotes.some(n => !Number.isFinite(n?.start) || n.start < 0 ||
          !Number.isFinite(n.end) || n.end <= n.start)) {
        return this.showToast("草稿起止时间无效，请核对后重试。");
      }
      const snap = this._captureSnapshot();
      const newNotes = rawNotes.map((rn) => ({
        id: ++this.nextNoteId,
        pitch: Math.max(0, Math.min(127, Math.round(Number(rn.pitch ?? 60)))),
        start: rn.start,
        end: rn.end,
        velocity: Math.max(1, Math.min(127, Math.round(Number(rn.velocity || 82)))),
      })).sort((a,b) => a.start - b.start || a.pitch - b.pitch);
      const idx = this.doc.tracks.length;
      const newTrack = {
        id: `track-${idx}-${Date.now()}`,
        name: String(params.name || `AI 灵感草稿 #${idx + 1}`),
        program: Math.max(0, Math.min(127, Math.round(Number(params.program || 0)))),
        is_drum: !!params.is_drum,
        muted: false,
        solo: false,
        role: params.is_drum ? "drums" : "other",
        notes: newNotes,
        ...expression(params),
      };
      this.doc.tracks.push(newTrack);
      this.roll.selectedIds.clear();
      this.activeTrackIndex = this.doc.tracks.length - 1;
      this._commitSnapshot(snap);
      this._recalcDuration();
      this._markDirty(true);
      this._renderTrackList();
      this._updateCountsUi();
      this.roll.centerOnTrack(newTrack);
      this.roll.markAgent(newNotes);
      this.roll.requestRender();
      this._scheduleUiContextSync(true);
      this.showToast(`${params.reference ? "" : "AI 灵感草稿轨"}「${newTrack.name}」已加入（按空格试听 · Ctrl+Z 可撤销）`);
      return;
    }

    if (action === "move_notes") {
      const moved = movedTracks(this.doc.tracks, params.moves);
      if (!moved) return this.showToast("音符或目标声部已变化，请重新核对。");
      this._pushUndoSnapshot();
      this.doc.tracks = moved.tracks;
      this.activeTrackIndex = params.moves[0].target;
      this.roll.selectedIds.clear();
      this.roll.markAgent(moved.notes);
      this._markDirty(true);
      this._renderTrackList();
      this._syncTrackInspector();
      if (this.audioEngine.isPlaying) this.audioEngine.applyTrackInstrumentChange();
      this.roll.requestRender();
      this.showToast(`已调整 ${moved.notes.length} 个音的声部，Ctrl+Z 可撤销。`);
      return;
    }

    if (action === "edit_notes") {
      const tracks = editedTracks(this.doc.tracks, params.edits);
      if (!tracks) {
        this.showToast("目标音符已变化，未执行本次精修。请重新读取选区。");
        return;
      }
      this._pushUndoSnapshot();
      this.doc.tracks = tracks;
      const keys = new Set(params.edits.map(e => String(e.id)));
      this.roll.markAgent(tracks.flatMap(t => t.notes.filter(n => keys.has(String(n.id)))));
      const remaining = new Set(this._activeTrack().notes.map(n => n.id));
      for (const id of this.roll.selectedIds) if (!remaining.has(id)) this.roll.selectedIds.delete(id);
      this._recalcDuration();
      this._markDirty(true);
      this._renderTrackList();
      this._updateCountsUi();
      this.roll.requestRender();
      this._scheduleUiContextSync(true);
      this.showToast("逐音精修已应用，Ctrl+Z 可整批撤销。");
      return;
    }

    if (action === "set_program") {
      const changes = params.changes;
      if (!Array.isArray(changes) || !changes.length || !changes.every(({track, program}) =>
        Number.isInteger(track) && this.doc.tracks[track] && !this.doc.tracks[track].is_drum &&
        Number.isInteger(program) && program >= 0 && program <= 127
      )) return;
      this._pushUndoSnapshot();
      for (const {track, program, name} of changes) {
        const target = this.doc.tracks[track];
        target.program = program;
        if (name) target.name = name;
      }
      this._markDirty(true);
      this._renderTrackList();
      this.audioEngine.applyTrackInstrumentChange();
      this.roll.requestRender();
      this._scheduleUiContextSync(true);
      this.showToast("已切换乐器，按空格试听，Ctrl+Z 可撤销。");
      return;
    }

    if (action === "apply_score_patch") {
      const rawTracks = Array.isArray(params.tracks) ? params.tracks : [];
      if (!rawTracks.length) return;
      const snap = this._captureSnapshot();
      if (params.automation_only) {
        this.doc.tracks.forEach((track, i) => {
          const next = rawTracks[i];
          track.control_changes = next.control_changes;
          track.pitch_bends = next.pitch_bends;
        });
        this._commitSnapshot(snap);
        this._markDirty(true);
        this.roll.requestRender();
        this.showToast("已写入演奏曲线，Ctrl+Z 可撤销。");
        return;
      }
      const rebuilt = buildTracks(this.doc.tracks, rawTracks, () => ++this.nextNoteId);
      if (params.tempo_grid) {
        this.doc.tempo_grid = params.tempo_grid;
        this.el.inputBpm.value = String(params.tempo_grid.bpm);
        this.bridge?.setBpm?.(params.tempo_grid.bpm);
      }
      if (params.review) this.doc.review = params.review;
      this.roll.agentIds = rebuiltAgentIds(this.doc.tracks, rebuilt, this.roll.agentIds);
      this.roll.selectedIds.clear();
      this.doc.tracks = rebuilt;
      const remapped = rawTracks.findIndex(t => t.source_index === this.activeTrackIndex);
      this.activeTrackIndex = remapped >= 0 ? remapped : Math.max(0, Math.min(this.activeTrackIndex, rebuilt.length - 1));
      this._commitSnapshot(snap);
      this._recalcDuration();
      this._markDirty(true);
      this._renderTrackList();
      this._updateCountsUi();
      this._syncTrackInspector();
      this.audioEngine.applyTrackInstrumentChange();
      this.roll.requestRender();
      this._scheduleUiContextSync(true);
      this.showToast(String(params.summary || "AI 乐理精修已应用（按空格试听 · Ctrl+Z 可撤销）"));
    }
  }

  showToast(text, iconName = "") {
    const el = this.el.toast;
    if (iconName) {
      setIconButton(el, iconName, text, { extraClass: "ui-ico-sm" });
    } else {
      el.textContent = text;
    }
    el.classList.remove("hidden");
    requestAnimationFrame(() => el.classList.add("visible"));
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => {
      el.classList.remove("visible");
      setTimeout(() => el.classList.add("hidden"), 200);
    }, 2400);
  }
}

function hexToRgbaSafe(hex, alpha) {
  const h = String(hex || "#1D5FD6").replace("#", "");
  if (h.length !== 6) return `rgba(29, 95, 214, ${alpha})`;
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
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
