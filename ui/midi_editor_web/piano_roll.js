import { timeline } from "./meter.js";
/**
 * Music2Idea · 120Hz/144Hz GPU 加速 Canvas 2D Urtext 钢琴卷帘与力度/CC64 泳道
 *
 * 视觉原则：
 * - 象牙谱纸画布 (#F6F1E5)、细五线谱线 (#D7CDBA)、浓炭墨与克制古铜金 (#7B633A)
 * - Viewport Culling：只渲染当前屏幕可见时间与音高区间，万级音符丝滑满帧
 * - 鼓组轨道自动在左侧琴键显示中文+英文 GM 打击乐名称
 */

const SELECTION_INK = "#172D40";
const SELECTION_PAPER = "#FFFEF7";
const SELECTION_MS = 420;

// 深色底与纸白内框共同标记选区，起音端保留原轨色。
function drawSelectedNote(ctx, x, y, w, h, color, progress) {
  ctx.fillStyle = SELECTION_INK;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = SELECTION_PAPER;
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 1.5, y + 1.5, w - 3, h - 3);
  if (w >= 12) {
    ctx.fillStyle = color;
    ctx.fillRect(x + 2, y + 2, 3, h - 4);
  }
  if (progress < 1) {
    // 一次柔光从起音端扫过，不改变音符几何和命中范围。
    const span = w - 4;
    const center = x + 2 + span * (1.6 * progress - 0.3);
    const shine = ctx.createLinearGradient(center - span * 0.3, 0, center + span * 0.3, 0);
    shine.addColorStop(0, "rgba(208,236,248,0)");
    shine.addColorStop(0.5, "rgba(208,236,248,0.38)");
    shine.addColorStop(1, "rgba(208,236,248,0)");
    ctx.fillStyle = shine;
    ctx.fillRect(x + 2, y + 2, span, h - 4);
  }
}

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const BLACK_KEY_SET = new Set([1, 3, 6, 8, 10]);

// 高对比度、鲜明易辨的 16 色古典矿物宝石分谱色板（在象牙谱纸 #F6F1E5 上层次鲜明、一目了然）
export const TRACK_COLORS = [
  { fill: "#1D5FD6", border: "#103A8C", tint: "rgba(29, 95, 214, 0.14)", tintActive: "rgba(29, 95, 214, 0.26)", glow: "rgba(29, 95, 214, 0.42)", label: "#FFFFFF" }, // 钴蓝宝石
  { fill: "#D9383A", border: "#8F1D1F", tint: "rgba(217, 56, 58, 0.14)", tintActive: "rgba(217, 56, 58, 0.25)", glow: "rgba(217, 56, 58, 0.42)", label: "#FFFFFF" }, // 朱砂珊瑚红
  { fill: "#138A58", border: "#0A5736", tint: "rgba(19, 138, 88, 0.14)", tintActive: "rgba(19, 138, 88, 0.25)", glow: "rgba(19, 138, 88, 0.42)", label: "#FFFFFF" }, // 翡翠碧绿
  { fill: "#D97706", border: "#8F4B02", tint: "rgba(217, 119, 6, 0.15)", tintActive: "rgba(217, 119, 6, 0.27)", glow: "rgba(217, 119, 6, 0.44)", label: "#FFFFFF" }, // 琥珀明橙
  { fill: "#7C3AED", border: "#4E1FA3", tint: "rgba(124, 58, 237, 0.14)", tintActive: "rgba(124, 58, 237, 0.25)", glow: "rgba(124, 58, 237, 0.42)", label: "#FFFFFF" }, // 紫晶罗兰
  { fill: "#088395", border: "#04535E", tint: "rgba(8, 131, 149, 0.14)", tintActive: "rgba(8, 131, 149, 0.26)", glow: "rgba(8, 131, 149, 0.42)", label: "#FFFFFF" }, // 孔雀青蓝
  { fill: "#C82878", border: "#82144B", tint: "rgba(200, 40, 120, 0.14)", tintActive: "rgba(200, 40, 120, 0.25)", glow: "rgba(200, 40, 120, 0.42)", label: "#FFFFFF" }, // 玫红石榴
  { fill: "#4D8B1F", border: "#2F5910", tint: "rgba(77, 139, 31, 0.15)", tintActive: "rgba(77, 139, 31, 0.26)", glow: "rgba(77, 139, 31, 0.42)", label: "#FFFFFF" }, // 苍翠草绿
  { fill: "#E0531A", border: "#96330B", tint: "rgba(224, 83, 26, 0.14)", tintActive: "rgba(224, 83, 26, 0.26)", glow: "rgba(224, 83, 26, 0.42)", label: "#FFFFFF" }, // 烈焰赤橘
  { fill: "#3B49C8", border: "#222B82", tint: "rgba(59, 73, 200, 0.14)", tintActive: "rgba(59, 73, 200, 0.25)", glow: "rgba(59, 73, 200, 0.42)", label: "#FFFFFF" }, // 群青靛蓝
  { fill: "#0F9D8A", border: "#076357", tint: "rgba(15, 157, 138, 0.14)", tintActive: "rgba(15, 157, 138, 0.25)", glow: "rgba(15, 157, 138, 0.42)", label: "#FFFFFF" }, // 绿松青碧
  { fill: "#A82442", border: "#6E1328", tint: "rgba(168, 36, 66, 0.14)", tintActive: "rgba(168, 36, 66, 0.25)", glow: "rgba(168, 36, 66, 0.42)", label: "#FFFFFF" }, // 绯红宝石
  { fill: "#B57C00", border: "#734D00", tint: "rgba(181, 124, 0, 0.15)", tintActive: "rgba(181, 124, 0, 0.27)", glow: "rgba(181, 124, 0, 0.42)", label: "#FFFFFF" }, // 鎏金赭黄
  { fill: "#9333EA", border: "#5E199C", tint: "rgba(147, 51, 234, 0.14)", tintActive: "rgba(147, 51, 234, 0.25)", glow: "rgba(147, 51, 234, 0.42)", label: "#FFFFFF" }, // 绛紫薰衣草
  { fill: "#0284C7", border: "#03537D", tint: "rgba(2, 132, 199, 0.14)", tintActive: "rgba(2, 132, 199, 0.26)", glow: "rgba(2, 132, 199, 0.42)", label: "#FFFFFF" }, // 天穹蔚蓝
  { fill: "#B44C1E", border: "#732D0F", tint: "rgba(180, 76, 30, 0.15)", tintActive: "rgba(180, 76, 30, 0.26)", glow: "rgba(180, 76, 30, 0.42)", label: "#FFFFFF" }, // 赤陶暖棕
];

const GM_DRUM_NAMES = {
  35: "底鼓 Kick2",
  36: "底鼓 Kick",
  37: "鼓边 Rim",
  38: "军鼓 Snare",
  39: "拍手 Clap",
  40: "电军鼓 E.Snr",
  41: "低通鼓 L.Tom",
  42: "闭踩镲 Cl.HH",
  43: "高地通 H.FTom",
  44: "脚踩镲 Pd.HH",
  45: "中低通 M.Tom",
  46: "开踩镲 Op.HH",
  47: "中通鼓 M.Tom2",
  48: "中高通 H.Tom",
  49: "吊镲 Crash",
  50: "高通鼓 H.Tom2",
  51: "叮叮镲 Ride",
  52: "中国镲 China",
  53: "镲帽 Bell",
  55: "水镲 Splash",
  57: "吊镲2 Crsh2",
};

export function pitchToLabel(pitch, isDrum = false) {
  if (isDrum && GM_DRUM_NAMES[pitch]) {
    return GM_DRUM_NAMES[pitch];
  }
  const oct = Math.floor(pitch / 12) - 1;
  return `${NOTE_NAMES[pitch % 12]}${oct}`;
}

export class PianoRollRenderer {
  constructor({ rollCanvas, laneCanvas, rollContainer, laneWrap }) {
    this.rollCanvas = rollCanvas;
    this.laneCanvas = laneCanvas;
    this.rollContainer = rollContainer;
    this.laneWrap = laneWrap;
    this.ctx = rollCanvas.getContext("2d", { alpha: false });
    this.laneCtx = laneCanvas.getContext("2d", { alpha: false });

    // 布局常量
    this.KEYS_WIDTH = 72;
    this.RULER_HEIGHT = 28;
    this.MIN_PITCH = 21; // A0
    this.MAX_PITCH = 108; // C8

    // 视口与缩放状态
    this.pxPerSec = 135;
    this.rowHeight = 16;
    this.scrollX = 0; // 秒
    this.scrollY = (108 - 76) * 16; // 默认居中在 C4–C5 常用音域
    this.followPlayhead = true; // 播放时是否自动翻页跟随播放头（手动横向滚动时自动暂停，绝不抢手）

    // 编辑状态
    this.tool = "select"; // "select" | "draw" | "erase"
    this.snapBeats = 0.25; // 默认 1/16 音符（0.25 拍），0 表示自由吸附
    this.showGhost = true;
    this.showWaveform = true;
    this.laneMode = "velocity"; // "velocity" | "cc64"
    this.laneCollapsed = false;

    this.selectedIds = new Set();
    this._selectionStart = null;
    this.hoveredNoteId = null;
    this.hoveredKeyPitch = null;

    // 交互态与高性能动画池
    this._dragState = null;
    this._spacePanning = false;
    this._dirty = true;
    this._rafId = 0;
    this._width = 800;
    this._height = 460;
    this._laneWidth = 800;
    this._laneHeight = 92;

    // 优雅音符删除消散动画队列（严格预算上限，大范围删音亦满帧零卡顿）
    this._deleteAnims = [];
    this._deleteParticles = [];
    this._rightEraseTimer = null;
    this._rightEraseRing = null;

    // 外部回调
    this.callbacks = {
      getDocument: () => null,
      getActiveTrackIndex: () => 0,
      getPlayheadTime: () => 0,
      isPlaying: () => false,
      getLoopState: () => ({ enabled: false, start: 0, end: 0 }),
      getWaveformPeaks: () => ({ peaks: null, duration: 0 }),
      onSeek: () => {},
      onLoopChange: () => {},
      onSelectionChange: () => {},
      onMutateStart: () => {},
      onMutateEnd: () => {},
      onAudition: () => {},
      onZoomChange: () => {},
      onViewChange: () => {},
      onFollowChange: () => {},
      onCreateNote: () => null,
      onDeleteNotes: () => {},
    };

    this._bindEvents();
    this.resize();
    this._startLoop();
  }

  setCallbacks(cbs) {
    Object.assign(this.callbacks, cbs);
  }

  highlightSelection() {
    // 大选区和系统减少动态效果模式直接使用清晰静态样式。
    this._selectionStart = this.selectedIds.size && this.selectedIds.size <= 256 &&
      !window.matchMedia("(prefers-reduced-motion: reduce)").matches ? performance.now() : null;
    this.requestRender();
  }

  markAgent(notes) {
    this.agentIds = new Set(notes.map(n => n.id));
    this.agentSince = performance.now() - (window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 1500 : 0);
    this.requestRender();
  }

  requestRender() {
    this._dirty = true;
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.rollContainer.getBoundingClientRect();
    const nextW = Math.max(200, Math.floor(rect.width));
    const nextH = Math.max(140, Math.floor(rect.height));
    const targetRollW = Math.floor(nextW * dpr);
    const targetRollH = Math.floor(nextH * dpr);

    let resized = false;
    if (this.rollCanvas.width !== targetRollW || this.rollCanvas.height !== targetRollH) {
      this._width = nextW;
      this._height = nextH;
      this.rollCanvas.width = targetRollW;
      this.rollCanvas.height = targetRollH;
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      resized = true;
    }

    const lRect = this.laneWrap.getBoundingClientRect();
    const nextLW = Math.max(200, Math.floor(lRect.width));
    const nextLH = Math.max(0, Math.floor(lRect.height));
    if (nextLH > 0) {
      const targetLaneW = Math.floor(nextLW * dpr);
      const targetLaneH = Math.floor(nextLH * dpr);
      if (this.laneCanvas.width !== targetLaneW || this.laneCanvas.height !== targetLaneH) {
        this._laneWidth = nextLW;
        this._laneHeight = nextLH;
        this.laneCanvas.width = targetLaneW;
        this.laneCanvas.height = targetLaneH;
        this.laneCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        resized = true;
      }
    } else {
      this._laneHeight = 0;
    }

    this._clampScroll();
    if (resized) {
      // 关键：修改 canvas.width/height 会立即清空像素缓冲区为纯黑(alpha:false)，
      // 必须在同一同步帧内立刻重绘，杜绝 ResizeObserver 触发时的黑屏闪烁
      this._dirty = false;
      this._renderRoll();
      this._renderLane();
    } else {
      this.requestRender();
    }
  }

  /** 切换播放自动跟随状态；snapToPlayhead=true 时立即把视口平滑拉回播放头所在位置 */
  setFollowPlayhead(enabled, { snapToPlayhead = false } = {}) {
    const next = Boolean(enabled);
    const changed = this.followPlayhead !== next;
    this.followPlayhead = next;
    if (snapToPlayhead) {
      const playT = this.callbacks.getPlayheadTime();
      const visibleSec = Math.max(1, (this._width - this.KEYS_WIDTH) / Math.max(10, this.pxPerSec));
      const m = this.getHorizontalViewMetrics();
      this.scrollX = Math.max(0, Math.min(m.maxScrollX, playT - visibleSec * 0.22));
      this.requestRender();
    }
    if (changed && typeof this.callbacks.onFollowChange === "function") {
      this.callbacks.onFollowChange(this.followPlayhead);
    }
  }

  /** 正在播放时用户主动横向拖动/滚动/缩放，立刻暂停自动跟随，彻底杜绝播放头把滑块推回去 */
  pauseFollowIfPlaying() {
    if (this.callbacks.isPlaying() && this.followPlayhead) {
      this.setFollowPlayhead(false);
    }
  }

  /** 打开新 MIDI 或切轨时，自动垂直定位到该轨道音符的中位音高（默认保持当前横向进度，绝不把播放中的视图拽回开头） */
  centerOnTrack(track, { resetScrollX = false } = {}) {
    if (!track || !track.notes || track.notes.length === 0) {
      const midPitch = track && track.is_drum ? 43 : 64;
      this.scrollY = (this.MAX_PITCH - midPitch) * this.rowHeight - (this._height - this.RULER_HEIGHT) * 0.45;
      if (resetScrollX) this.scrollX = 0;
      this._clampScroll();
      this.requestRender();
      return;
    }
    const pitches = track.notes.map((n) => n.pitch).sort((a, b) => a - b);
    const median = pitches[Math.floor(pitches.length / 2)];
    const viewH = Math.max(100, this._height - this.RULER_HEIGHT);
    this.scrollY = (this.MAX_PITCH - median) * this.rowHeight - viewH * 0.5;
    if (resetScrollX) {
      this.scrollX = Math.max(0, Math.min(this.scrollX, Math.max(0, track.notes[0].start - 0.5)));
    }
    this._clampScroll();
    this.requestRender();
  }

  getTrackColor(trackIndex) {
    return TRACK_COLORS[trackIndex % TRACK_COLORS.length];
  }

  /**
   * 为被删除的音符触发轻量优雅的纸墨消散动画。
   * 性能优化：
   * 1. 自动执行视口剔除，屏幕外音符 0 内存分配；
   * 2. 大范围批量删除（如一次删 2000 音符）自动等距抽样至上限 140 个并关闭细粒子，确保 144Hz 满帧。
   */
  spawnDeleteAnimations(notes, trackColor = null) {
    if (!Array.isArray(notes) || notes.length === 0) return;
    const pal = trackColor || this.getTrackColor(this.callbacks.getActiveTrackIndex());
    const minVisTime = this.xToTime(this.KEYS_WIDTH);
    const maxVisTime = this.xToTime(this._width);
    const topPitch = Math.min(this.MAX_PITCH, this.yToPitch(this.RULER_HEIGHT) + 1);
    const botPitch = Math.max(this.MIN_PITCH, this.yToPitch(this._height) - 1);

    const visible = [];
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      if (!n) continue;
      if (n.end < minVisTime || n.start > maxVisTime || n.pitch < botPitch || n.pitch > topPitch) continue;
      visible.push(n);
    }
    if (visible.length === 0) return;

    const MAX_PER_BURST = 140;
    const MAX_TOTAL_ANIMS = 160;
    const MAX_PARTICLES = 160;
    const now = performance.now();
    const isBulk = visible.length > 36;
    const stride = visible.length > MAX_PER_BURST ? visible.length / MAX_PER_BURST : 1;
    const count = Math.min(visible.length, MAX_PER_BURST);

    for (let k = 0; k < count; k++) {
      const n = visible[Math.floor(k * stride)];
      if (this._deleteAnims.length >= MAX_TOTAL_ANIMS) {
        this._deleteAnims.shift();
      }
      this._deleteAnims.push({
        start: n.start,
        end: n.end,
        pitch: n.pitch,
        fill: pal.fill,
        border: pal.border,
        bornAt: now + (isBulk ? (k % 12) * 4 : 0), // 批量删除带微弱波浪级联感
        durMs: isBulk ? 210 : 250,
      });

      // 单音或小范围擦除时，释放 2~3 颗精致同色微尘墨点轻逸消散
      if (!isBulk && this._deleteParticles.length < MAX_PARTICLES) {
        const nx = this.timeToX(n.start);
        const nw = Math.max(6, (n.end - n.start) * this.pxPerSec);
        const ny = this.pitchToY(n.pitch) + this.rowHeight * 0.5;
        const pCount = Math.min(3, MAX_PARTICLES - this._deleteParticles.length);
        for (let p = 0; p < pCount; p++) {
          const frac = pCount === 1 ? 0.5 : p / (pCount - 1);
          const angle = -Math.PI * 0.25 - Math.random() * Math.PI * 0.5;
          const speed = 18 + Math.random() * 28;
          this._deleteParticles.push({
            x: nx + nw * (0.18 + frac * 0.64),
            y: ny + (Math.random() - 0.5) * (this.rowHeight * 0.45),
            vx: Math.cos(angle) * speed,
            vy: Math.sin(angle) * speed - 8,
            r: 1.5 + Math.random() * 1.4,
            fill: pal.fill,
            bornAt: now,
            durMs: 220 + Math.random() * 90,
          });
        }
      }
    }
    this.requestRender();
  }

  /** 坐标换算辅助 */
  timeToX(sec) {
    return this.KEYS_WIDTH + (sec - this.scrollX) * this.pxPerSec;
  }

  xToTime(x) {
    return Math.max(0, this.scrollX + (x - this.KEYS_WIDTH) / this.pxPerSec);
  }

  pitchToY(pitch) {
    return this.RULER_HEIGHT + (this.MAX_PITCH - pitch) * this.rowHeight - this.scrollY;
  }

  yToPitch(y) {
    const raw = this.MAX_PITCH - Math.floor((y - this.RULER_HEIGHT + this.scrollY) / this.rowHeight);
    return Math.max(this.MIN_PITCH, Math.min(this.MAX_PITCH, raw));
  }

  snapTime(sec) {
    if (!this.snapBeats || this.snapBeats <= 0) return Math.max(0, sec);
    const doc = this.callbacks.getDocument();
    const map = timeline(doc?.tempo_grid);
    const base = map.start(map.at(sec).bar);
    return Math.max(0, map.time(base + Math.round((map.quarter(sec)-base)/this.snapBeats)*this.snapBeats));
  }

  getDefaultNoteDuration() {
    const doc = this.callbacks.getDocument();
    const bpm = Math.max(20, doc?.tempo_grid?.bpm || 120);
    const beatSec = 60 / bpm;
    return this.snapBeats > 0 ? Math.max(0.08, beatSec * this.snapBeats) : Math.max(0.15, beatSec * 0.5);
  }

  _clampScroll() {
    const totalRows = this.MAX_PITCH - this.MIN_PITCH + 1;
    const totalH = totalRows * this.rowHeight;
    const viewH = Math.max(60, this._height - this.RULER_HEIGHT);
    const maxScrollY = Math.max(0, totalH - viewH);
    this.scrollY = Math.max(0, Math.min(maxScrollY, this.scrollY));
    this.scrollX = Math.max(0, this.scrollX);
  }

  _hitTestNote(x, y) {
    if (x < this.KEYS_WIDTH || y < this.RULER_HEIGHT) return null;
    const doc = this.callbacks.getDocument();
    const trIdx = this.callbacks.getActiveTrackIndex();
    const track = doc?.tracks?.[trIdx];
    if (!track) return null;

    // 逆序命中，保证后绘/上层音符优先
    for (let i = track.notes.length - 1; i >= 0; i--) {
      const n = track.notes[i];
      const nx1 = this.timeToX(n.start);
      const nx2 = Math.max(nx1 + 6, this.timeToX(n.end));
      const ny1 = this.pitchToY(n.pitch) + 1;
      const ny2 = ny1 + this.rowHeight - 2;
      if (x >= nx1 - 2 && x <= nx2 + 2 && y >= ny1 && y <= ny2) {
        const edgeThreshold = Math.min(7, (nx2 - nx1) * 0.3);
        let zone = "body";
        if (x - nx1 <= edgeThreshold) zone = "left";
        else if (nx2 - x <= edgeThreshold) zone = "right";
        return { note: n, zone };
      }
    }
    return null;
  }

  _bindEvents() {
    const canvas = this.rollCanvas;

    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && !this._isTypingTarget(e.target)) {
        this._spacePanning = true;
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        this._spacePanning = false;
      }
    });

    canvas.addEventListener("pointerdown", (e) => this._onRollPointerDown(e));
    window.addEventListener("pointermove", (e) => this._onGlobalPointerMove(e));
    window.addEventListener("pointerup", (e) => this._onGlobalPointerUp(e));
    canvas.addEventListener("dblclick", (e) => this._onRollDoubleClick(e));
    canvas.addEventListener("wheel", (e) => this._onRollWheel(e), { passive: false });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.laneCanvas.addEventListener("pointerdown", (e) => this._onLanePointerDown(e));
  }

  _isTypingTarget(target) {
    if (!target) return false;
    const tag = (target.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select";
  }

  _canvasPoint(e, targetCanvas = this.rollCanvas) {
    const rect = targetCanvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  _onRollWheel(e) {
    e.preventDefault();
    const { x, y } = this._canvasPoint(e);

    if (e.ctrlKey) {
      // 以鼠标位置为锚点水平缩放时间轴
      const anchorTime = this.xToTime(x);
      const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
      this.pxPerSec = Math.max(28, Math.min(720, this.pxPerSec * factor));
      this.scrollX = Math.max(0, anchorTime - (x - this.KEYS_WIDTH) / this.pxPerSec);
      this.callbacks.onZoomChange(Math.round((this.pxPerSec / 135) * 100));
      this.requestRender();
      return;
    }

    if (e.altKey) {
      // 垂直缩放音高行高
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      const oldH = this.rowHeight;
      this.rowHeight = Math.max(10, Math.min(32, Math.round(this.rowHeight * factor)));
      if (this.rowHeight !== oldH) {
        const relY = y - this.RULER_HEIGHT + this.scrollY;
        this.scrollY = relY * (this.rowHeight / oldH) - (y - this.RULER_HEIGHT);
        this._clampScroll();
        this.requestRender();
      }
      return;
    }

    if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
      this.pauseFollowIfPlaying();
      const m = this.getHorizontalViewMetrics();
      this.scrollX = Math.max(0, Math.min(m.maxScrollX, this.scrollX + (delta / this.pxPerSec) * 0.9));
    } else {
      this.scrollY += e.deltaY * 0.72;
    }
    this._clampScroll();
    this.requestRender();
  }

  _onRollDoubleClick(e) {
    const { x, y } = this._canvasPoint(e);
    if (x < this.KEYS_WIDTH || y < this.RULER_HEIGHT) return;
    const hit = this._hitTestNote(x, y);
    if (hit) {
      // 双击已有音符快速删除（附带优雅消散动画）
      this.spawnDeleteAnimations([hit.note]);
      this.callbacks.onDeleteNotes([hit.note.id]);
      this.selectedIds.delete(hit.note.id);
      this.callbacks.onSelectionChange(this.selectedIds);
      this.requestRender();
      return;
    }
    // 双击空白区域补音符
    const pitch = this.yToPitch(y);
    const start = this.snapTime(this.xToTime(x));
    const dur = this.getDefaultNoteDuration();
    const created = this.callbacks.onCreateNote({ pitch, start, end: start + dur, velocity: 92 });
    if (created) {
      this.selectedIds = new Set([created.id]);
      this.callbacks.onSelectionChange(this.selectedIds);
      this.callbacks.onAudition(pitch, 92);
      this.requestRender();
    }
  }

  _onRollPointerDown(e) {
    const { x, y } = this._canvasPoint(e);
    const doc = this.callbacks.getDocument();
    const track = doc?.tracks?.[this.callbacks.getActiveTrackIndex()];

    // 中键或 Space+左键拖动画布平移
    if (e.button === 1 || (e.button === 0 && this._spacePanning)) {
      this._dragState = {
        mode: "pan",
        startX: e.clientX,
        startY: e.clientY,
        origScrollX: this.scrollX,
        origScrollY: this.scrollY,
      };
      this.rollCanvas.style.cursor = "grabbing";
      return;
    }

    // FL Studio 风格右键交互：右键点音符立刻删除并滑擦连删；空白处长按 150ms 进入右键连续删除模式
    if (e.button === 2) {
      if (x < this.KEYS_WIDTH || y < this.RULER_HEIGHT || !track) return;
      this._clearRightEraseTimer();
      const hit = this._hitTestNote(x, y);
      if (hit) {
        this._dragState = {
          mode: "rightErase",
          active: true,
          startedMutate: true,
          erased: new Set([hit.note.id]),
          curX: x,
          curY: y,
        };
        this.callbacks.onMutateStart();
        this.spawnDeleteAnimations([hit.note]);
        this.callbacks.onDeleteNotes([hit.note.id], { silentHistory: true });
        this.selectedIds.delete(hit.note.id);
        this.callbacks.onSelectionChange(this.selectedIds);
        this.rollCanvas.style.cursor = "not-allowed";
        this.requestRender();
        return;
      }

      // 空白处按下右键：等待长按 150ms 激活右键擦除模式（并绘制柔和的激活指示环）
      const holdState = {
        mode: "rightErase",
        active: false,
        startedMutate: false,
        erased: new Set(),
        startX: x,
        startY: y,
        curX: x,
        curY: y,
      };
      this._dragState = holdState;
      this._rightEraseTimer = setTimeout(() => {
        if (this._dragState === holdState && !holdState.active) {
          holdState.active = true;
          this._rightEraseRing = { x: holdState.curX, y: holdState.curY, bornAt: performance.now(), durMs: 260 };
          this.rollCanvas.style.cursor = "not-allowed";
          // 激活瞬间立刻检测当前光标下是否有音符
          const hitNow = this._hitTestNote(holdState.curX, holdState.curY);
          if (hitNow && !holdState.erased.has(hitNow.note.id)) {
            this.callbacks.onMutateStart();
            holdState.startedMutate = true;
            holdState.erased.add(hitNow.note.id);
            this.spawnDeleteAnimations([hitNow.note]);
            this.callbacks.onDeleteNotes([hitNow.note.id], { silentHistory: true });
            this.selectedIds.delete(hitNow.note.id);
            this.callbacks.onSelectionChange(this.selectedIds);
          }
          this.requestRender();
        }
      }, 150);
      return;
    }

    // 1. 顶部时间标尺：点击定位播放头，Shift+拖拽设定 A-B 循环区间
    if (y < this.RULER_HEIGHT && x >= this.KEYS_WIDTH) {
      const t = this.xToTime(x);
      if (e.shiftKey) {
        const snapped = this.snapTime(t);
        this._dragState = { mode: "loop", anchorTime: snapped };
        this.callbacks.onLoopChange(true, snapped, snapped);
      } else {
        this._dragState = { mode: "scrub" };
        this.callbacks.onSeek(t);
      }
      this.requestRender();
      return;
    }

    // 2. 左侧钢琴键盘：点击即发声试听
    if (x < this.KEYS_WIDTH && y >= this.RULER_HEIGHT) {
      const pitch = this.yToPitch(y);
      this.hoveredKeyPitch = pitch;
      this.callbacks.onAudition(pitch, 100);
      this._dragState = { mode: "pianoKey", lastPitch: pitch };
      this.requestRender();
      return;
    }

    if (!track) return;

    // 3. 橡皮擦模式
    if (this.tool === "erase") {
      const hit = this._hitTestNote(x, y);
      this._dragState = { mode: "erase", erased: new Set() };
      if (hit) {
        this.callbacks.onMutateStart();
        this._dragState.startedMutate = true;
        this._dragState.erased.add(hit.note.id);
        this.spawnDeleteAnimations([hit.note]);
        this.callbacks.onDeleteNotes([hit.note.id], { silentHistory: true });
        this.selectedIds.delete(hit.note.id);
        this.callbacks.onSelectionChange(this.selectedIds);
      }
      this.requestRender();
      return;
    }

    // 4. 画笔模式：按下创建音符并向右拉伸时值
    if (this.tool === "draw") {
      const pitch = this.yToPitch(y);
      const start = this.snapTime(this.xToTime(x));
      const dur = this.getDefaultNoteDuration();
      this.callbacks.onMutateStart();
      const created = this.callbacks.onCreateNote(
        { pitch, start, end: start + dur, velocity: 92 },
        { silentHistory: true }
      );
      if (created) {
        this.selectedIds = new Set([created.id]);
        this.callbacks.onSelectionChange(this.selectedIds);
        this.callbacks.onAudition(pitch, 92);
        this._dragState = {
          mode: "drawNote",
          note: created,
          anchorStart: start,
          lastPitch: pitch,
        };
      }
      this.requestRender();
      return;
    }

    // 5. 选择 / 编辑模式
    const hit = this._hitTestNote(x, y);
    if (hit) {
      const { note, zone } = hit;
      if (e.shiftKey || e.ctrlKey || e.metaKey) {
        if (this.selectedIds.has(note.id)) this.selectedIds.delete(note.id);
        else this.selectedIds.add(note.id);
      } else if (!this.selectedIds.has(note.id)) {
        this.selectedIds = new Set([note.id]);
      }
      this.callbacks.onSelectionChange(this.selectedIds);
      this.callbacks.onAudition(note.pitch, note.velocity);
      if (this.selectedIds.has(note.id)) this.highlightSelection();

      const snapshot = [];
      for (const n of track.notes) {
        if (this.selectedIds.has(n.id)) {
          snapshot.push({ note: n, origStart: n.start, origEnd: n.end, origPitch: n.pitch });
        }
      }
      this._dragState = {
        mode: zone === "left" ? "resizeLeft" : zone === "right" ? "resizeRight" : "moveNotes",
        startX: x,
        startY: y,
        startTime: this.xToTime(x),
        startPitch: this.yToPitch(y),
        lastAuditionPitch: note.pitch,
        items: snapshot,
        mutated: false,
      };
      this.requestRender();
      return;
    }

    // 空白区域：拖拽框选
    if (!e.shiftKey && !e.ctrlKey) {
      this.selectedIds.clear();
      this.callbacks.onSelectionChange(this.selectedIds);
    }
    this._dragState = {
      mode: "marquee",
      x0: x,
      y0: y,
      x1: x,
      y1: y,
      baseSelection: new Set(this.selectedIds),
    };
    this.requestRender();
  }

  _onLanePointerDown(e) {
    if (this.laneCollapsed) return;
    const { x, y } = this._canvasPoint(e, this.laneCanvas);
    if (x < this.KEYS_WIDTH) return;
    if (this.laneMode === "velocity") {
      this.callbacks.onMutateStart();
      this._dragState = { mode: "velocityPaint", mutated: true };
      this._applyVelocityPaint(x, y);
      this.requestRender();
    }
  }

  _applyVelocityPaint(x, y) {
    const doc = this.callbacks.getDocument();
    const track = doc?.tracks?.[this.callbacks.getActiveTrackIndex()];
    if (!track || !this._laneHeight) return;

    const vel = Math.max(1, Math.min(127, Math.round((1 - y / this._laneHeight) * 127)));
    const hasSelection = this.selectedIds.size > 0;
    const hitRadius = 10;

    for (const n of track.notes) {
      if (hasSelection && !this.selectedIds.has(n.id)) continue;
      const nx = this.timeToX(n.start);
      if (Math.abs(nx - x) <= hitRadius) {
        n.velocity = vel;
      }
    }
  }

  _onGlobalPointerMove(e) {
    const pt = this._canvasPoint(e);

    if (!this._dragState) {
      // 更新悬停光标与音符高亮
      const prevHover = this.hoveredNoteId;
      const hit = this._hitTestNote(pt.x, pt.y);
      this.hoveredNoteId = hit ? hit.note.id : null;
      if (pt.y < this.RULER_HEIGHT && pt.x >= this.KEYS_WIDTH) {
        this.rollCanvas.style.cursor = "ew-resize";
      } else if (pt.x < this.KEYS_WIDTH && pt.y >= this.RULER_HEIGHT) {
        this.rollCanvas.style.cursor = "pointer";
      } else if (this.tool === "draw") {
        this.rollCanvas.style.cursor = "crosshair";
      } else if (this.tool === "erase") {
        this.rollCanvas.style.cursor = "not-allowed";
      } else if (hit && (hit.zone === "left" || hit.zone === "right")) {
        this.rollCanvas.style.cursor = "ew-resize";
      } else if (hit) {
        this.rollCanvas.style.cursor = "grab";
      } else {
        this.rollCanvas.style.cursor = "default";
      }
      if (prevHover !== this.hoveredNoteId) this.requestRender();
      return;
    }

    const st = this._dragState;

    if (st.mode === "pan") {
      const dx = e.clientX - st.startX;
      const dy = e.clientY - st.startY;
      if (Math.abs(dx) > 2) {
        this.pauseFollowIfPlaying();
      }
      const m = this.getHorizontalViewMetrics();
      this.scrollX = Math.max(0, Math.min(m.maxScrollX, st.origScrollX - dx / this.pxPerSec));
      this.scrollY = st.origScrollY - dy;
      this._clampScroll();
      this.requestRender();
      return;
    }

    if (st.mode === "scrub") {
      this.callbacks.onSeek(this.xToTime(pt.x));
      this.requestRender();
      return;
    }

    if (st.mode === "loop") {
      const t = this.snapTime(this.xToTime(pt.x));
      const s = Math.min(st.anchorTime, t);
      const en = Math.max(st.anchorTime, t);
      this.callbacks.onLoopChange(en - s > 0.05, s, en);
      this.requestRender();
      return;
    }

    if (st.mode === "pianoKey") {
      const p = this.yToPitch(pt.y);
      if (p !== st.lastPitch) {
        st.lastPitch = p;
        this.hoveredKeyPitch = p;
        this.callbacks.onAudition(p, 100);
        this.requestRender();
      }
      return;
    }

    if (st.mode === "rightErase") {
      st.curX = pt.x;
      st.curY = pt.y;
      if (!st.active) {
        // 按住右键拖动超过 6px 也直接切入 FL Studio 滑擦删除模式，手势零迟滞
        if (Math.hypot(pt.x - st.startX, pt.y - st.startY) >= 6) {
          this._clearRightEraseTimer();
          st.active = true;
          this._rightEraseRing = { x: pt.x, y: pt.y, bornAt: performance.now(), durMs: 220 };
          this.rollCanvas.style.cursor = "not-allowed";
        } else {
          return;
        }
      }
      const hit = this._hitTestNote(pt.x, pt.y);
      if (hit && !st.erased.has(hit.note.id)) {
        if (!st.startedMutate) {
          this.callbacks.onMutateStart();
          st.startedMutate = true;
        }
        st.erased.add(hit.note.id);
        this.spawnDeleteAnimations([hit.note]);
        this.callbacks.onDeleteNotes([hit.note.id], { silentHistory: true });
        this.selectedIds.delete(hit.note.id);
        this.callbacks.onSelectionChange(this.selectedIds);
      }
      this.requestRender();
      return;
    }

    if (st.mode === "erase") {
      const hit = this._hitTestNote(pt.x, pt.y);
      if (hit && !st.erased.has(hit.note.id)) {
        if (!st.startedMutate) {
          this.callbacks.onMutateStart();
          st.startedMutate = true;
        }
        st.erased.add(hit.note.id);
        this.spawnDeleteAnimations([hit.note]);
        this.callbacks.onDeleteNotes([hit.note.id], { silentHistory: true });
        this.selectedIds.delete(hit.note.id);
        this.callbacks.onSelectionChange(this.selectedIds);
        this.requestRender();
      }
      return;
    }

    if (st.mode === "drawNote") {
      const curTime = this.snapTime(this.xToTime(pt.x));
      const curPitch = this.yToPitch(pt.y);
      const minDur = Math.max(0.05, this.getDefaultNoteDuration() * 0.5);
      st.note.end = Math.max(st.anchorStart + minDur, curTime);
      if (curPitch !== st.lastPitch) {
        st.note.pitch = curPitch;
        st.lastPitch = curPitch;
        this.callbacks.onAudition(curPitch, st.note.velocity);
      }
      this.requestRender();
      return;
    }

    if (st.mode === "moveNotes") {
      if (!st.mutated && (Math.abs(pt.x - st.startX) > 2 || Math.abs(pt.y - st.startY) > 2)) {
        this.callbacks.onMutateStart();
        st.mutated = true;
      }
      if (!st.mutated) return;

      const rawDt = this.xToTime(pt.x) - st.startTime;
      const dp = this.yToPitch(pt.y) - st.startPitch;
      const lead = st.items[0];
      const snappedLeadStart = e.altKey ? Math.max(0, lead.origStart + rawDt) : this.snapTime(lead.origStart + rawDt);
      const dt = snappedLeadStart - lead.origStart;

      for (const item of st.items) {
        const dur = item.origEnd - item.origStart;
        const nextStart = Math.max(0, item.origStart + dt);
        item.note.start = round4(nextStart);
        item.note.end = round4(nextStart + dur);
        item.note.pitch = Math.max(this.MIN_PITCH, Math.min(this.MAX_PITCH, item.origPitch + dp));
      }

      const newLeadPitch = lead.note.pitch;
      if (newLeadPitch !== st.lastAuditionPitch) {
        st.lastAuditionPitch = newLeadPitch;
        this.callbacks.onAudition(newLeadPitch, lead.note.velocity);
      }
      this.requestRender();
      return;
    }

    if (st.mode === "resizeRight" || st.mode === "resizeLeft") {
      if (!st.mutated && Math.abs(pt.x - st.startX) > 2) {
        this.callbacks.onMutateStart();
        st.mutated = true;
      }
      if (!st.mutated) return;

      const curT = e.altKey ? this.xToTime(pt.x) : this.snapTime(this.xToTime(pt.x));
      const dt = curT - (e.altKey ? st.startTime : this.snapTime(st.startTime));

      for (const item of st.items) {
        if (st.mode === "resizeRight") {
          item.note.end = round4(Math.max(item.note.start + 0.03, item.origEnd + dt));
        } else {
          const nextS = Math.max(0, Math.min(item.origEnd - 0.03, item.origStart + dt));
          item.note.start = round4(nextS);
        }
      }
      this.requestRender();
      return;
    }

    if (st.mode === "marquee") {
      st.x1 = pt.x;
      st.y1 = pt.y;
      const rx1 = Math.min(st.x0, st.x1);
      const rx2 = Math.max(st.x0, st.x1);
      const ry1 = Math.min(st.y0, st.y1);
      const ry2 = Math.max(st.y0, st.y1);

      const doc = this.callbacks.getDocument();
      const track = doc?.tracks?.[this.callbacks.getActiveTrackIndex()];
      const nextSel = new Set(st.baseSelection);
      if (track) {
        for (const n of track.notes) {
          const nx1 = this.timeToX(n.start);
          const nx2 = Math.max(nx1 + 4, this.timeToX(n.end));
          const ny1 = this.pitchToY(n.pitch);
          const ny2 = ny1 + this.rowHeight;
          if (nx2 >= rx1 && nx1 <= rx2 && ny2 >= ry1 && ny1 <= ry2) {
            nextSel.add(n.id);
          }
        }
      }
      this.selectedIds = nextSel;
      this.callbacks.onSelectionChange(this.selectedIds);
      this.requestRender();
      return;
    }

    if (st.mode === "velocityPaint") {
      const lp = this._canvasPoint(e, this.laneCanvas);
      this._applyVelocityPaint(lp.x, lp.y);
      this.requestRender();
    }
  }

  _clearRightEraseTimer() {
    if (this._rightEraseTimer) {
      clearTimeout(this._rightEraseTimer);
      this._rightEraseTimer = null;
    }
  }

  _onGlobalPointerUp() {
    this._clearRightEraseTimer();
    if (!this._dragState) return;
    const st = this._dragState;
    this._dragState = null;
    if (st.mode === "marquee" || st.mode === "drawNote") this.highlightSelection();
    this.hoveredKeyPitch = null;
    this.rollCanvas.style.cursor = "default";

    if (
      st.mutated ||
      st.mode === "drawNote" ||
      ((st.mode === "erase" || st.mode === "rightErase") && st.startedMutate)
    ) {
      this.callbacks.onMutateEnd();
    }
    this.requestRender();
  }

  getHorizontalViewMetrics() {
    const doc = this.callbacks.getDocument();
    const viewW = Math.max(80, this._width - this.KEYS_WIDTH);
    const visibleSec = viewW / Math.max(10, this.pxPerSec);
    const wfDur = Number(this.callbacks.getWaveformPeaks?.()?.duration || 0);
    const docDur = Math.max(8, Number(doc?.duration || 0), wfDur);
    // 固定以全曲总时长 + 尾留白为基准轴，拖拽缩略图/滑块时坐标轴绝对稳定不抖动
    const totalSec = Math.max(docDur + 4, visibleSec);
    const maxScrollX = Math.max(0, totalSec - visibleSec);
    const clampedScrollX = Math.max(0, Math.min(maxScrollX, this.scrollX));
    return { scrollX: clampedScrollX, visibleSec, totalSec, maxScrollX };
  }

  _startLoop() {
    const tick = () => {
      const playing = this.callbacks.isPlaying();
      if (playing) {
        // 仅在启用自动跟随时才在播放头临近视口边界时自动翻页；用户手动拖拽滑块/滚轮期间绝不反推！
        if (this.followPlayhead) {
          const playT = this.callbacks.getPlayheadTime();
          const px = this.timeToX(playT);
          const m = this.getHorizontalViewMetrics();
          if (px > this._width - 48) {
            this.scrollX = Math.max(0, Math.min(m.maxScrollX, playT - (this._width - this.KEYS_WIDTH) * 0.22 / this.pxPerSec));
          } else if (px < this.KEYS_WIDTH) {
            this.scrollX = Math.max(0, Math.min(m.maxScrollX, playT - 0.5));
          }
        }
        this._dirty = true;
      }

      const hasActiveAnims =
        this._deleteAnims.length > 0 ||
        this._deleteParticles.length > 0 ||
        this._rightEraseRing !== null ||
        (this._dragState && this._dragState.mode === "rightErase" && this._dragState.active);
      if (hasActiveAnims) {
        this._dirty = true;
      }

      if (this._dirty || this._selectionStart !== null) {
        const updateView = this._dirty;
        this._dirty = false;
        const start = performance.now();
        const progress = this._selectionStart === null || !this.selectedIds.size
          ? 1 : Math.min(1, (start - this._selectionStart) / SELECTION_MS);
        this._renderRoll(progress);
        if (progress >= 1) this._selectionStart = null;
        // 慢帧提前收尾，下一帧清除扫光。纯选区动画无需重画力度栏和滚动条。
        else if (performance.now() - start > 12) this._selectionStart = start - SELECTION_MS;
        if (updateView) {
          this._renderLane();
          this.callbacks.onViewChange?.(this.getHorizontalViewMetrics());
        }
      }
      if (this.agentIds?.size && performance.now()-this.agentSince < 1500) this.requestRender();
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _renderRoll(selectionProgress = 1) {
    const ctx = this.ctx;
    const W = this._width;
    const H = this._height;
    const KW = this.KEYS_WIDTH;
    const RH = this.RULER_HEIGHT;

    const doc = this.callbacks.getDocument();
    const tracks = doc?.tracks || [];
    const activeIdx = this.callbacks.getActiveTrackIndex();
    const activeTrack = tracks[activeIdx] || null;
    const bpm = Math.max(20, doc?.tempo_grid?.bpm || 120);
    const bpb = Math.max(1, doc?.tempo_grid?.beats_per_bar || 4);
    const secPerBeat = 60 / bpm;

    // 1. 象牙谱纸背景
    ctx.fillStyle = "#F6F1E5";
    ctx.fillRect(0, 0, W, H);

    const minVisTime = this.xToTime(KW);
    const maxVisTime = this.xToTime(W);
    const topPitch = Math.min(this.MAX_PITCH, this.yToPitch(RH) + 1);
    const botPitch = Math.max(this.MIN_PITCH, this.yToPitch(H) - 1);

    // 2. 水平音高行带与淡五线谱线
    ctx.save();
    ctx.beginPath();
    ctx.rect(KW, RH, W - KW, H - RH);
    ctx.clip();

    for (let p = botPitch; p <= topPitch; p++) {
      const y = this.pitchToY(p);
      if (BLACK_KEY_SET.has(p % 12)) {
        ctx.fillStyle = "rgba(215, 205, 186, 0.34)";
        ctx.fillRect(KW, y, W - KW, this.rowHeight);
      } else if (p % 12 === 0) {
        // C 音行微暖提亮，帮助肉眼快速锚定八度
        ctx.fillStyle = "rgba(251, 248, 240, 0.72)";
        ctx.fillRect(KW, y, W - KW, this.rowHeight);
      }

      ctx.strokeStyle = p % 12 === 0 ? "rgba(181, 170, 148, 0.78)" : "rgba(215, 205, 186, 0.45)";
      ctx.lineWidth = p % 12 === 0 ? 1 : 0.75;
      ctx.beginPath();
      ctx.moveTo(KW, y + this.rowHeight - 0.5);
      ctx.lineTo(W, y + this.rowHeight - 0.5);
      ctx.stroke();
    }

    // 3. 原声波形淡墨水印底图（已绑定原声且开启时显示，帮助对齐音符起止点）
    if (this.showWaveform) {
      const { peaks, duration } = this.callbacks.getWaveformPeaks();
      if (peaks && peaks.length > 0 && duration > 0) {
        const midY = RH + (H - RH) * 0.5;
        const maxAmpH = (H - RH) * 0.42;
        ctx.fillStyle = "rgba(123, 99, 58, 0.11)";
        const bucketDur = duration / peaks.length;
        const startIdx = Math.max(0, Math.floor(minVisTime / bucketDur));
        const endIdx = Math.min(peaks.length - 1, Math.ceil(maxVisTime / bucketDur));
        const barW = Math.max(1.2, bucketDur * this.pxPerSec);
        for (let i = startIdx; i <= endIdx; i++) {
          const amp = peaks[i];
          if (amp < 0.015) continue;
          const bx = this.timeToX(i * bucketDur);
          const bh = amp * maxAmpH;
          ctx.fillRect(bx, midY - bh, barW, bh * 2);
        }
      }
    }

    // 4. 垂直小节线、拍线与细分吸附线
    const subDiv = this.snapBeats > 0 ? this.snapBeats : 0.5;
    const minSubPx = subDiv * secPerBeat * this.pxPerSec;
    const drawSub = minSubPx >= 10;

    const map = timeline(doc?.tempo_grid);
    const firstBar = map.at(minVisTime).bar;
    const lastBar = map.at(maxVisTime).bar;
    for (let bar = firstBar; bar <= lastBar; bar++) {
      const start = map.start(bar), end = map.start(bar+1);
      const {unit} = map.at(map.time(start));
      for (let q = start; q < end - 1e-7; q += unit) {
        const bx = Math.round(this.timeToX(map.time(q))) + 0.5;
        const isBar = q === start;
        ctx.strokeStyle = isBar ? "rgba(107, 98, 82, 0.62)" : "rgba(181, 170, 148, 0.52)";
        ctx.lineWidth = isBar ? 1.2 : 0.85;
        ctx.beginPath();
        ctx.moveTo(bx, RH);
        ctx.lineTo(bx, H);
        ctx.stroke();

        if (drawSub && subDiv < unit) {
          ctx.strokeStyle = "rgba(215, 205, 186, 0.36)";
          ctx.lineWidth = 0.7;
          for (let s = subDiv; s < Math.min(unit, end-q) - 1e-7; s += subDiv) {
            const sx = Math.round(this.timeToX(map.time(q+s))) + 0.5;
            if (sx > KW && sx < W) {
              ctx.beginPath();
              ctx.moveTo(sx, RH);
              ctx.lineTo(sx, H);
              ctx.stroke();
            }
          }
        }
      }
    }

    // 5. A-B 循环区间轻淡底纱
    const loop = this.callbacks.getLoopState();
    if (loop.enabled && loop.end > loop.start + 0.05) {
      const lx1 = Math.max(KW, this.timeToX(loop.start));
      const lx2 = Math.min(W, this.timeToX(loop.end));
      if (lx2 > lx1) {
        ctx.fillStyle = "rgba(123, 99, 58, 0.09)";
        ctx.fillRect(lx1, RH, lx2 - lx1, H - RH);
      }
    }

    // 6. Ghost Notes（其他轨退居柔和低饱和淡墨影层，保留微弱色相提示但绝不喧宾夺主）
    if (this.showGhost) {
      for (let ti = 0; ti < tracks.length; ti++) {
        if (ti === activeIdx) continue;
        const tr = tracks[ti];
        if (tr.muted) continue;
        const pal = this.getTrackColor(ti);
        const mutedRgb = blendHex(pal.fill, "#8E8474", 0.62);
        ctx.fillStyle = `rgba(${mutedRgb[0]}, ${mutedRgb[1]}, ${mutedRgb[2]}, 0.16)`;
        ctx.strokeStyle = `rgba(${mutedRgb[0]}, ${mutedRgb[1]}, ${mutedRgb[2]}, 0.30)`;
        ctx.lineWidth = 0.75;
        for (const n of tr.notes) {
          if (n.end < minVisTime || n.start > maxVisTime || n.pitch < botPitch || n.pitch > topPitch) continue;
          const nx = this.timeToX(n.start);
          const nw = Math.max(3, (n.end - n.start) * this.pxPerSec);
          const ny = this.pitchToY(n.pitch) + 2;
          const nh = Math.max(3, this.rowHeight - 4);
          ctx.fillRect(nx, ny, nw, nh);
          ctx.strokeRect(nx + 0.5, ny + 0.5, Math.max(1, nw - 1), Math.max(1, nh - 1));
        }
      }
    }

    // 7. 当前激活轨道音符块（全饱和浮雕级对比度，一眼与背景其他轨彻底拉开层次）
    if (activeTrack) {
      const pal = this.getTrackColor(activeIdx);
      const isTrackMuted = Boolean(activeTrack.muted);
      ctx.font = `700 ${Math.min(11, Math.max(9, this.rowHeight - 5))}px "Cascadia Mono", "Consolas", monospace`;
      ctx.textBaseline = "middle";

      for (const n of activeTrack.notes) {
        if (n.end < minVisTime || n.start > maxVisTime || n.pitch < botPitch || n.pitch > topPitch) continue;
        const nx = this.timeToX(n.start);
        const nw = Math.max(6, (n.end - n.start) * this.pxPerSec);
        const ny = this.pitchToY(n.pitch) + 0.5;
        const nh = Math.max(5, this.rowHeight - 1);
        const isSel = this.selectedIds.has(n.id);
        const isHover = this.hoveredNoteId === n.id;

        // 轻量立体投影底边（零 shadowBlur 开销，显著强化本轨浮雕感）
        if (!isTrackMuted) {
          ctx.fillStyle = "rgba(23, 21, 18, 0.24)";
          ctx.fillRect(nx + 1, ny + nh, nw, 1.5);
        }

        if (isSel) {
          drawSelectedNote(ctx, nx, ny, nw, nh, pal.fill, selectionProgress);
        } else {
          // 本轨保持 0.92~1.0 全饱和度，仅通过微幅明度/光泽体现力度，不再变灰变淡
          const baseAlpha = isTrackMuted ? 0.45 : 0.92 + (Math.max(1, Math.min(127, n.velocity)) / 127) * 0.08;
          ctx.fillStyle = hexToRgba(pal.fill, baseAlpha);
          if (this.agentIds?.has(n.id)) {
            const phase = Math.min(1, (performance.now() - this.agentSince) / 1500);
            const shift = (1-phase) * nw;
            const color = ctx.createLinearGradient(nx-shift,ny,nx+nw+shift,ny+nh);
            color.addColorStop(0, "#237775");
            color.addColorStop(0.45, "#6057ae");
            color.addColorStop(0.72, "#a44f7b");
            color.addColorStop(1, "#ac7329");
            ctx.fillStyle = color;
          }
          ctx.fillRect(nx, ny, nw, nh);

          // 顶部柔和亮边 + 左侧 3.5px 鲜明起音标尺
          ctx.fillStyle = "rgba(255, 255, 255, 0.34)";
          ctx.fillRect(nx + 1, ny + 1, Math.max(1, nw - 2), 1.5);
          ctx.fillStyle = "rgba(255, 255, 255, 0.68)";
          ctx.fillRect(nx + 1, ny + 1, 3, Math.max(1, nh - 2));

          // 炭墨锐利外框，彻底压住任何背景网格与 Ghost 音符
          ctx.strokeStyle = isHover ? "#F59E0B" : "#171512";
          ctx.lineWidth = isHover ? 1.8 : 1.35;
          ctx.strokeRect(nx + 0.5, ny + 0.5, Math.max(1, nw - 1), Math.max(1, nh - 1));
        }

        // 宽度足够时绘制高对比音名/鼓件标注
        if (nw >= 26 && this.rowHeight >= 13) {
          ctx.fillStyle = isSel ? SELECTION_PAPER : this.agentIds?.has(n.id) ? "#fff" : pal.label;
          ctx.save();
          ctx.beginPath();
          ctx.rect(nx + 5, ny, nw - 7, nh);
          ctx.clip();
          ctx.fillText(pitchToLabel(n.pitch, activeTrack.is_drum), nx + 6, ny + nh * 0.52);
          ctx.restore();
        }
      }
    }

    // 7.5 优雅的音符删除消散动画与右键擦除指示环（全路径轻量批绘，大范围零卡顿）
    this._renderDeleteEffects(ctx);

    // 8. 框选矩形
    if (this._dragState && this._dragState.mode === "marquee") {
      const { x0, y0, x1, y1 } = this._dragState;
      const rx = Math.min(x0, x1);
      const ry = Math.min(y0, y1);
      const rw = Math.abs(x1 - x0);
      const rh = Math.abs(y1 - y0);
      ctx.fillStyle = "rgba(123, 99, 58, 0.14)";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = "#7B633A";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.2;
      ctx.strokeRect(rx + 0.5, ry + 0.5, rw, rh);
      ctx.setLineDash([]);
    }

    // 9. 实时朱砂红播放头指针
    const playT = this.callbacks.getPlayheadTime();
    const playX = Math.round(this.timeToX(playT)) + 0.5;
    if (playX >= KW && playX <= W) {
      ctx.strokeStyle = "#9B3B2B";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(playX, RH);
      ctx.lineTo(playX, H);
      ctx.stroke();
    }
    ctx.restore();

    // 10. 顶部时间标尺
    ctx.fillStyle = "#EFE8D8";
    ctx.fillRect(KW, 0, W - KW, RH);
    ctx.strokeStyle = "#B5AA94";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, RH - 0.5);
    ctx.lineTo(W, RH - 0.5);
    ctx.stroke();

    // 循环高亮条
    if (loop.enabled && loop.end > loop.start + 0.05) {
      const lx1 = Math.max(KW, this.timeToX(loop.start));
      const lx2 = Math.min(W, this.timeToX(loop.end));
      if (lx2 > lx1) {
        ctx.fillStyle = "rgba(123, 99, 58, 0.34)";
        ctx.fillRect(lx1, 0, lx2 - lx1, 6);
      }
    }

    ctx.fillStyle = "#322E27";
    ctx.font = `600 10.5px "Cascadia Mono", "Consolas", monospace`;
    ctx.textBaseline = "middle";
    const barPx = bpb * secPerBeat * this.pxPerSec;
    const barStep = barPx < 36 ? 4 : barPx < 64 ? 2 : 1;
    for (let bar = firstBar; bar <= lastBar; bar++) {
      if (bar % barStep) continue;
      const t = map.time(map.start(bar));
      const bx = this.timeToX(t);
      if (bx < KW - 20 || bx > W) continue;
      ctx.strokeStyle = "#6B6252";
      ctx.beginPath();
      ctx.moveTo(Math.round(bx) + 0.5, RH - 9);
      ctx.lineTo(Math.round(bx) + 0.5, RH);
      ctx.stroke();
      ctx.fillStyle = "#171512";
      ctx.fillText(`${bar + 1}`, bx + 4, 11);
      if (barPx >= 88) {
        ctx.fillStyle = "#8E8472";
        ctx.fillText(formatShortSec(t), bx + 4, 22);
      }
    }

    // 标尺播放头三角游标
    if (playX >= KW && playX <= W) {
      ctx.fillStyle = "#9B3B2B";
      ctx.beginPath();
      ctx.moveTo(playX - 5.5, RH - 10);
      ctx.lineTo(playX + 5.5, RH - 10);
      ctx.lineTo(playX, RH);
      ctx.closePath();
      ctx.fill();
    }

    // 11. 左侧钢琴琴键 / 鼓件标尺
    ctx.fillStyle = "#FBF8F0";
    ctx.fillRect(0, RH, KW, H - RH);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, RH, KW, H - RH);
    ctx.clip();

    const isDrum = Boolean(activeTrack?.is_drum);
    ctx.font = `600 ${Math.min(10.5, Math.max(8.5, this.rowHeight - 5))}px "Georgia", "Noto Serif SC", serif`;
    ctx.textBaseline = "middle";

    for (let p = botPitch; p <= topPitch; p++) {
      const y = this.pitchToY(p);
      const isBlack = BLACK_KEY_SET.has(p % 12);
      const isHot = this.hoveredKeyPitch === p;

      if (isDrum) {
        ctx.fillStyle = isHot ? "#EBE2CD" : GM_DRUM_NAMES[p] ? "#F6F1E5" : "#FBF8F0";
        ctx.fillRect(0, y, KW, this.rowHeight);
        ctx.strokeStyle = "#D7CDBA";
        ctx.beginPath();
        ctx.moveTo(0, y + this.rowHeight - 0.5);
        ctx.lineTo(KW, y + this.rowHeight - 0.5);
        ctx.stroke();
        if (GM_DRUM_NAMES[p] || this.rowHeight >= 15) {
          ctx.fillStyle = GM_DRUM_NAMES[p] ? "#171512" : "#8E8472";
          ctx.fillText(pitchToLabel(p, true), 5, y + this.rowHeight * 0.52);
        }
      } else {
        if (isBlack) {
          ctx.fillStyle = isHot ? "#7B633A" : "#221F1A";
          ctx.fillRect(0, y, KW * 0.66, this.rowHeight);
          ctx.fillStyle = "#EFE8D8";
          ctx.fillRect(KW * 0.66, y, KW * 0.34, this.rowHeight);
        } else {
          ctx.fillStyle = isHot ? "#EBE2CD" : "#FBF8F0";
          ctx.fillRect(0, y, KW, this.rowHeight);
        }
        ctx.strokeStyle = p % 12 === 0 ? "#B5AA94" : "#D7CDBA";
        ctx.beginPath();
        ctx.moveTo(0, y + this.rowHeight - 0.5);
        ctx.lineTo(KW, y + this.rowHeight - 0.5);
        ctx.stroke();

        if (p % 12 === 0) {
          ctx.fillStyle = "#5E5649";
          ctx.fillText(pitchToLabel(p, false), KW - 22, y + this.rowHeight * 0.52);
        }
      }
    }
    ctx.restore();

    // 左上角铭牌角块
    ctx.fillStyle = "#EFE8D8";
    ctx.fillRect(0, 0, KW, RH);
    ctx.strokeStyle = "#B5AA94";
    ctx.beginPath();
    ctx.moveTo(KW - 0.5, 0);
    ctx.lineTo(KW - 0.5, H);
    ctx.moveTo(0, RH - 0.5);
    ctx.lineTo(KW, RH - 0.5);
    ctx.stroke();

    ctx.fillStyle = "#5E5649";
    ctx.font = `700 10.5px "Georgia", "Noto Serif SC", serif`;
    ctx.fillText(isDrum ? "打击乐" : "音高", 14, RH * 0.54);
  }

  /** 绘制高性能音符删除消散动画与 FL Studio 右键长按擦除指示器 */
  _renderDeleteEffects(ctx) {
    const now = performance.now();

    // 1. 音符轻羽微缩 + 上浮淡出 + 轻柔扩散边环
    if (this._deleteAnims.length > 0) {
      let writeIdx = 0;
      for (let i = 0; i < this._deleteAnims.length; i++) {
        const a = this._deleteAnims[i];
        const elapsed = now - a.bornAt;
        if (elapsed < 0) {
          this._deleteAnims[writeIdx++] = a;
          continue;
        }
        const t = elapsed / a.durMs;
        if (t >= 1) continue;
        this._deleteAnims[writeIdx++] = a;

        // easeOutCubic
        const ease = 1 - Math.pow(1 - t, 3);
        const alpha = Math.max(0, 1 - ease);
        const nx = this.timeToX(a.start);
        const nw = Math.max(5, (a.end - a.start) * this.pxPerSec);
        const ny = this.pitchToY(a.pitch) + 1;
        const nh = Math.max(4, this.rowHeight - 2);

        const shrinkY = nh * 0.42 * ease;
        const shrinkX = Math.min(nw * 0.24, 14) * ease;
        const liftY = -4.5 * ease;

        const rx = nx + shrinkX * 0.5;
        const ry = ny + shrinkY * 0.5 + liftY;
        const rw = Math.max(2, nw - shrinkX);
        const rh = Math.max(1.5, nh - shrinkY);

        ctx.fillStyle = hexToRgba(a.fill, alpha * 0.78);
        ctx.fillRect(rx, ry, rw, rh);

        // 轻盈外扩墨韵光环
        const expand = 4.5 * ease;
        ctx.strokeStyle = hexToRgba(a.border, alpha * 0.55);
        ctx.lineWidth = 1.1;
        ctx.strokeRect(nx - expand * 0.5 + 0.5, ny - expand * 0.35 + liftY + 0.5, nw + expand - 1, nh + expand * 0.7 - 1);
      }
      this._deleteAnims.length = writeIdx;
    }

    // 2. 精致同色微尘墨点飘散（大范围删除自动跳过，单删/滑擦视觉极优雅）
    if (this._deleteParticles.length > 0) {
      let writeIdx = 0;
      for (let i = 0; i < this._deleteParticles.length; i++) {
        const p = this._deleteParticles[i];
        const elapsed = now - p.bornAt;
        const t = elapsed / p.durMs;
        if (t >= 1) continue;
        this._deleteParticles[writeIdx++] = p;

        const dtSec = elapsed * 0.001;
        const ease = 1 - Math.pow(1 - t, 2);
        const px = p.x + p.vx * dtSec * (1 - 0.35 * t);
        const py = p.y + p.vy * dtSec + 28 * dtSec * dtSec;
        const radius = Math.max(0.4, p.r * (1 - ease * 0.75));

        ctx.fillStyle = hexToRgba(p.fill, (1 - ease) * 0.85);
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.fill();
      }
      this._deleteParticles.length = writeIdx;
    }

    // 3. 长按右键激活瞬间的朱砂提示光环 + 持续右键擦除态微光光标圈
    if (this._rightEraseRing) {
      const r = this._rightEraseRing;
      const t = (now - r.bornAt) / r.durMs;
      if (t >= 1) {
        this._rightEraseRing = null;
      } else {
        const ease = 1 - Math.pow(1 - t, 3);
        ctx.strokeStyle = `rgba(217, 56, 58, ${(1 - ease) * 0.8})`;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(r.x, r.y, 5 + ease * 15, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    if (this._dragState && this._dragState.mode === "rightErase" && this._dragState.active) {
      ctx.strokeStyle = "rgba(217, 56, 58, 0.78)";
      ctx.fillStyle = "rgba(217, 56, 58, 0.14)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(this._dragState.curX, this._dragState.curY, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  _renderLane() {
    if (this.laneCollapsed || this._laneHeight <= 4) return;
    const ctx = this.laneCtx;
    const W = this._laneWidth;
    const H = this._laneHeight;
    const KW = this.KEYS_WIDTH;

    ctx.fillStyle = "#FBF8F0";
    ctx.fillRect(0, 0, W, H);

    // 左侧刻度说明区
    ctx.fillStyle = "#F2EBDC";
    ctx.fillRect(0, 0, KW, H);
    ctx.strokeStyle = "#B5AA94";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(KW - 0.5, 0);
    ctx.lineTo(KW - 0.5, H);
    ctx.stroke();

    ctx.fillStyle = "#5E5649";
    ctx.font = `600 10px "Cascadia Mono", "Consolas", monospace`;
    ctx.fillText(this.laneMode === "velocity" ? "127" : "踩下", 8, 12);
    ctx.fillText(this.laneMode === "velocity" ? "64" : "半踏", 8, H * 0.52);
    ctx.fillText("0", 8, H - 6);

    // 中线参考
    ctx.strokeStyle = "rgba(215, 205, 186, 0.7)";
    ctx.beginPath();
    ctx.moveTo(KW, Math.round(H * 0.5) + 0.5);
    ctx.lineTo(W, Math.round(H * 0.5) + 0.5);
    ctx.stroke();

    const doc = this.callbacks.getDocument();
    const activeIdx = this.callbacks.getActiveTrackIndex();
    const track = doc?.tracks?.[activeIdx];
    const minVisTime = this.xToTime(KW);
    const maxVisTime = this.xToTime(W);

    ctx.save();
    ctx.beginPath();
    ctx.rect(KW, 0, W - KW, H);
    ctx.clip();

    if (track && this.laneMode === "velocity") {
      const pal = this.getTrackColor(activeIdx);
      for (const n of track.notes) {
        if (n.start < minVisTime - 0.2 || n.start > maxVisTime + 0.2) continue;
        const nx = Math.round(this.timeToX(n.start));
        const ratio = Math.max(0.02, Math.min(1, n.velocity / 127));
        const barH = Math.max(3, ratio * (H - 8));
        const isSel = this.selectedIds.has(n.id);

        ctx.fillStyle = isSel ? SELECTION_INK : hexToRgba(pal.fill, 0.72);
        ctx.fillRect(nx - 2, H - barH, 5, barH);

        ctx.fillStyle = isSel ? SELECTION_INK : pal.border;
        ctx.beginPath();
        ctx.arc(nx + 0.5, H - barH, isSel ? 3.5 : 2.6, 0, Math.PI * 2);
        ctx.fill();
        if (isSel) {
          ctx.strokeStyle = SELECTION_PAPER;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    } else if (track && this.laneMode === "cc64") {
      const ccs = (track.control_changes || []).filter((c) => c.number === 64).sort((a, b) => a.time - b.time);
      if (ccs.length > 0) {
        ctx.beginPath();
        let prevVal = 0;
        let prevX = KW;
        ctx.moveTo(prevX, H);
        for (const cc of ccs) {
          const cx = this.timeToX(cc.time);
          const py = H - (prevVal / 127) * (H - 10);
          const ny = H - (cc.value / 127) * (H - 10);
          ctx.lineTo(cx, py);
          ctx.lineTo(cx, ny);
          prevVal = cc.value;
          prevX = cx;
        }
        ctx.lineTo(W, H - (prevVal / 127) * (H - 10));
        ctx.lineTo(W, H);
        ctx.closePath();
        ctx.fillStyle = "rgba(123, 99, 58, 0.2)";
        ctx.fill();
        ctx.strokeStyle = "#7B633A";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      } else {
        ctx.fillStyle = "#8E8472";
        ctx.font = `12px "Georgia", "Noto Serif SC", serif`;
        ctx.fillText("当前轨道未记录独立 CC64 延音踏板事件（可能已采用踏板融合时值模式）", KW + 16, H * 0.54);
      }
    }

    // 播放头同步线
    const playX = Math.round(this.timeToX(this.callbacks.getPlayheadTime())) + 0.5;
    if (playX >= KW && playX <= W) {
      ctx.strokeStyle = "#9B3B2B";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(playX, 0);
      ctx.lineTo(playX, H);
      ctx.stroke();
    }
    ctx.restore();
  }
}

function round4(v) {
  return Math.round(v * 10000) / 10000;
}

function hexToRgba(hex, alpha) {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function blendHex(hexA, hexB, ratioB) {
  const a = hexA.replace("#", "");
  const b = hexB.replace("#", "");
  const t = Math.max(0, Math.min(1, ratioB));
  const r = Math.round(parseInt(a.slice(0, 2), 16) * (1 - t) + parseInt(b.slice(0, 2), 16) * t);
  const g = Math.round(parseInt(a.slice(2, 4), 16) * (1 - t) + parseInt(b.slice(2, 4), 16) * t);
  const bl = Math.round(parseInt(a.slice(4, 6), 16) * (1 - t) + parseInt(b.slice(4, 6), 16) * t);
  return [r, g, bl];
}

function formatShortSec(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}
