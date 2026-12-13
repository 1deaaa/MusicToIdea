// 冷色和星标表示来源，玫瑰色流动虚线表示当前可操作的选区。
export const SELECTION_INK = "#A12F59";
export const AGENT_INK = "#573BAF";

function star(path, x, y, r) {
  const a = r * 0.14;
  path.moveTo(x, y - r);
  path.quadraticCurveTo(x + a, y - a, x + r, y);
  path.quadraticCurveTo(x + a, y + a, x, y + r);
  path.quadraticCurveTo(x - a, y + a, x - r, y);
  path.quadraticCurveTo(x - a, y - a, x, y - r);
  path.closePath();
}

// 共用一个透明层。主画布刷新时记录可见图形，动画帧复用路径，不再扫描音符。
export class NoteHighlights {
  constructor(base) {
    this.canvas = document.createElement("canvas");
    this.canvas.className = "note-highlights";
    this.canvas.setAttribute("aria-hidden", "true");
    base.after(this.canvas);
    this.ctx = this.canvas.getContext("2d");
    this.reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    this.reset();
  }

  resize(width, height, dpr) {
    this.canvas.width = width;
    this.canvas.height = height;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  reset() {
    this.bounds = null;
    this.selection = null;
    this.shine = null;
    this.stars = null;
    this.lastFrame = -Infinity;
  }

  draw(ctx, x, y, w, h, color, selected, agent, labelWidth = 0) {
    const bounds = this.bounds ??= { left: x, top: y, right: x + w, bottom: y + h, count: 0 };
    bounds.left = Math.min(bounds.left, x);
    bounds.top = Math.min(bounds.top, y);
    bounds.right = Math.max(bounds.right, x + w);
    bounds.bottom = Math.max(bounds.bottom, y + h);
    bounds.count++;

    const fill = ctx.createLinearGradient(x, y, x + w, y);
    fill.addColorStop(0, agent ? "#A1F1E8" : "#FFB590");
    fill.addColorStop(0.48, agent ? "#D8F1FF" : "#FFE1C9");
    fill.addColorStop(1, agent ? "#D6C5FF" : "#F999C6");
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, w, h);
    if (w >= 14) {
      ctx.fillStyle = color;
      ctx.fillRect(x + 2, y + 2, 3, h - 4);
    }

    const border = [x + 0.75, y + 0.75, w - 1.5, h - 1.5];
    ctx.strokeStyle = selected ? SELECTION_INK : AGENT_INK;
    ctx.lineWidth = 2;
    ctx.strokeRect(...border);
    if (selected) {
      this.selection ??= new Path2D();
      this.selection.rect(...border);
    }
    if (!agent) return 0;

    // 光带贴着下沿移动，不经过音名。短音只保留冷色和光带。
    this.shine ??= new Path2D();
    this.shine.moveTo(x + 2, y + h - 2.5);
    this.shine.lineTo(x + w - 2, y + h - 2.5);
    if (w >= Math.max(44, labelWidth + 23) && h >= 10) {
      const radius = Math.min(5.5, (h - 3) / 2);
      const cx = x + w - 9, cy = y + h / 2;
      const glyph = new Path2D();
      star(glyph, cx, cy, radius);
      ctx.fillStyle = "#473193";
      ctx.fill(glyph);
      this.stars ??= new Path2D();
      star(this.stars, cx, cy, radius * 0.68);
      return 14;
    }
    return 0;
  }

  animate(now, left, top, width, height) {
    const ctx = this.ctx;
    const bounds = this.bounds;
    const moving = bounds && !this.reduceMotion.matches;
    if (moving && now - this.lastFrame < (bounds.count > 128 ? 50 : 30)) return;
    if (this.painted) {
      const b = this.painted;
      ctx.clearRect(b.left - 2, b.top - 2, b.right - b.left + 4, b.bottom - b.top + 4);
      this.painted = null;
    }
    if (!moving) return;

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, width - left, height - top);
    ctx.clip();
    ctx.lineCap = "round";
    if (this.selection) {
      const phase = (now % 2000) / 2000;
      ctx.setLineDash([7, 13]);
      ctx.lineDashOffset = -40 * phase;
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.35;
      ctx.globalAlpha = 0.82 + 0.16 * Math.sin(phase * 2 * Math.PI);
      ctx.stroke(this.selection);
    }
    if (this.shine) {
      const phase = (now % 2400) / 2400;
      ctx.setLineDash([16, 56]);
      ctx.lineDashOffset = -72 * phase;
      ctx.strokeStyle = "#F6FFFF";
      ctx.lineWidth = 1.65;
      ctx.globalAlpha = 0.92;
      ctx.stroke(this.shine);
      if (this.stars) {
        ctx.fillStyle = "#F6FFFF";
        ctx.globalAlpha = 0.45 + 0.4 * Math.cos(phase * 2 * Math.PI);
        ctx.fill(this.stars);
      }
    }
    ctx.restore();
    this.painted = bounds;
    this.lastFrame = now;
  }
}
