/**
 * 古典乐谱纸风格（Urtext）矢量 SVG 图标库，全面替代系统 Emoji / 回退符号。
 */

export const SVG_ICONS = {
  play: {
    viewBox: "0 0 16 16",
    body: '<path d="M4.6 3.1C4.6 2.65 5.1 2.38 5.48 2.62L12.7 7.32C13.06 7.55 13.06 8.08 12.7 8.31L5.48 13.01C5.1 13.25 4.6 12.98 4.6 12.53V3.1Z" fill="currentColor"/>',
  },
  pause: {
    viewBox: "0 0 16 16",
    body: '<rect x="4" y="3" width="2.6" height="10" rx="0.8" fill="currentColor"/><rect x="9.4" y="3" width="2.6" height="10" rx="0.8" fill="currentColor"/>',
  },
  rewind: {
    viewBox: "0 0 16 16",
    body: '<rect x="2.5" y="3.2" width="1.6" height="9.6" rx="0.6" fill="currentColor"/><path d="M9.6 3.5L4.9 7.62C4.65 7.83 4.65 8.17 4.9 8.38L9.6 12.5C9.95 12.8 10.5 12.55 10.5 12.08V3.92C10.5 3.45 9.95 3.2 9.6 3.5Z" fill="currentColor"/><path d="M13.7 3.5L9.0 7.62C8.75 7.83 8.75 8.17 9.0 8.38L13.7 12.5C14.05 12.8 14.6 12.55 14.6 12.08V3.92C14.6 3.45 14.05 3.2 13.7 3.5Z" fill="currentColor"/>',
  },
  maximize: {
    viewBox: "0 0 16 16",
    body: '<path d="M3 6.2V3.6C3 3.27 3.27 3 3.6 3H6.2M9.8 3H12.4C12.73 3 13 3.27 13 3.6V6.2M13 9.8V12.4C13 12.73 12.73 13 12.4 13H9.8M6.2 13H3.6C3.27 13 3 12.73 3 12.4V9.8" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  restore: {
    viewBox: "0 0 16 16",
    body: '<rect x="3" y="5.5" width="7.5" height="7.5" rx="0.9" stroke="currentColor" stroke-width="1.35" fill="none"/><path d="M5.6 5.5V3.7C5.6 3.31 5.91 3 6.3 3H12.3C12.69 3 13 3.31 13 3.7V9.7C13 10.09 12.69 10.4 12.3 10.4H10.5" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" fill="none"/>',
  },
  note: {
    viewBox: "0 0 16 16",
    body: '<ellipse cx="5.4" cy="12.1" rx="2.7" ry="1.95" transform="rotate(-18 5.4 12.1)" fill="currentColor"/><path d="M7.8 11.5V3.1L13.2 4.8V7.1L7.8 5.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  treble_clef: {
    viewBox: "0 0 24 36",
    body: '<path d="M13.5 31.2C13.5 33.1 11.8 34.4 10.0 34.0C8.4 33.6 7.7 32.0 8.5 30.8C9.2 29.8 10.8 29.9 11.3 31.0M13.3 31.3L12.1 4.2C12.0 2.4 13.7 1.3 15.1 2.4C16.7 3.7 16.4 6.9 14.3 9.0L8.8 14.2C6.4 16.5 5.6 20.0 7.1 22.8C8.6 25.5 11.9 26.8 14.9 25.8C17.6 24.9 19.2 22.1 18.6 19.4C18.0 16.9 15.5 15.3 13.0 15.8C10.8 16.2 9.4 18.3 9.9 20.4C10.3 22.0 11.8 23.0 13.4 22.7" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  chevron_down: {
    viewBox: "0 0 16 16",
    body: '<path d="M3.7 6.0L8.0 10.3L12.3 6.0" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  chevron_left: {
    viewBox: "0 0 16 16",
    body: '<path d="M10.0 3.7L5.7 8.0L10.0 12.3" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  chevron_right: {
    viewBox: "0 0 16 16",
    body: '<path d="M6.0 3.7L10.3 8.0L6.0 12.3" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  edit: {
    viewBox: "0 0 16 16",
    body: '<path d="M11.1 2.7L13.3 4.9L5.5 12.7L2.7 13.3L3.3 10.5L11.1 2.7Z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round" fill="none"/><path d="M9.6 4.2L11.8 6.4" stroke="currentColor" stroke-width="1.35"/>',
  },
  clear_notes: {
    viewBox: "0 0 16 16",
    body: '<path d="M5.7 3.6H13.1C13.65 3.6 14.1 4.05 14.1 4.6V11.4C14.1 11.95 13.65 12.4 13.1 12.4H5.7L2.1 8.0L5.7 3.6Z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round" fill="none"/><path d="M7.5 6.1L11.1 9.7M11.1 6.1L7.5 9.7" stroke="currentColor" stroke-width="1.35" stroke-linecap="round"/>',
  },
  close: {
    viewBox: "0 0 16 16",
    body: '<path d="M4.2 4.2L11.8 11.8M11.8 4.2L4.2 11.8" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" fill="none"/>',
  },
  minus: {
    viewBox: "0 0 16 16",
    body: '<path d="M3.6 8.0H12.4" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" fill="none"/>',
  },
  plus: {
    viewBox: "0 0 16 16",
    body: '<path d="M8.0 3.6V12.4M3.6 8.0H12.4" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" fill="none"/>',
  },
  check: {
    viewBox: "0 0 16 16",
    body: '<path d="M3.2 8.4L6.5 11.7L13.0 4.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  sparkle: {
    viewBox: "0 0 16 16",
    body: '<path d="M8 1.9L9.55 6.45L14.1 8L9.55 9.55L8 14.1L6.45 9.55L1.9 8L6.45 6.45L8 1.9Z" fill="currentColor"/>',
  },
  undo: {
    viewBox: "0 0 16 16",
    body: '<path d="M4.2 6.2H9.6C11.75 6.2 13.3 7.65 13.3 9.7C13.3 11.65 11.75 13.0 9.6 13.0H6.0" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" fill="none"/><path d="M6.4 3.5L3.4 6.2L6.4 8.9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
  redo: {
    viewBox: "0 0 16 16",
    body: '<path d="M11.8 6.2H6.4C4.25 6.2 2.7 7.65 2.7 9.7C2.7 11.65 4.25 13.0 6.4 13.0H10.0" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" fill="none"/><path d="M9.6 3.5L12.6 6.2L9.6 8.9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  },
};

export function iconHtml(name, extraClass = "") {
  const spec = SVG_ICONS[name];
  if (!spec) return "";
  const cls = extraClass ? `ui-ico ${extraClass}` : "ui-ico";
  return `<span class="${cls}" aria-hidden="true"><svg viewBox="${spec.viewBox}" focusable="false">${spec.body}</svg></span>`;
}

export function setIconButton(el, name, text = "", { trailing = false, extraClass = "" } = {}) {
  if (!el) return;
  const ico = iconHtml(name, extraClass);
  if (!text) {
    el.innerHTML = ico;
    return;
  }
  const span = document.createElement("span");
  span.textContent = text;
  if (trailing) {
    el.innerHTML = "";
    el.appendChild(span);
    el.insertAdjacentHTML("beforeend", ico);
  } else {
    el.innerHTML = ico;
    el.appendChild(span);
  }
}

export function hydrateIcons(root = document) {
  for (const holder of root.querySelectorAll("[data-ico]")) {
    const name = holder.getAttribute("data-ico");
    const spec = SVG_ICONS[name];
    if (!spec) continue;
    holder.setAttribute("aria-hidden", "true");
    holder.innerHTML = `<svg viewBox="${spec.viewBox}" focusable="false">${spec.body}</svg>`;
  }
}
