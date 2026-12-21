"""古典乐谱纸风格（Urtext）矢量 SVG 图标库与高分屏缓存工具。"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPaintEvent, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QLabel, QWidget

from ui.theme import PALETTE

# 统一 16x16（高音谱号等特殊图标自带 viewBox）的 Urtext 雕版线条 SVG 模板
_SVG_SPECS: Dict[str, Tuple[str, str]] = {
    "play": (
        "0 0 16 16",
        '<path d="M4.6 3.1C4.6 2.65 5.1 2.38 5.48 2.62L12.7 7.32C13.06 7.55 13.06 8.08 12.7 8.31L5.48 13.01C5.1 13.25 4.6 12.98 4.6 12.53V3.1Z" fill="{color}"/>',
    ),
    "pause": (
        "0 0 16 16",
        '<rect x="4" y="3" width="2.6" height="10" rx="0.8" fill="{color}"/>'
        '<rect x="9.4" y="3" width="2.6" height="10" rx="0.8" fill="{color}"/>',
    ),
    "rewind": (
        "0 0 16 16",
        '<rect x="2.6" y="3.2" width="1.6" height="9.6" rx="0.6" fill="{color}"/>'
        '<path d="M9.6 3.5L4.9 7.62C4.65 7.83 4.65 8.17 4.9 8.38L9.6 12.5C9.95 12.8 10.5 12.55 10.5 12.08V3.92C10.5 3.45 9.95 3.2 9.6 3.5Z" fill="{color}"/>'
        '<path d="M13.7 3.5L9.0 7.62C8.75 7.83 8.75 8.17 9.0 8.38L13.7 12.5C14.05 12.8 14.6 12.55 14.6 12.08V3.92C14.6 3.45 14.05 3.2 13.7 3.5Z" fill="{color}"/>',
    ),
    "note": (
        "0 0 16 16",
        '<ellipse cx="5.4" cy="12.1" rx="2.7" ry="1.95" transform="rotate(-18 5.4 12.1)" fill="{color}"/>'
        '<path d="M7.8 11.5V3.1L13.2 4.8V7.1L7.8 5.5" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    ),
    "check": (
        "0 0 16 16",
        '<path d="M3.2 8.4L6.5 11.7L13.0 4.5" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    ),
    "cross": (
        "0 0 16 16",
        '<path d="M4.2 4.2L11.8 11.8M11.8 4.2L4.2 11.8" stroke="{color}" stroke-width="1.7" stroke-linecap="round" fill="none"/>',
    ),
    "warning": (
        "0 0 16 16",
        '<path d="M7.34 2.75C7.64 2.22 8.36 2.22 8.66 2.75L14.05 12.25C14.34 12.77 13.97 13.4 13.38 13.4H2.62C2.03 13.4 1.66 12.77 1.95 12.25L7.34 2.75Z" stroke="{color}" stroke-width="1.4" stroke-linejoin="round" fill="none"/>'
        '<path d="M8 6.1V9.3" stroke="{color}" stroke-width="1.5" stroke-linecap="round"/>'
        '<circle cx="8" cy="11.35" r="0.85" fill="{color}"/>',
    ),
    "refresh": (
        "0 0 16 16",
        '<path d="M13.1 6.7A5.3 5.3 0 0 0 4.1 4.4L2.9 5.6" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
        '<path d="M2.9 2.9V5.8H5.8" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
        '<path d="M2.9 9.3A5.3 5.3 0 0 0 11.9 11.6L13.1 10.4" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
        '<path d="M13.1 13.1V10.2H10.2" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    ),
    "chevron_right": (
        "0 0 16 16",
        '<path d="M6.0 3.7L10.3 8.0L6.0 12.3" stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    ),
    "chevron_down": (
        "0 0 16 16",
        '<path d="M3.7 6.0L8.0 10.3L12.3 6.0" stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    ),
    "chevron_left": (
        "0 0 16 16",
        '<path d="M10.0 3.7L5.7 8.0L10.0 12.3" stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    ),
    "circle": (
        "0 0 16 16",
        '<circle cx="8" cy="8" r="4.4" stroke="{color}" stroke-width="1.5" fill="none"/>',
    ),
    "dot": (
        "0 0 16 16",
        '<circle cx="8" cy="8" r="3.4" fill="{color}"/>',
    ),
    "settings": (
        "0 0 16 16",
        '<g transform="translate(0 0.65)">'
        '<circle cx="8" cy="7.35" r="2.3" stroke="{color}" stroke-width="1.35" fill="none"/>'
        '<path d="M6.7 1.8H9.3L9.7 3.3C10.1 3.45 10.5 3.68 10.85 3.96L12.3 3.45L13.6 5.7L12.45 6.72C12.52 7.14 12.52 7.56 12.45 7.98L13.6 9.0L12.3 11.25L10.85 10.74C10.5 11.02 10.1 11.25 9.7 11.4L9.3 12.9H6.7L6.3 11.4C5.9 11.25 5.5 11.02 5.15 10.74L3.7 11.25L2.4 9.0L3.55 7.98C3.48 7.56 3.48 7.14 3.55 6.72L2.4 5.7L3.7 3.45L5.15 3.96C5.5 3.68 5.9 3.45 6.3 3.3Z" stroke="{color}" stroke-width="1.25" stroke-linejoin="round" fill="none"/>'
        '</g>',
    ),
}

_PIXMAP_CACHE: Dict[Tuple[str, str, int, int], QPixmap] = {}
_ICON_CACHE: Dict[Tuple[str, str, int, Optional[str]], QIcon] = {}


def render_svg_pixmap(name: str, color: str, size: int = 14, dpr: float = 2.0) -> QPixmap:
    """将指定名称的矢量 SVG 渲染并缓存为高分屏 QPixmap。"""
    dpr_key = max(100, round(float(dpr) * 100))
    cache_key = (name, color, int(size), dpr_key)
    cached = _PIXMAP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    spec = _SVG_SPECS.get(name)
    if spec is None:
        return QPixmap()
    view_box, body = spec
    svg_xml = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}">'
        f"{body.format(color=color)}"
        "</svg>"
    )
    renderer = QSvgRenderer(QByteArray(svg_xml.encode("utf-8")))
    scale = dpr_key / 100.0
    px_sz = max(1, round(size * scale))
    pix = QPixmap(px_sz, px_sz)
    pix.setDevicePixelRatio(scale)
    pix.fill(Qt.GlobalColor.transparent)
    if renderer.isValid():
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(painter, QRectF(0.0, 0.0, float(size), float(size)))
        painter.end()

    _PIXMAP_CACHE[cache_key] = pix
    return pix


def svg_icon(
    name: str,
    color: str,
    size: int = 14,
    disabled_color: Optional[str] = None,
) -> QIcon:
    """构造带 1x/2x 高分屏适配与可选禁用态的缓存 QIcon。"""
    key = (name, color, int(size), disabled_color)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    icon = QIcon()
    for dpr in (1.0, 1.5, 2.0):
        pix = render_svg_pixmap(name, color, size=size, dpr=dpr)
        if not pix.isNull():
            icon.addPixmap(pix, QIcon.Mode.Normal, QIcon.State.Off)
        if disabled_color:
            dis_pix = render_svg_pixmap(name, disabled_color, size=size, dpr=dpr)
            if not dis_pix.isNull():
                icon.addPixmap(dis_pix, QIcon.Mode.Disabled, QIcon.State.Off)
    _ICON_CACHE[key] = icon
    return icon


class SvgIconLabel(QLabel):
    """支持在左侧渲染矢量 SVG 图标的 QLabel（完全保留 QSS 背景/边框/文本语义）。"""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self._icon_name: Optional[str] = None
        self._icon_color: Optional[str] = None
        self._icon_size: int = 12
        self._icon_gap: int = 5
        self._base_margins = self.contentsMargins()

    def set_leading_icon(
        self,
        icon_name: Optional[str],
        color: Optional[str] = None,
        *,
        size: int = 12,
        gap: int = 5,
    ) -> None:
        """设置或清除左侧矢量 SVG 图标，并同步扩展左边距。"""
        self._icon_name = icon_name
        self._icon_color = color
        self._icon_size = max(8, int(size))
        self._icon_gap = max(2, int(gap))
        if icon_name:
            self.setContentsMargins(
                self._base_margins.left() + self._icon_size + self._icon_gap,
                self._base_margins.top(),
                self._base_margins.right(),
                self._base_margins.bottom(),
            )
        else:
            self.setContentsMargins(self._base_margins)
        self.updateGeometry()
        self.update()

    def _resolved_icon_color(self) -> str:
        if self._icon_color:
            return self._icon_color
        col = self.palette().color(QPalette.ColorRole.WindowText)
        if col.isValid():
            return col.name()
        return PALETTE["ink_body"]

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._icon_name:
            return
        dpr = float(self.devicePixelRatioF() or 1.0)
        pix = render_svg_pixmap(
            self._icon_name,
            self._resolved_icon_color(),
            size=self._icon_size,
            dpr=dpr,
        )
        if pix.isNull():
            return
        cr = self.contentsRect()
        x = max(2.0, float(cr.left() - self._icon_size - self._icon_gap))
        y = float(cr.top()) + (float(cr.height()) - float(self._icon_size)) * 0.5
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(QPointF(x, y), pix)
        painter.end()
