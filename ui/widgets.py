"""古典乐谱纸高刷动态控件库：屏幕刷新率同步时钟（120Hz/144Hz+）、雕版黑金印章、高音谱号与五线谱曲单。"""

from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from PySide6.QtCore import (
    QEasingCurve,
    QElapsedTimer,
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QFocusEvent,
    QFont,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QRadialGradient,
    QRegion,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QListWidget,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.model_catalog import ModelSpec, WorkflowModeSpec
from core.model_tasks import download_size, license_warning
from ui.icons import SvgIconLabel, render_svg_pixmap
from ui.theme import PALETTE, resolve_serif_font


class _WinMMTimerGuard:
    """仅在动画活跃期向 Windows 申请 1ms 系统多媒体时钟精度，静止时自动归还，零常驻功耗。"""

    def __init__(self) -> None:
        self._active = False
        self._winmm = None
        if sys.platform == "win32":
            try:
                self._winmm = ctypes.windll.winmm
            except Exception:
                self._winmm = None

    def acquire(self) -> None:
        if not self._active and self._winmm is not None:
            try:
                self._winmm.timeBeginPeriod(1)
                self._active = True
            except Exception:
                pass

    def release(self) -> None:
        if self._active and self._winmm is not None:
            try:
                self._winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._active = False


class _ScreenRefreshClock(QObject):
    """全局共享高刷精密动画总线：同步显示器原生刷新率（60~240Hz），所有活跃动画同帧推进并按需自动休眠。"""

    def __init__(self) -> None:
        super().__init__()
        self._subscribers: List[Tuple[QObject, Callable[[float, float], bool]]] = []
        self._elapsed = QElapsedTimer()
        self._elapsed.start()
        self._last_ms = 0.0
        self._win_guard = _WinMMTimerGuard()

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._step_all)

    def _compute_interval_ms(self) -> int:
        hz = 60.0
        app = QGuiApplication.instance()
        if app is not None:
            rates = [float(s.refreshRate() or 0.0) for s in QGuiApplication.screens()]
            valid = [r for r in rates if 30.0 <= r <= 360.0]
            if valid:
                hz = max(valid)
        # 例如 144Hz -> 7ms, 120Hz -> 8ms, 165Hz -> 6ms, 60Hz -> 16ms
        return max(4, min(16, int(round(1000.0 / hz))))

    def register(self, owner: QObject, callback: Callable[[float, float], bool]) -> None:
        """订阅高刷逐帧回调 callback(dt_ms, now_ms)；当不再需要下一帧时返回 False 自动注销。"""
        for i, (existing_owner, existing_cb) in enumerate(self._subscribers):
            if existing_owner is owner and existing_cb == callback:
                return
        self._subscribers.append((owner, callback))
        if not self._timer.isActive():
            self._last_ms = float(self._elapsed.nsecsElapsed()) / 1_000_000.0
            self._timer.setInterval(self._compute_interval_ms())
            self._win_guard.acquire()
            self._timer.start()

    def unregister(self, owner: QObject) -> None:
        self._subscribers = [(o, cb) for o, cb in self._subscribers if o is not owner]
        if not self._subscribers and self._timer.isActive():
            self._timer.stop()
            self._win_guard.release()

    def _step_all(self) -> None:
        now_ms = float(self._elapsed.nsecsElapsed()) / 1_000_000.0
        dt_ms = max(0.5, min(50.0, now_ms - self._last_ms))
        self._last_ms = now_ms

        target_interval = self._compute_interval_ms()
        if self._timer.interval() != target_interval:
            self._timer.setInterval(target_interval)

        batch = list(self._subscribers)
        batch_keys = {(id(o), cb) for o, cb in batch}
        keep: List[Tuple[QObject, Callable[[float, float], bool]]] = []

        for owner, cb in batch:
            try:
                alive = bool(cb(dt_ms, now_ms))
            except RuntimeError:
                alive = False
            if alive:
                keep.append((owner, cb))

        # 保留在回调执行期间新注册进来的动画订阅
        keep_keys = {(id(o), cb) for o, cb in keep}
        for owner, cb in self._subscribers:
            key = (id(owner), cb)
            if key not in batch_keys and key not in keep_keys:
                keep.append((owner, cb))
                keep_keys.add(key)

        self._subscribers = keep
        if not self._subscribers:
            self._timer.stop()
            self._win_guard.release()


_CLOCK_INSTANCE: Optional[_ScreenRefreshClock] = None


def _get_clock() -> _ScreenRefreshClock:
    global _CLOCK_INSTANCE
    if _CLOCK_INSTANCE is None:
        _CLOCK_INSTANCE = _ScreenRefreshClock()
    return _CLOCK_INSTANCE


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    inv = 1.0 - t
    return 1.0 - inv * inv * inv


def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    """在两个颜色之间按比例 t (0~1) 线性插值。"""
    t = max(0.0, min(1.0, t))
    return QColor(
        round(c1.red() + (c2.red() - c1.red()) * t),
        round(c1.green() + (c2.green() - c1.green()) * t),
        round(c1.blue() + (c2.blue() - c1.blue()) * t),
        round(c1.alpha() + (c2.alpha() - c1.alpha()) * t),
    )


def _accept_url_drag_event(event) -> bool:
    """统一判断并接受包含本地文件路径的拖放事件，默认采用复制操作以防误移动原文件。"""
    mime = event.mimeData()
    if mime is not None and mime.hasUrls():
        if event.possibleActions() & Qt.DropAction.CopyAction:
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.acceptProposedAction()
        return True
    return False


def _extract_dropped_local_paths(event) -> List[Path]:
    """从拖放事件的 MIME 数据中提取有效本地路径。"""
    mime = event.mimeData()
    if mime is None or not mime.hasUrls():
        return []
    return [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile()]


def repolish(widget: QWidget) -> None:
    """仅对静态状态徽章等非拖放控件刷新样式表。"""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def fade_in_widget(widget: QWidget, duration: int = 160) -> None:
    """安全地执行一次性轻度淡入动画并在结束时销毁透明层。"""
    effect = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(effect)
    anim = QPropertyAnimation(effect, b"opacity", widget)
    anim.setDuration(duration)
    anim.setStartValue(0.32)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def _cleanup() -> None:
        try:
            if widget.graphicsEffect() is effect:
                widget.setGraphicsEffect(None)
        except RuntimeError:
            pass

    anim.finished.connect(_cleanup)
    widget._active_fade_anim = anim  # type: ignore[attr-defined]
    anim.start()


def build_folio_header(
    title: str,
    note_text: str = "",
    right_widget: Optional[QWidget] = None,
) -> QVBoxLayout:
    """构建带古典乐谱章节横隔线的面板页眉。"""
    wrapper = QVBoxLayout()
    wrapper.setContentsMargins(0, 0, 0, 0)
    wrapper.setSpacing(4)

    top_row = QHBoxLayout()
    top_row.setContentsMargins(0, 0, 0, 0)
    top_row.setSpacing(8)

    title_lbl = QLabel(title)
    title_lbl.setObjectName("SectionTitle")
    title_lbl.setFont(resolve_serif_font(11.0, title=True, bold=True))
    top_row.addWidget(title_lbl)
    top_row.addStretch()

    if note_text:
        note_lbl = QLabel(note_text)
        note_lbl.setObjectName("FaintHint")
        note_lbl.setFont(resolve_serif_font(9.0))
        top_row.addWidget(note_lbl)

    if right_widget is not None:
        top_row.addWidget(right_widget)

    wrapper.addLayout(top_row)

    divider = QFrame()
    divider.setObjectName("FolioDivider")
    divider.setFrameShape(QFrame.Shape.HLine)
    wrapper.addWidget(divider)
    return wrapper


class FlowLayout(QLayout):
    """自适应折行流式布局：当横向空间收窄时自动换行，绝不撑破父容器或滚动区宽度。"""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        margin: int = 0,
        h_spacing: int = 6,
        v_spacing: int = 6,
    ) -> None:
        super().__init__(parent)
        self._items: List[QLayoutItem] = []
        self._h_space = h_spacing
        self._v_space = v_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:
        while self._items:
            self.takeAt(0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        effective = rect.adjusted(left, top, -right, -bottom)
        x = effective.x()
        y = effective.y()
        line_height = 0
        rows: List[Tuple[int, int, List[Tuple[QLayoutItem, int, QSize]]]] = []
        current_row: List[Tuple[QLayoutItem, int, QSize]] = []

        for item in self._items:
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h_space
            if next_x - self._h_space > effective.right() and line_height > 0:
                rows.append((y, line_height, current_row))
                x = effective.x()
                y = y + line_height + self._v_space
                next_x = x + hint.width() + self._h_space
                line_height = 0
                current_row = []

            current_row.append((item, x, hint))
            x = next_x
            line_height = max(line_height, hint.height())

        if current_row:
            rows.append((y, line_height, current_row))

        if not test_only:
            for row_y, row_h, items_in_row in rows:
                for item, item_x, hint in items_in_row:
                    item_y = row_y + (row_h - hint.height()) // 2
                    item.setGeometry(QRect(QPoint(item_x, item_y), hint))

        return (rows[-1][0] + rows[-1][1] - rect.y() + bottom) if rows else (top + bottom)


class AdaptiveCardGridLayout(QLayout):
    """自适应卡片网格布局：宽屏最多一行两张等高卡片，窄于两卡推荐宽度时回退单列。"""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        max_columns: int = 2,
        min_card_width: int = 520,
        margin: int = 0,
        h_spacing: int = 10,
        v_spacing: int = 8,
    ) -> None:
        super().__init__(parent)
        self._items: List[QLayoutItem] = []
        self._max_columns = max(1, int(max_columns))
        self._min_card_width = max(200, int(min_card_width))
        self._h_space = max(0, int(h_spacing))
        self._v_space = max(0, int(v_spacing))
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:
        while self._items:
            self.takeAt(0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, max(width, 1), 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _column_count_for_width(self, avail_w: int) -> int:
        cols = 1
        while cols < self._max_columns:
            next_cols = cols + 1
            required_w = next_cols * self._min_card_width + (next_cols - 1) * self._h_space
            if avail_w >= required_w:
                cols = next_cols
            else:
                break
        return cols

    @staticmethod
    def _item_height_for_width(item: QLayoutItem, width: int) -> int:
        if item.hasHeightForWidth():
            return max(item.heightForWidth(width), item.minimumSize().height())
        return max(item.sizeHint().height(), item.minimumSize().height())

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        effective = rect.adjusted(left, top, -right, -bottom)
        avail_w = max(1, effective.width())
        visible_items = [item for item in self._items if not item.isEmpty()]
        if not visible_items:
            return top + bottom

        cols = min(self._column_count_for_width(avail_w), len(visible_items))
        total_gap = (cols - 1) * self._h_space
        base_w = max(1, (avail_w - total_gap) // cols)
        extra = max(0, (avail_w - total_gap) % cols)
        col_widths = [base_w + (1 if c < extra else 0) for c in range(cols)]
        col_xs: List[int] = []
        cursor_x = effective.x()
        for w in col_widths:
            col_xs.append(cursor_x)
            cursor_x += w + self._h_space

        cur_y = effective.y()
        for row_start in range(0, len(visible_items), cols):
            row_items = visible_items[row_start : row_start + cols]
            row_h = max(
                self._item_height_for_width(item, col_widths[idx])
                for idx, item in enumerate(row_items)
            )
            if not test_only:
                for idx, item in enumerate(row_items):
                    item.setGeometry(QRect(col_xs[idx], cur_y, col_widths[idx], row_h))
            cur_y += row_h + self._v_space

        return cur_y - self._v_space - rect.y() + bottom


class VerticalScrollArea(QScrollArea):
    """锁定内部容器宽度严格贴合视口的垂直滚动区，防止切换工作流时内容横向撑破。"""

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.sync_content_width()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.sync_content_width()

    def sync_content_width(self) -> None:
        """仅在宽度实际变化时同步内部内容控件宽度，避免切模式触发冗余全栏重排。"""
        content = self.widget()
        if content is not None:
            vp_w = self.viewport().width()
            if vp_w > 0:
                if content.width() != vp_w:
                    content.setFixedWidth(vp_w)
                if content.layout() is not None:
                    content.layout().invalidate()
                    content.layout().activate()
                content.updateGeometry()


class TrebleClefWidget(QWidget):
    """古典高音谱号矢量徽记：高精度复刻总谱扉页谱号与屏幕刷新率同步微倾动效。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(30, 46)
        self._tilt = 0.0
        self._target_tilt = 0.0

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def set_hovered(self, hovered: bool) -> None:
        """触发谱号轻柔倾斜微缩放动效。"""
        self._target_tilt = 1.0 if hovered else 0.0
        if self.isVisible():
            _get_clock().register(self, self._step)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        k = 1.0 - math.exp(-dt_ms / 85.0)
        self._tilt += (self._target_tilt - self._tilt) * k
        if abs(self._target_tilt - self._tilt) < 0.004:
            self._tilt = self._target_tilt
            self.update()
            return False
        self.update()
        return True

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        painter.translate(cx, cy)
        painter.rotate(-4.0 * self._tilt)
        scale = (self.height() / 52.0) * (1.0 + 0.04 * self._tilt)
        painter.scale(scale, scale)
        painter.translate(-16.0, -26.0)

        pen = QPen(QColor(PALETTE["ink_deep"]), 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        p1 = QPainterPath()
        p1.moveTo(18.5, 39.5)
        p1.cubicTo(14.2, 39.5, 11.2, 36.4, 11.2, 32.1)
        p1.cubicTo(11.2, 26.8, 16.5, 22.8, 20.6, 19.2)
        p1.cubicTo(23.7, 16.4, 25.1, 12.6, 24.1, 8.5)
        p1.cubicTo(23.3, 5.1, 20.8, 3.2, 18.8, 3.5)
        p1.cubicTo(16.7, 3.8, 15.2, 6.8, 15.4, 11.2)
        p1.lineTo(17.9, 43.2)
        p1.cubicTo(18.2, 46.8, 16.1, 49.4, 13.0, 49.4)
        p1.cubicTo(10.5, 49.4, 8.7, 47.6, 8.7, 45.4)
        p1.cubicTo(8.7, 43.7, 10.0, 42.4, 11.6, 42.4)
        p1.cubicTo(13.0, 42.4, 14.0, 43.4, 14.0, 44.7)
        painter.drawPath(p1)

        p2 = QPainterPath()
        p2.moveTo(17.1, 24.4)
        p2.cubicTo(21.8, 24.0, 25.2, 27.2, 25.2, 31.6)
        p2.cubicTo(25.2, 36.0, 21.6, 39.5, 17.0, 39.5)
        p2.cubicTo(12.0, 39.5, 8.1, 35.6, 8.1, 30.2)
        p2.cubicTo(8.1, 24.4, 13.8, 20.0, 18.2, 16.2)
        painter.drawPath(p2)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PALETTE["ink_deep"]))
        painter.drawEllipse(QPointF(11.5, 45.0), 2.2, 2.2)


def resolve_app_logo_path(base_dir: Optional[Path] = None) -> Optional[Path]:
    """定位根目录 SVG Logo 文件，优先读取 base_dir/logo.svg，缺省回退至源码仓库根目录。"""
    candidates: List[Path] = []
    if base_dir is not None:
        candidates.append(Path(base_dir) / "logo.svg")
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "logo.svg")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_svg_app_icon(svg_path: Optional[Path]) -> QIcon:
    """将 SVG Logo 光栅化为多尺寸清晰 QIcon，确保 Windows 标题栏、任务栏与高分屏锐利显示。"""
    icon = QIcon()
    if svg_path is None or not svg_path.is_file():
        return icon

    renderer = QSvgRenderer(str(svg_path))
    if not renderer.isValid():
        return icon

    for px in (16, 20, 24, 32, 48, 64, 128, 256):
        pix = QPixmap(px, px)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        renderer.render(painter, QRectF(0.0, 0.0, float(px), float(px)))
        painter.end()
        icon.addPixmap(pix)
    return icon


class BrandLogoWidget(QWidget):
    """基于根目录 logo.svg 的高分屏缓存品牌徽标控件，支持与屏幕刷新率同步的悬停微倾动效。"""

    def __init__(
        self,
        svg_path: Optional[Path] = None,
        *,
        size: int = 44,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._svg_path = svg_path
        self._renderer: Optional[QSvgRenderer] = None
        if svg_path is not None and svg_path.is_file():
            r = QSvgRenderer(str(svg_path))
            if r.isValid():
                self._renderer = r
        self.setFixedSize(size, size)
        self._tilt = 0.0
        self._target_tilt = 0.0
        self._cache_pix: Optional[QPixmap] = None
        self._cache_sz = QSize()
        self._cache_dpr = 0.0

    @property
    def is_loaded(self) -> bool:
        """返回 SVG 渲染器是否成功加载。"""
        return self._renderer is not None and self._renderer.isValid()

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def set_hovered(self, hovered: bool) -> None:
        """触发徽标轻柔倾斜与微缩放交互动效。"""
        self._target_tilt = 1.0 if hovered else 0.0
        if self.isVisible():
            _get_clock().register(self, self._step)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        k = 1.0 - math.exp(-dt_ms / 85.0)
        self._tilt += (self._target_tilt - self._tilt) * k
        if abs(self._target_tilt - self._tilt) < 0.004:
            self._tilt = self._target_tilt
            self.update()
            return False
        self.update()
        return True

    def _ensure_pixmap(self) -> Optional[QPixmap]:
        if not self.is_loaded or self._renderer is None:
            return None
        dpr = float(self.devicePixelRatioF() or 1.0)
        sz = self.size()
        if (
            self._cache_pix is not None
            and self._cache_sz == sz
            and abs(self._cache_dpr - dpr) < 0.01
        ):
            return self._cache_pix

        # 预留约 1.1x 超采样裕量，使悬停轻微旋转缩放时边缘依旧锐利
        oversample = dpr * 1.15
        pix_w = max(1, round(sz.width() * oversample))
        pix_h = max(1, round(sz.height() * oversample))
        pix = QPixmap(pix_w, pix_h)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._renderer.render(painter, QRectF(0.0, 0.0, float(pix_w), float(pix_h)))
        painter.end()

        self._cache_pix = pix
        self._cache_sz = QSize(sz)
        self._cache_dpr = dpr
        return pix

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        pix = self._ensure_pixmap()
        if pix is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        w = float(self.width())
        h = float(self.height())
        if self._tilt > 0.001:
            painter.translate(w * 0.5, h * 0.5)
            painter.rotate(-3.5 * self._tilt)
            scale = 1.0 + 0.04 * self._tilt
            painter.scale(scale, scale)
            painter.drawPixmap(QRectF(-w * 0.5, -h * 0.5, w, h), pix, QRectF(pix.rect()))
        else:
            painter.drawPixmap(QRectF(0.0, 0.0, w, h), pix, QRectF(pix.rect()))


class ScoreHeaderFrame(QFrame):
    """顶部总谱扉页抬头：预缓存横贯五线谱底纹、出版双底边与绝对几何居中三槽布局。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("TopHeader")
        self._bg_cache: Optional[QPixmap] = None
        self._cache_sz = QSize()
        self._cache_dpr = 0.0
        self._left_slot: Optional[QWidget] = None
        self._center_slot: Optional[QWidget] = None
        self._right_slot: Optional[QWidget] = None

    def set_header_slots(
        self,
        left: QWidget,
        center: QWidget,
        right: QWidget,
    ) -> None:
        """挂载左/中/右三段顶栏控件，使中间导航尺在宽度充足时保持像素级水平居中。"""
        for w in (left, center, right):
            w.setParent(self)
        self._left_slot = left
        self._center_slot = center
        self._right_slot = right
        self.relayout_slots()

    def relayout_slots(self) -> None:
        """按当前窗口宽度重新定位三槽：左贴边、右贴边、中槽绝对水平居中并自动防碰撞。"""
        if self._left_slot is None or self._center_slot is None or self._right_slot is None:
            return
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            return

        pad_x = 16
        gap = 10
        body_h = max(1, h - 5)  # 底部 5px 为出版双底边

        for slot in (self._left_slot, self._center_slot, self._right_slot):
            if slot.layout() is not None:
                slot.layout().activate()
        lsz = self._left_slot.sizeHint()
        csz = self._center_slot.sizeHint()
        rsz = self._right_slot.sizeHint()

        lw, lh = lsz.width(), min(lsz.height(), body_h)
        cw, ch = csz.width(), min(csz.height(), body_h)
        rw, rh = rsz.width(), min(rsz.height(), body_h)

        left_x = pad_x
        right_x = max(pad_x, w - pad_x - rw)

        ideal_cx = (w - cw) // 2
        min_cx = left_x + lw + gap
        max_cx = right_x - gap - cw
        if min_cx <= max_cx:
            center_x = max(min_cx, min(max_cx, ideal_cx))
        else:
            center_x = max(pad_x, (left_x + lw + right_x - cw) // 2)

        self._left_slot.setGeometry(left_x, (body_h - lh) // 2, lw, lh)
        self._center_slot.setGeometry(center_x, (body_h - ch) // 2, cw, ch)
        self._right_slot.setGeometry(right_x, (body_h - rh) // 2, rw, rh)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.relayout_slots()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.relayout_slots()

    def _ensure_cache(self) -> QPixmap:
        dpr = float(self.devicePixelRatioF() or 1.0)
        sz = self.size()
        if self._bg_cache is not None and self._cache_sz == sz and abs(self._cache_dpr - dpr) < 0.01:
            return self._bg_cache

        pix = QPixmap(max(1, round(sz.width() * dpr)), max(1, round(sz.height() * dpr)))
        pix.setDevicePixelRatio(dpr)
        painter = QPainter(pix)
        w, h = float(sz.width()), float(sz.height())

        painter.fillRect(QRectF(0.0, 0.0, w, h), QColor("#F9F5EA"))

        # 紧凑单行顶栏：五线谱在双底边上方优雅居中，线距随高度自适应
        body_h = max(24.0, h - 5.0)
        line_gap = 5.5 if h <= 56.0 else 9.0
        stave_h = line_gap * 4.0
        top_y = (body_h - stave_h) * 0.5
        painter.setPen(QPen(QColor(175, 164, 142, 86), 1.0))
        for idx in range(5):
            y = round(top_y + idx * line_gap) + 0.5
            painter.drawLine(QPointF(0.0, y), QPointF(w, y))

        painter.setPen(QPen(QColor(PALETTE["barline_heavy"]), 1.5))
        painter.drawLine(QPointF(0.0, h - 4.5), QPointF(w, h - 4.5))
        painter.setPen(QPen(QColor(PALETTE["stave_line"]), 1.0))
        painter.drawLine(QPointF(0.0, h - 0.5), QPointF(w, h - 0.5))
        painter.end()

        self._bg_cache = pix
        self._cache_sz = QSize(sz)
        self._cache_dpr = dpr
        return pix

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        cache = self._ensure_cache()
        dirty = event.rect()
        dpr = cache.devicePixelRatio()
        src = QRectF(dirty.x() * dpr, dirty.y() * dpr, dirty.width() * dpr, dirty.height() * dpr)
        painter = QPainter(self)
        painter.drawPixmap(QRectF(dirty), cache, src)


@dataclass
class _InkRipple:
    """记录单个水墨声波点击扩散波纹。"""

    origin: QPointF
    elapsed_ms: float = 0.0
    duration_ms: float = 650.0


class EngravedInkButton(QPushButton):
    """雕版黑金印章按钮：原生高刷（120Hz/144Hz+）、静态底板 QPixmap 缓存、水墨波纹与焦点双线呼吸。"""

    OUTER_PAD = 5

    def __init__(
        self,
        text: str = "",
        *,
        hero: bool = False,
        compact: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(text, parent)
        self._hero = hero
        self._compact = compact and (not hero)
        self._hover_t = 0.0
        self._target_hover = 0.0
        self._focus_t = 0.0
        self._target_focus = 0.0
        self._press_t = 0.0
        self._target_press = 0.0
        self._strike_ms = -1.0

        self._running_visual = False
        self._running_text = "正在提取分离音轨…"
        self._idle_text = text

        self._mouse_pos = QPointF(0.5, 0.5)
        self._target_mouse_pos = QPointF(0.5, 0.5)
        self._elapsed_ms = 0.0
        self._idle_accum_ms = 0.0
        self._ripples: List[_InkRipple] = []

        # 缓存静态铜版渐变基底，避免每帧重建渐变对象
        self._plate_cache: Optional[QPixmap] = None
        self._plate_cache_key: Optional[Tuple[int, int, float, bool, bool]] = None

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFont(resolve_serif_font(11.0 if hero else (9.2 if self._compact else 10.0), title=True, bold=True))
        btn_h = 54 if hero else (34 if self._compact else 42)
        self.setMinimumHeight(btn_h)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding if hero else QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

    def setText(self, text: str) -> None:  # noqa: N802
        if not self._running_visual:
            self._idle_text = text
        super().setText(text)
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        txt_w = fm.horizontalAdvance(self.text() or "开始音轨分离提取")
        if not self._hero and not self.icon().isNull():
            iw = self.iconSize().width() or 12
            txt_w += iw + 5
        pad_x = 74 if self._hero else (26 if self._compact else 40)
        btn_h = 54 if self._hero else (34 if self._compact else 42)
        min_w = 120 if not self._compact else 82
        return QSize(max(txt_w + pad_x, min_w), btn_h)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        btn_h = 54 if self._hero else (34 if self._compact else 42)
        return QSize(82 if self._compact else 130, btn_h)

    def set_running_visual(self, running: bool, running_text: str = "正在提取分离音轨…") -> None:
        """切换主按钮为行板运转态或就绪态：运转中维持深墨雕版流光，绝不变灰。"""
        self._running_visual = running
        self._running_text = running_text
        self._plate_cache = None
        if running:
            super().setText(running_text)
            self.setCursor(Qt.CursorShape.WaitCursor)
            self._wake_clock()
        else:
            super().setText(self._idle_text)
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if self.isEnabled() else Qt.CursorShape.ForbiddenCursor
            )
        self.update()

    def _wake_clock(self) -> None:
        if self.isVisible() and (self._hero or self._has_active_motion()):
            _get_clock().register(self, self._step)

    def _has_active_motion(self) -> bool:
        return (
            abs(self._target_hover - self._hover_t) > 0.003
            or abs(self._target_focus - self._focus_t) > 0.003
            or abs(self._target_press - self._press_t) > 0.003
            or self._focus_t > 0.02
            or self._strike_ms >= 0.0
            or bool(self._ripples)
            or self._running_visual
            or abs(self._target_mouse_pos.x() - self._mouse_pos.x()) > 0.002
            or abs(self._target_mouse_pos.y() - self._mouse_pos.y()) > 0.002
        )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._hero or self._has_active_motion():
            _get_clock().register(self, self._step)

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._plate_cache = None
            if not self._running_visual:
                self.setCursor(
                    Qt.CursorShape.PointingHandCursor
                    if self.isEnabled()
                    else Qt.CursorShape.ForbiddenCursor
                )
            self._wake_clock()
            self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._target_hover = 1.0
        if hasattr(event, "position"):
            plate = self._base_plate_rect()
            pos = event.position()
            nx = max(0.0, min(1.0, (pos.x() - plate.left()) / max(plate.width(), 1.0)))
            ny = max(0.0, min(1.0, (pos.y() - plate.top()) / max(plate.height(), 1.0)))
            pt = QPointF(nx, ny)
            self._mouse_pos = pt
            self._target_mouse_pos = pt
        self._wake_clock()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._target_hover = 0.0
        self._target_press = 0.0
        self._target_mouse_pos = QPointF(0.5, 0.5)
        self._wake_clock()
        super().leaveEvent(event)

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        self._target_focus = 1.0
        self._wake_clock()
        super().focusInEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        self._target_focus = 0.0
        self._wake_clock()
        super().focusOutEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        plate = self._base_plate_rect()
        nx = (event.position().x() - plate.left()) / max(plate.width(), 1.0)
        ny = (event.position().y() - plate.top()) / max(plate.height(), 1.0)
        self._target_mouse_pos = QPointF(max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))
        self._wake_clock()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._target_press = 1.0
            self._spawn_ripple(event.position())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._target_press = 0.0
        self._wake_clock()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and self.isEnabled():
            self._spawn_ripple(QPointF(self.width() * 0.5, self.height() * 0.5))
        super().keyPressEvent(event)

    def _spawn_ripple(self, pos: QPointF) -> None:
        self._ripples.append(_InkRipple(origin=QPointF(pos), elapsed_ms=0.0, duration_ms=640.0))
        self._strike_ms = 0.0
        self._wake_clock()

    def _on_tick(self) -> None:
        """供离屏/测试快速步进单帧（~16ms）。"""
        self._step(16.0, self._elapsed_ms + 16.0)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        self._elapsed_ms += dt_ms

        # 真实时间指数插值，保证任意屏幕刷新率(60/120/144Hz+)手感速度一致
        k_hover = 1.0 - math.exp(-dt_ms / 62.0)
        k_focus = 1.0 - math.exp(-dt_ms / 62.0)
        k_press = 1.0 - math.exp(-dt_ms / 28.0)
        k_mouse = 1.0 - math.exp(-dt_ms / 40.0)

        self._hover_t += (self._target_hover - self._hover_t) * k_hover
        self._focus_t += (self._target_focus - self._focus_t) * k_focus
        self._press_t += (self._target_press - self._press_t) * k_press

        mx = self._mouse_pos.x() + (self._target_mouse_pos.x() - self._mouse_pos.x()) * k_mouse
        my = self._mouse_pos.y() + (self._target_mouse_pos.y() - self._mouse_pos.y()) * k_mouse
        self._mouse_pos = QPointF(mx, my)

        if abs(self._target_hover - self._hover_t) < 0.002:
            self._hover_t = self._target_hover
        if abs(self._target_focus - self._focus_t) < 0.002:
            self._focus_t = self._target_focus
        if abs(self._target_press - self._press_t) < 0.002:
            self._press_t = self._target_press

        if self._strike_ms >= 0.0:
            self._strike_ms += dt_ms
            if self._strike_ms > 380.0:
                self._strike_ms = -1.0

        if self._ripples:
            alive_ripples: List[_InkRipple] = []
            for rp in self._ripples:
                rp.elapsed_ms += dt_ms
                if rp.elapsed_ms < rp.duration_ms:
                    alive_ripples.append(rp)
            self._ripples = alive_ripples

        if not self.isVisible():
            return False

        active_motion = self._has_active_motion()
        in_idle_sheen = self._hero and (0.58 <= ((self._elapsed_ms % 7200.0) / 7200.0) <= 0.96)
        if active_motion or in_idle_sheen:
            self._idle_accum_ms = 0.0
            self.update()
            return True

        if self._hero:
            # 纯静止呼吸态以极低开销节流刷新，避免无交互时抢占切换动画带宽
            self._idle_accum_ms += dt_ms
            if self._idle_accum_ms >= 42.0:
                self._idle_accum_ms = 0.0
                self.update()
            return True

        return False

    def _base_plate_rect(self) -> QRectF:
        pad = float(self.OUTER_PAD)
        return QRectF(pad, pad, max(self.width() - pad * 2.0, 20.0), max(self.height() - pad * 2.0, 20.0))

    def _get_plate_pixmap(self, w: int, h: int, dpr: float) -> QPixmap:
        """缓存纯黑金铜版渐变底板图像，彻底避免每帧重新分配渲染渐变。"""
        key = (w, h, round(dpr, 2), self._running_visual, self.isEnabled())
        if self._plate_cache is not None and self._plate_cache_key == key:
            return self._plate_cache

        pix = QPixmap(max(1, round(w * dpr)), max(1, round(h * dpr)))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        grad = QLinearGradient(QPointF(0.0, 0.0), QPointF(float(w), float(h)))
        if self._running_visual:
            grad.setColorAt(0.0, QColor("#2E2922"))
            grad.setColorAt(0.52, QColor("#1F1B16"))
            grad.setColorAt(1.0, QColor("#2B261F"))
        else:
            grad.setColorAt(0.0, QColor("#29251F"))
            grad.setColorAt(0.55, QColor("#1B1814"))
            grad.setColorAt(1.0, QColor("#25211B"))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawRoundedRect(QRectF(0.0, 0.0, float(w), float(h)), 2.0, 2.0)
        painter.end()

        self._plate_cache = pix
        self._plate_cache_key = key
        return pix

    def _draw_plate_label(self, painter: QPainter, plate: QRectF, fg_color: QColor) -> None:
        """在非 Hero 墨印按钮上居中绘制矢量图标与文本。"""
        label = self.text()
        painter.setPen(fg_color)
        icon = self.icon()
        if icon.isNull():
            painter.drawText(plate, Qt.AlignmentFlag.AlignCenter, label)
            return
        isz = self.iconSize()
        iw = isz.width() if isz.width() > 0 else 12
        ih = isz.height() if isz.height() > 0 else 12
        gap = 5.0
        text_w = painter.fontMetrics().horizontalAdvance(label)
        total_w = iw + (gap + text_w if label else 0.0)
        sx = plate.center().x() - total_w * 0.5
        iy = round(plate.center().y() - ih * 0.5)
        mode = QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled
        pix = icon.pixmap(QSize(iw, ih), mode)
        painter.drawPixmap(QPointF(sx, float(iy)), pix)
        if label:
            txt_rect = QRectF(sx + iw + gap, plate.top(), text_w + 4.0, plate.height())
            painter.drawText(txt_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        base_plate = self._base_plate_rect()

        if not self.isEnabled() and not self._running_visual:
            painter.setPen(QPen(QColor("#C2B8A4"), 1.0))
            painter.setBrush(QColor("#D6CEBE"))
            painter.drawRoundedRect(base_plate, 2.0, 2.0)
            painter.setFont(self.font())
            self._draw_plate_label(painter, base_plate, QColor("#847B6A"))
            return

        dy = (-1.0 * self._hover_t if not self._running_visual else 0.0) + (1.5 * self._press_t)
        scale_press = 1.0 - 0.008 * self._press_t
        plate = QRectF(base_plate)
        if abs(1.0 - scale_press) > 1e-4:
            cx, cy = plate.center().x(), plate.center().y()
            plate = QRectF(
                cx - plate.width() * 0.5 * scale_press,
                cy - plate.height() * 0.5 * scale_press,
                plate.width() * scale_press,
                plate.height() * scale_press,
            )
        plate.translate(0.0, dy)

        # ---- A. 外部焦点呼吸对位双框 ----
        focus_strength = max(self._focus_t, 0.0)
        if focus_strength > 0.02:
            breath = 0.5 + 0.5 * math.sin(self._elapsed_ms * 0.003)
            if breath > 0.05:
                glow_rect = plate.adjusted(-4.0 - 2.0 * breath, -4.0 - 2.0 * breath, 4.0 + 2.0 * breath, 4.0 + 2.0 * breath)
                glow_col = QColor(123, 99, 58, round(focus_strength * (52 * (1.0 - 0.65 * breath))))
                painter.setPen(QPen(glow_col, 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(glow_rect, 3.0, 3.0)

            inner_gap = plate.adjusted(-2.5, -2.5, 2.5, 2.5)
            painter.setPen(QPen(QColor(246, 241, 229, round(210 * focus_strength)), 1.4))
            painter.drawRoundedRect(inner_gap, 2.5, 2.5)

            frame_col = _lerp_color(QColor(123, 99, 58), QColor(34, 31, 26), breath * 0.7)
            frame_col.setAlpha(round(225 * focus_strength))
            outer_frame = plate.adjusted(-4.0, -4.0, 4.0, 4.0)
            painter.setPen(QPen(frame_col, 1.5))
            painter.drawRoundedRect(outer_frame, 3.0, 3.0)

        # ---- B. 投影 ----
        shadow_alpha = round((48 + 18 * self._hover_t) * (1.0 - 0.7 * self._press_t))
        if shadow_alpha > 4:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(26, 22, 16, shadow_alpha))
            painter.drawRoundedRect(plate.translated(0.0, 2.2 - 1.2 * self._press_t), 2.5, 2.5)

        # ---- C. 预缓存黑金基底贴图 + 边框 ----
        dpr = float(self.devicePixelRatioF() or 1.0)
        plate_w = max(1, round(plate.width()))
        plate_h = max(1, round(plate.height()))
        cached_bg = self._get_plate_pixmap(plate_w, plate_h, dpr)
        painter.drawPixmap(plate.topLeft(), cached_bg)
        painter.setPen(QPen(QColor("#3E3629" if self._hover_t > 0.3 or self._running_visual else "#0E0D0B"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(plate, 2.0, 2.0)

        # ---- D. 内部动效层 ----
        painter.save()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(plate.adjusted(0.8, 0.8, -0.8, -0.8), 1.8, 1.8)
        painter.setClipPath(clip_path)

        if self._hero:
            breathe = 0.5 + 0.5 * math.sin(self._elapsed_ms * 0.0012)
            base_op = 0.50 + 0.22 * breathe
            active_op = max(base_op, max(self._hover_t, focus_strength) * 0.96, 1.0 if self._running_visual else 0.0)
            drift_x = 6.0 * math.sin(self._elapsed_ms * 0.0028) if self._running_visual else 0.0
            span_scale = 0.99 + 0.02 * breathe + 0.015 * self._hover_t

            stave_w = plate.width() * span_scale
            sx0 = plate.center().x() - stave_w * 0.5 + drift_x
            sx1 = sx0 + stave_w
            stave_top = plate.center().y() - 9.0

            stave_grad = QLinearGradient(QPointF(sx0, 0), QPointF(sx1, 0))
            line_alpha = round(25 * active_op)
            stave_grad.setColorAt(0.0, QColor(235, 222, 194, 0))
            stave_grad.setColorAt(0.12, QColor(235, 222, 194, line_alpha))
            stave_grad.setColorAt(0.88, QColor(235, 222, 194, line_alpha))
            stave_grad.setColorAt(1.0, QColor(235, 222, 194, 0))

            painter.setPen(QPen(stave_grad, 1.0))
            for i in range(5):
                sy = round(stave_top + i * 4.5) + 0.5
                painter.drawLine(QPointF(sx0, sy), QPointF(sx1, sy))

        spot_alpha = max(self._hover_t, focus_strength * 0.65)
        if spot_alpha > 0.02 and not self._running_visual:
            fx = self._mouse_pos.x() if self._hover_t >= focus_strength * 0.5 else 0.5
            fy = self._mouse_pos.y() if self._hover_t >= focus_strength * 0.5 else 0.5
            center_pt = QPointF(plate.left() + plate.width() * fx, plate.top() + plate.height() * fy)
            radius = 155.0 if self._hover_t > 0.2 else 190.0
            rg = QRadialGradient(center_pt, radius)
            rg.setColorAt(0.0, QColor(248, 236, 208, round(58 * spot_alpha)))
            rg.setColorAt(0.42, QColor(176, 146, 94, round(24 * spot_alpha)))
            rg.setColorAt(0.75, QColor(176, 146, 94, 0))
            painter.fillRect(plate, rg)

        sheen_pos: Optional[float] = None
        sheen_strength = 0.0
        if self._running_visual:
            sheen_pos = (self._elapsed_ms % 1850.0) / 1850.0
            sheen_strength = 1.0
        elif self._hero and self._hover_t < 0.05:
            cycle = (self._elapsed_ms % 7200.0) / 7200.0
            if 0.60 <= cycle <= 0.94:
                sheen_pos = (cycle - 0.60) / 0.34
                sheen_strength = 0.72

        if sheen_pos is not None:
            band_w = plate.width() * 0.42
            x_center = plate.left() - band_w * 0.6 + (plate.width() + band_w * 1.4) * sheen_pos
            sg = QLinearGradient(
                QPointF(x_center - band_w * 0.5, plate.top()),
                QPointF(x_center + band_w * 0.5, plate.bottom()),
            )
            a_core = round(44 * sheen_strength)
            a_edge = round(12 * sheen_strength)
            sg.setColorAt(0.0, QColor(250, 240, 216, 0))
            sg.setColorAt(0.36, QColor(248, 238, 214, a_edge))
            sg.setColorAt(0.50, QColor(250, 240, 216, a_core))
            sg.setColorAt(0.64, QColor(248, 238, 214, a_edge))
            sg.setColorAt(1.0, QColor(250, 240, 216, 0))
            painter.fillRect(plate, sg)

        for rp in self._ripples:
            p = max(0.0, min(1.0, rp.elapsed_ms / rp.duration_ms))
            ease_p = _ease_out_cubic(p)
            max_r = max(plate.width(), plate.height()) * 0.95
            r_bloom = 10.0 + max_r * ease_p
            fade_out = max(0.0, 1.0 - p)

            bg_rg = QRadialGradient(rp.origin, r_bloom)
            bg_rg.setColorAt(0.0, QColor(248, 238, 214, round(105 * fade_out)))
            bg_rg.setColorAt(0.50, QColor(196, 169, 118, round(48 * fade_out)))
            bg_rg.setColorAt(0.78, QColor(196, 169, 118, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bg_rg)
            painter.drawEllipse(rp.origin, r_bloom, r_bloom)

            if p > 0.06:
                ring_p = min(1.0, (p - 0.06) / 0.94)
                r_wave = 10.0 + max_r * 1.05 * _ease_out_cubic(ring_p)
                ring_alpha = round(175 * max(0.0, 1.0 - ring_p))
                ring_w = 1.5 - 0.9 * ring_p
                painter.setPen(QPen(QColor(244, 230, 198, ring_alpha), ring_w))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(rp.origin, r_wave, r_wave)

        if self._running_visual:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(194, 166, 114, 155))
            painter.drawRect(QRectF(plate.left(), plate.bottom() - 2.0, plate.width(), 2.0))

        if self._press_t > 0.2:
            painter.setPen(QPen(QColor(0, 0, 0, round(115 * self._press_t)), 2.0))
            painter.drawLine(QPointF(plate.left() + 1, plate.top() + 1), QPointF(plate.right() - 1, plate.top() + 1))
        else:
            top_hilite = round(42 + 26 * self._hover_t)
            painter.setPen(QPen(QColor(248, 244, 234, top_hilite), 1.0))
            painter.drawLine(QPointF(plate.left() + 1, plate.top() + 1), QPointF(plate.right() - 1, plate.top() + 1))

        painter.restore()

        # ---- E. 四角 L 型铜版对位书角标 ----
        if self._hero or self._hover_t > 0.05 or focus_strength > 0.05:
            engage = max(self._hover_t, focus_strength)
            offset = 4.0 + 2.0 * (1.0 - engage) + 1.2 * self._press_t
            arm = 7.0 - 1.0 * self._press_t
            c_alpha = round(90 + 130 * engage + 25 * self._press_t)
            painter.setPen(QPen(QColor(242, 226, 190, min(255, c_alpha)), 1.0))
            x0, y0 = plate.left() + offset, plate.top() + offset
            x1, y1 = plate.right() - offset, plate.bottom() - offset
            painter.drawPolyline([QPointF(x0, y0 + arm), QPointF(x0, y0), QPointF(x0 + arm, y0)])
            painter.drawPolyline([QPointF(x1 - arm, y0), QPointF(x1, y0), QPointF(x1, y0 + arm)])
            painter.drawPolyline([QPointF(x0, y1 - arm), QPointF(x0, y1), QPointF(x0 + arm, y1)])
            painter.drawPolyline([QPointF(x1 - arm, y1), QPointF(x1, y1), QPointF(x1, y1 - arm)])

        # ---- F. 矢量音符与双小节排印 ----
        fg_color = QColor("#F4EDE0" if self._running_visual else PALETTE["seal_ink_fg"])
        painter.setFont(self.font())
        label = self.text()

        if self._hero:
            fm = painter.fontMetrics()
            text_w = fm.horizontalAdvance(label)
            note_w = 16.0
            bar_w = 9.0
            gap = 9.0
            total_w = note_w + gap + text_w + gap + bar_w
            start_x = plate.center().x() - total_w * 0.5
            mid_y = plate.center().y()

            note_dy, note_rot, note_scale = 0.0, 0.0, 1.0
            if self._running_visual:
                beat = 0.5 + 0.5 * math.sin(self._elapsed_ms * 0.0068)
                note_dy = -2.0 * beat
                note_scale = 0.98 + 0.10 * beat
            elif 0.0 <= self._strike_ms <= 380.0:
                s = self._strike_ms / 380.0
                if s < 0.35:
                    k = s / 0.35
                    note_dy = -2.0 + 4.5 * k
                    note_rot = -8.0 + 12.0 * k
                    note_scale = 1.08 - 0.18 * k
                else:
                    k = (s - 0.35) / 0.65
                    note_dy = 2.5 * (1.0 - k)
                    note_rot = 4.0 * (1.0 - k)
                    note_scale = 0.90 + 0.10 * k
            else:
                hf = max(self._hover_t, focus_strength)
                note_dy = -1.5 * hf
                note_rot = -7.0 * hf
                note_scale = 1.0 + 0.07 * hf

            painter.save()
            painter.translate(start_x + note_w * 0.5, mid_y + note_dy)
            painter.rotate(note_rot)
            painter.scale(note_scale * 0.82, note_scale * 0.82)
            painter.translate(-10.0, -10.0)

            painter.save()
            painter.translate(6.2, 14.6)
            painter.rotate(-18.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fg_color)
            painter.drawEllipse(QPointF(0.0, 0.0), 3.3, 2.3)
            painter.restore()

            note_path = QPainterPath()
            note_path.moveTo(9.1, 14.0)
            note_path.lineTo(9.1, 3.8)
            note_path.lineTo(16.2, 6.0)
            note_path.lineTo(16.2, 8.2)
            note_path.lineTo(9.1, 6.2)
            painter.setPen(QPen(fg_color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(note_path)
            painter.restore()

            painter.setPen(fg_color)
            txt_rect = QRectF(start_x + note_w + gap, plate.top(), text_w + 4.0, plate.height())
            painter.drawText(txt_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

            bar_op = 0.45 + 0.45 * max(self._hover_t, focus_strength)
            bar_dx = 2.0 * max(self._hover_t, focus_strength)
            bar_col = QColor(fg_color)
            bar_col.setAlphaF(min(1.0, bar_op))
            bx = start_x + note_w + gap + text_w + gap + bar_dx
            by0, by1 = mid_y - 5.5, mid_y + 5.5
            painter.setPen(QPen(bar_col, 1.1))
            painter.drawLine(QPointF(bx + 2.0, by0), QPointF(bx + 2.0, by1))
            painter.setPen(QPen(bar_col, 2.1))
            painter.drawLine(QPointF(bx + 6.2, by0), QPointF(bx + 6.2, by1))
        else:
            self._draw_plate_label(painter, plate, fg_color)


class SlidingSegmentedControl(QWidget):
    """高刷墨印滑块分段切换控件（同步屏幕 120/144Hz+ 刷新率平滑滑动）。"""

    selection_changed = Signal(object)  # value

    def __init__(
        self,
        items: Sequence[Tuple[object, str]],
        *,
        initial_value: Optional[object] = None,
        accent_style: bool = False,
        compact: bool = False,
        disabled_values: Optional[Sequence[object]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._items: List[Tuple[object, str]] = list(items)
        self._disabled_values = set(disabled_values or ())
        self._accent_style = accent_style
        self._compact = compact
        self._hover_idx = -1
        self._current_idx = 0
        if initial_value is not None:
            for idx, (val, _) in enumerate(self._items):
                if val == initial_value:
                    self._current_idx = idx
                    break

        self._pill_x = 0.0
        self._pill_w = 0.0
        self._start_x = 0.0
        self._start_w = 0.0
        self._end_x = 0.0
        self._end_w = 0.0
        self._anim_ms = 0.0
        self._anim_dur = 230.0
        self._animating = False
        self._initialized_geom = False

        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(29 if compact else 34)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFont(resolve_serif_font(9.5 if compact else 10.5, title=(not compact), bold=True))

    def _settle_selection(self) -> None:
        """切窗或布局变化中断动画时，立即对齐当前项。"""
        if self._animating:
            _get_clock().unregister(self)
        self._hover_idx = -1
        self._animate_to_index(self._current_idx, animate=False)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._settle_selection()
        super().hideEvent(event)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.ActivationChange, QEvent.Type.FontChange):
            self._settle_selection()

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        if not self._animating:
            return False
        self._anim_ms += dt_ms
        t = min(1.0, self._anim_ms / self._anim_dur)
        k = _ease_out_cubic(t)
        self._pill_x = self._start_x + (self._end_x - self._start_x) * k
        self._pill_w = self._start_w + (self._end_w - self._start_w) * k
        self.update()
        if t >= 1.0:
            self._animating = False
            self._pill_x = self._end_x
            self._pill_w = self._end_w
            return False
        return True

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        pad = 24 if self._compact else 34
        total_w = sum(fm.horizontalAdvance(lbl) + pad for _, lbl in self._items) + 8
        return QSize(max(total_w, 128), self.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = self.sizeHint()
        return QSize(min(hint.width(), 170), self.height())

    def current_value(self) -> object:
        """返回当前选中项的值。"""
        return self._items[self._current_idx][0]

    def set_disabled_values(self, values: Sequence[object]) -> None:
        """动态更新不可选的分段值集合。"""
        self._disabled_values = set(values)
        self.update()

    def set_current_value(self, value: object, *, emit: bool = False, animate: bool = True) -> None:
        """以编程方式切换当前激活项并驱动墨印滑块高刷平滑过渡。"""
        target_idx = None
        for idx, (val, _) in enumerate(self._items):
            if val == value:
                target_idx = idx
                break
        if target_idx is None:
            return
        if target_idx == self._current_idx:
            if emit:
                self.selection_changed.emit(value)
            return

        self._current_idx = target_idx
        self._animate_to_index(target_idx, animate=animate)
        if emit:
            self.selection_changed.emit(value)

    def _segment_rects(self) -> List[QRectF]:
        count = max(len(self._items), 1)
        margin = 3.0 if not self._compact else 2.5
        inner_w = max(self.width() - margin * 2, 10.0)
        inner_h = max(self.height() - margin * 2, 10.0)
        fm = self.fontMetrics()
        weights = [max(fm.horizontalAdvance(lbl) + (24 if self._compact else 32), 52) for _, lbl in self._items]
        weight_sum = max(sum(weights), 1)

        rects: List[QRectF] = []
        cursor_x = margin
        for idx, wt in enumerate(weights):
            seg_w = (inner_w - (cursor_x - margin)) if idx == count - 1 else (inner_w * wt / weight_sum)
            rects.append(QRectF(cursor_x, margin, seg_w, inner_h))
            cursor_x += seg_w
        return rects

    def _animate_to_index(self, idx: int, animate: bool = True) -> None:
        rects = self._segment_rects()
        if not rects or idx >= len(rects):
            return
        target = rects[idx]
        if not animate or not self._initialized_geom or self.width() <= 10 or not self.isVisible():
            self._animating = False
            self._pill_x = target.x()
            self._pill_w = target.width()
            self._initialized_geom = True
            self.update()
            return

        self._start_x = self._pill_x
        self._start_w = self._pill_w
        self._end_x = target.x()
        self._end_w = target.width()
        self._anim_ms = 0.0
        self._animating = True
        _get_clock().register(self, self._step)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._settle_selection()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        hovered = -1
        for idx, rect in enumerate(self._segment_rects()):
            if rect.contains(pos):
                hovered = idx
                break
        if hovered != self._hover_idx:
            self._hover_idx = hovered
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            pos = event.position()
            for idx, rect in enumerate(self._segment_rects()):
                if rect.contains(pos):
                    val = self._items[idx][0]
                    if val in self._disabled_values:
                        break
                    if idx != self._current_idx:
                        self.set_current_value(val, emit=True, animate=True)
                    break
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        outer_rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        track_bg = QColor("#EAE2D0" if self._compact else "#EFE9DA")
        painter.setPen(QPen(QColor(PALETTE["barline"]), 1.0))
        painter.setBrush(track_bg)
        painter.drawRoundedRect(outer_rect, 2.0, 2.0)

        rects = self._segment_rects()
        if not self._initialized_geom and rects:
            t = rects[self._current_idx]
            self._pill_x = t.x()
            self._pill_w = t.width()
            self._initialized_geom = True

        if 0 <= self._hover_idx < len(rects) and self._hover_idx != self._current_idx:
            if self._items[self._hover_idx][0] not in self._disabled_values:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(PALETTE["paper_hover"]))
                painter.drawRoundedRect(rects[self._hover_idx].adjusted(1, 1, -1, -1), 1.5, 1.5)

        margin_v = 2.5 if self._compact else 3.0
        pill_rect = QRectF()
        if self._pill_w > 2.0:
            pill_rect = QRectF(self._pill_x, margin_v, self._pill_w, self.height() - margin_v * 2.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(PALETTE["seal_ink_bg"]))
            painter.drawRoundedRect(pill_rect, 1.8, 1.8)

        font = QFont(self.font())
        for idx, ((val, label), rect) in enumerate(zip(self._items, rects)):
            is_sel = idx == self._current_idx
            is_item_disabled = (not self.isEnabled()) or (val in self._disabled_values)
            font.setWeight(QFont.Weight.Bold if is_sel or not self._compact else QFont.Weight.DemiBold)
            painter.setFont(font)
            if is_item_disabled and not is_sel:
                painter.setPen(QColor("#B0A590"))
            elif not self.isEnabled():
                painter.setPen(QColor("#A09582"))
            elif idx == self._hover_idx:
                painter.setPen(QColor(PALETTE["ink_deep"]))
            else:
                painter.setPen(QColor(PALETTE["ink_sub"]))
            display_txt = painter.fontMetrics().elidedText(
                label, Qt.TextElideMode.ElideRight, max(int(rect.width()) - 6, 12)
            )
            # 滑块经过文字时，仅将深色底块覆盖的部分反白。
            if not self.isEnabled() or not pill_rect.contains(rect):
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, display_txt)
            if self.isEnabled() and pill_rect.intersects(rect):
                painter.save()
                painter.setClipRect(pill_rect, Qt.ClipOperation.IntersectClip)
                painter.setPen(QColor(PALETTE["seal_ink_fg"]))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, display_txt)
                painter.restore()


class AnimatedStackedWidget(QStackedWidget):
    """支持乐谱书页高刷左右轻翻动画的多页面容器。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._overlay: Optional[_TransitionOverlay] = None

    def setCurrentIndexAnimated(self, target_index: int) -> None:  # noqa: N802
        """从当前页以屏幕原生刷新率平滑轻翻至目标页面。"""
        old_idx = self.currentIndex()
        if target_index == old_idx or target_index < 0 or target_index >= self.count():
            self.setCurrentIndex(target_index)
            return

        if not self.isVisible() or self.width() <= 20 or self.height() <= 20:
            self.setCurrentIndex(target_index)
            return

        old_widget = self.widget(old_idx)
        new_widget = self.widget(target_index)
        if old_widget is None or new_widget is None:
            self.setCurrentIndex(target_index)
            return

        def _render_parchment_snapshot(w: QWidget) -> QPixmap:
            dpr = float(self.devicePixelRatioF() or 1.0)
            sz = self.size()
            pix = QPixmap(max(1, round(sz.width() * dpr)), max(1, round(sz.height() * dpr)))
            pix.setDevicePixelRatio(dpr)
            pix.fill(QColor(PALETTE["paper_sheet"]))
            w.render(pix, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
            return pix

        old_pix = _render_parchment_snapshot(old_widget)
        self.setCurrentIndex(target_index)
        new_widget.setGeometry(self.rect())
        if new_widget.layout() is not None:
            new_widget.layout().activate()
        new_pix = _render_parchment_snapshot(new_widget)

        direction = 1 if target_index > old_idx else -1

        if self._overlay is not None:
            old_ov = self._overlay
            self._overlay = None
            _get_clock().unregister(old_ov)
            try:
                old_ov.hide()
                old_ov.deleteLater()
            except RuntimeError:
                pass

        overlay = _TransitionOverlay(old_pix, new_pix, direction, self)
        overlay.destroyed.connect(lambda _obj=None, target=overlay: self._on_overlay_destroyed(target))
        overlay.setGeometry(self.rect())
        overlay.show()
        overlay.raise_()
        self._overlay = overlay

    def _on_overlay_destroyed(self, target: QWidget) -> None:
        if self._overlay is target:
            self._overlay = None


class _TransitionOverlay(QWidget):
    """仅在翻页 230ms 期间存在的高刷书页平滑渲染覆层（免整屏图片透明乘法，稳跑 160Hz）。"""

    def __init__(
        self,
        old_pix: QPixmap,
        new_pix: QPixmap,
        direction: int,
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self._old_pix = old_pix
        self._new_pix = new_pix
        self._direction = direction
        self._elapsed = 0.0
        self._duration = 230.0
        self._progress = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        _get_clock().register(self, self._step)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        self._elapsed += dt_ms
        t = min(1.0, self._elapsed / self._duration)
        self._progress = _ease_out_cubic(t)
        self.update()
        if t >= 1.0:
            self.hide()
            self.deleteLater()
            return False
        return True

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        p = self._progress
        w = float(self.width())
        h = float(self.height())
        painter.fillRect(self.rect(), QColor(PALETTE["paper_sheet"]))

        # 分段零开销纯不透明块拷贝（opacity=1.0 触发 Qt SIMD memcpy）：
        # 前半程旧页顺滑推出 + 纸影渐合；后半程新页从旁轻落滑入 + 纸纱迅速褪去
        shift = min(w * 0.055, 56.0)
        if p < 0.38:
            sub = p / 0.38
            dx = -self._direction * shift * sub
            painter.drawPixmap(QPointF(dx, 0.0), self._old_pix)
            veil_alpha = round(170 * sub)
            if veil_alpha > 0:
                painter.fillRect(QRectF(0.0, 0.0, w, h), QColor(246, 241, 229, veil_alpha))
        else:
            sub = (p - 0.38) / 0.62
            dx = self._direction * shift * (1.0 - sub)
            painter.drawPixmap(QPointF(dx, 0.0), self._new_pix)
            veil_alpha = round(170 * (1.0 - sub))
            if veil_alpha > 0:
                painter.fillRect(QRectF(0.0, 0.0, w, h), QColor(246, 241, 229, veil_alpha))


class AudioLevelMeter(QWidget):
    """古典水墨 BPM 节拍律动音柱：按当前 BPM 强弱拍自动上下对称跳动，高刷流畅且隐藏自动休眠。"""

    def __init__(
        self,
        bars: int = 9,
        *,
        bpm: float = 120.0,
        auto_beat: bool = True,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._bars = max(3, int(bars))
        self._bpm = max(30.0, min(300.0, float(bpm)))
        self._auto_beat = bool(auto_beat)
        self._active = False
        self._elapsed_ms = 0.0
        self._levels = [0.22] * self._bars
        self._bar_w = 2.2
        self._gap = 3.0
        total_w = int(round(self._bars * self._bar_w + (self._bars - 1) * self._gap + 8))
        self.setFixedSize(total_w, 22)
        self._update_tooltip()

    def _update_tooltip(self) -> None:
        bpm_txt = f"{self._bpm:.0f}" if abs(self._bpm - round(self._bpm)) < 0.05 else f"{self._bpm:.1f}"
        self.setToolTip(f"BPM 节拍律动 · {bpm_txt} BPM")

    def set_bpm(self, bpm: float) -> None:
        """动态更新音柱跳动速度（同步编曲台当前曲目 BPM）。"""
        clamped = max(30.0, min(300.0, float(bpm)))
        if abs(clamped - self._bpm) < 0.05:
            return
        self._bpm = clamped
        self._update_tooltip()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._auto_beat or self._active:
            _get_clock().register(self, self._step)

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def set_active(self, active: bool) -> None:
        """切换运算忙碌高亮态（忙碌时律动更饱满，空闲时保持柔和 BPM 节拍呼吸）。"""
        self._active = bool(active)
        if self.isVisible() and (self._auto_beat or self._active):
            _get_clock().register(self, self._step)
        self.update()

    def _tick(self) -> None:
        """供外部单帧预览调用。"""
        self._step(33.0, 0.0)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        if not self.isVisible():
            return False
        self._elapsed_ms += dt_ms

        beat_ms = 60000.0 / max(self._bpm, 30.0)
        total_beats = self._elapsed_ms / beat_ms
        beat_idx = int(total_beats) % 4
        beat_phase = total_beats - math.floor(total_beats)  # [0, 1)

        # 快起慢落拍点包络：第 1 拍强拍更突出，其余拍轻盈律动
        accent = 1.0 if beat_idx == 0 else (0.76 if beat_idx == 2 else 0.62)
        if beat_phase < 0.14:
            pulse = _ease_out_cubic(beat_phase / 0.14)
        else:
            pulse = math.exp(-3.4 * ((beat_phase - 0.14) / 0.86))
        beat_energy = pulse * accent

        k = 1.0 - math.exp(-dt_ms / 42.0)
        mid = (self._bars - 1) * 0.5
        amp_scale = 1.0 if self._active else 0.80
        base_floor = 0.22 if self._active else 0.17

        for i in range(self._bars):
            dist = abs(i - mid) / max(mid, 1.0)
            envelope = 1.0 - 0.42 * (dist * dist)  # 中间饱满、两侧渐收的声波轮廓
            ripple = 0.5 + 0.5 * math.sin(total_beats * math.pi * (1.0 + (i % 3) * 0.25) + i * 0.95)
            target = base_floor + amp_scale * envelope * (0.58 * beat_energy + 0.22 * ripple)
            target = max(0.14, min(0.98, target))
            self._levels[i] += (target - self._levels[i]) * k

        self.update()
        return self._auto_beat or self._active

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = float(self.height()) - 2.0
        center_y = self.height() * 0.5
        mid = (self._bars - 1) * 0.5

        base_ink = QColor(PALETTE["ink_deep"]) if self._active else QColor(PALETTE["ink_sub"])
        brass_hi = QColor(PALETTE["brass_note"])

        for i, level in enumerate(self._levels):
            bar_h = max(3.5, h * level)
            x = 4.0 + i * (self._bar_w + self._gap)
            y = center_y - bar_h * 0.5
            # 强拍高位时轻微渗出古铜淡金，与徽标黑胶金缝遥相呼应
            center_weight = max(0.0, 1.0 - abs(i - mid) / max(mid, 1.0))
            gold_mix = max(0.0, min(0.75, (level - 0.52) * 1.45 * (0.55 + 0.45 * center_weight)))
            color = _lerp_color(base_ink, brass_hi, gold_mix)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x, y, self._bar_w, bar_h), 1.1, 1.1)


class CollapsiblePanel(QWidget):
    """随着分离模式切换而高刷平滑展开/折叠高度的策略子面板。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._expanded = False
        self._cur_h = 0.0
        self._start_h = 0.0
        self._end_h = 0.0
        self._elapsed = 0.0
        self._dur = 210.0
        self._animating = False
        self.setMaximumHeight(0)
        self.setVisible(False)

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def set_expanded(self, expanded: bool, animate: bool = True) -> None:
        """展开或收起策略子区；仅在状态变化时触发高度过渡。"""
        if expanded == self._expanded:
            return
        self._expanded = expanded

        layout = self.layout()
        if layout is not None:
            layout.activate()
            ref_w = self.width() if self.width() > 60 else (self.parentWidget().width() - 24 if self.parentWidget() else 420)
            hfw = layout.heightForWidth(max(ref_w, 260)) if layout.hasHeightForWidth() else 0
            target_h = float(max(hfw, layout.sizeHint().height(), 1))
        else:
            target_h = 42.0

        if not animate or not self.isVisible() and not expanded:
            self._animating = False
            self.clearMask()
            if expanded:
                self.setVisible(True)
                self.setMaximumHeight(16777215)
            else:
                self.setMaximumHeight(0)
                self.setVisible(False)
            return

        if expanded:
            self.setVisible(True)
            self._start_h = float(max(0, self.height()))
            self._end_h = target_h
        else:
            self._start_h = float(self.height())
            self._end_h = 0.0

        self._elapsed = 0.0
        self._animating = True
        _get_clock().register(self, self._step)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        if not self._animating:
            return False
        self._elapsed += dt_ms
        t = min(1.0, self._elapsed / self._dur)
        k = _ease_out_cubic(t)
        h_val = max(0, round(self._start_h + (self._end_h - self._start_h) * k))
        self.setMaximumHeight(h_val)
        if h_val > 0 and self.width() > 0:
            self.setMask(QRegion(0, 0, self.width(), h_val))
        if t >= 1.0:
            self._animating = False
            self.clearMask()
            if self._expanded:
                self.setMaximumHeight(16777215)
            else:
                self.setVisible(False)
            return False
        return True


class SmoothProgressBar(QProgressBar):
    """古典钢笔墨线进度槽：同步高刷数值插值平滑过渡。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setRange(0, 1000)
        self.setValue(0)
        self.setTextVisible(False)
        self.setFixedHeight(7)
        self._cur_val = 0.0
        self._target_val = 0.0

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def setAnimatedPercent(self, percent: float, immediate: bool = False) -> None:
        """以 0~100 的百分比平滑更新进度条数值。"""
        clamped = max(0.0, min(100.0, float(percent)))
        target = float(round(clamped * 10))
        self._target_val = target
        if immediate or not self.isVisible() or abs(target - self._cur_val) <= 1.0:
            self._cur_val = target
            self.setValue(int(round(target)))
            return
        _get_clock().register(self, self._step)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        k = 1.0 - math.exp(-dt_ms / 55.0)
        self._cur_val += (self._target_val - self._cur_val) * k
        if abs(self._target_val - self._cur_val) < 0.8:
            self._cur_val = self._target_val
            self.setValue(int(round(self._target_val)))
            return False
        self.setValue(int(round(self._cur_val)))
        return True


class WorkflowModeCard(QFrame):
    """古典乐章模式卡片：高刷同步的左墨柱与花体 `{` 大括号展开及悬停位移过渡。"""

    clicked = Signal(str)

    def __init__(self, spec: WorkflowModeSpec, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._hovered = False
        self._selected = False
        self._locked = False
        self._hover_t = 0.0
        self._target_hover = 0.0
        self._select_t = 0.0
        self._target_select = 0.0

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("selected", False)
        self.setProperty("locked", False)

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(22, 5, 11, 5)
        self._root_layout.setSpacing(1)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)

        self.title_label = QLabel(spec.title)
        self.title_label.setObjectName("ModeTitle")
        self.title_label.setFont(resolve_serif_font(10.5, title=True, bold=True))
        self.title_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        top_row.addWidget(self.title_label)

        self.badge_label = QLabel(spec.badge)
        self.badge_label.setObjectName("BadgeInfo")
        self.badge_label.setFont(resolve_serif_font(8.8, bold=True))
        self.badge_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.badge_label)
        top_row.addStretch()

        self.status_pill = SvgIconLabel("检测中...")
        self.status_pill.setObjectName("BadgeMuted")
        self.status_pill.setFont(resolve_serif_font(8.8))
        self.status_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.status_pill)
        self._root_layout.addLayout(top_row)

        self.subtitle_label = QLabel(spec.subtitle)
        self.subtitle_label.setObjectName("ModeSubtitle")
        self.subtitle_label.setFont(resolve_serif_font(9.2))
        self.subtitle_label.setWordWrap(True)
        self._root_layout.addWidget(self.subtitle_label)

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        kh = 1.0 - math.exp(-dt_ms / 48.0)
        ks = 1.0 - math.exp(-dt_ms / 66.0)
        self._hover_t += (self._target_hover - self._hover_t) * kh
        self._select_t += (self._target_select - self._select_t) * ks

        done_h = abs(self._target_hover - self._hover_t) < 0.003
        done_s = abs(self._target_select - self._select_t) < 0.003
        if done_h:
            self._hover_t = self._target_hover
        if done_s:
            self._select_t = self._target_select

        shift = round(2.5 * self._hover_t * (1.0 - self._select_t))
        self._root_layout.setContentsMargins(22 + shift, 5, 11, 5)
        self.update()
        return not (done_h and done_s)

    def update_state(self, *, selected: bool, missing_models: List[ModelSpec]) -> None:
        """刷新卡片选中态与缺失模型锁定态，并触发高刷大括号展开/收起动画。"""
        locked = len(missing_models) > 0
        eff_selected = selected and not locked
        self._locked = locked
        self.setProperty("selected", eff_selected)
        self.setProperty("locked", locked)

        if eff_selected != self._selected:
            self._selected = eff_selected
            self._target_select = 1.0 if eff_selected else 0.0
            if self.isVisible():
                _get_clock().register(self, self._step)
            else:
                self._select_t = self._target_select

        if locked:
            self.status_pill.set_leading_icon(None)
            self.status_pill.setText(f"下载 {download_size(missing_models)}")
            self.status_pill.setObjectName("BadgeMissing")
        else:
            self.status_pill.set_leading_icon("check", PALETTE["ink_body"], size=11, gap=4)
            self.status_pill.setText("已就绪")
            self.status_pill.setObjectName("BadgeReady")

        repolish(self.status_pill)
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self._target_hover = 1.0
        _get_clock().register(self, self._step)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self._target_hover = 0.0
        _get_clock().register(self, self._step)
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.spec.mode_id)
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        base_bg = QColor("#F2ECE0") if self._locked else QColor("#FAF7EE")
        hover_bg = QColor("#EDE5D5") if self._locked else QColor(PALETTE["paper_hover"])
        sel_bg = QColor(PALETTE["paper_selected"])

        bg = _lerp_color(base_bg, hover_bg, self._hover_t)
        bg = _lerp_color(bg, sel_bg, self._select_t)

        base_border = QColor("#BDB19B") if self._locked else QColor(PALETTE["stave_line"])
        hover_border = QColor(PALETTE["brass_note"]) if self._locked else QColor(PALETTE["barline"])
        sel_border = QColor(PALETTE["barline_heavy"])

        border = _lerp_color(base_border, hover_border, self._hover_t)
        border = _lerp_color(border, sel_border, self._select_t)

        pen = QPen(border, 1.0)
        if self._locked and not self._selected:
            pen.setStyle(Qt.PenStyle.DashLine)

        painter.setPen(pen)
        painter.setBrush(bg)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.drawRoundedRect(rect, 2.0, 2.0)

        if self._select_t > 0.02:
            inner_col = QColor(23, 21, 18, round(30 * self._select_t))
            painter.setPen(QPen(inner_col, 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1.0, 1.0, -1.0, -1.0), 1.5, 1.5)

            bar_h = float(self.height()) * self._select_t
            bar_y = (float(self.height()) - bar_h) * 0.5
            painter.setPen(Qt.PenStyle.NoPen)
            bar_col = QColor(PALETTE["ink_deep"])
            bar_col.setAlphaF(self._select_t)
            painter.setBrush(bar_col)
            painter.drawRect(QRectF(0.0, bar_y, 4.0, bar_h))

            painter.save()
            scale = 0.65 + 0.35 * self._select_t
            painter.translate(13.5, float(self.height()) * 0.5 - 1.0)
            painter.scale(scale, scale)
            painter.setFont(QFont("Georgia", 17))
            brace_col = QColor(PALETTE["ink_deep"])
            brace_col.setAlphaF(self._select_t)
            painter.setPen(brace_col)
            painter.drawText(QRectF(-8.0, -14.0, 16.0, 28.0), Qt.AlignmentFlag.AlignCenter, "{")
            painter.restore()


class _FlowMeasureItem(QWidget):
    """乐谱小节流程节点与小节线分隔符：零 QGraphicsOpacityEffect，直接高刷自绘无闪烁入场。"""

    def __init__(
        self,
        text: str,
        *,
        is_chip: bool,
        is_accent: bool = False,
        delay_ms: float = 0.0,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._text = text
        self._is_chip = is_chip
        self._is_accent = is_accent
        self._delay_ms = delay_ms
        self._elapsed_ms = 0.0
        self._dur_ms = 210.0
        self._alpha = 0.0
        self._offset_x = -6.0
        self._offset_y = 2.0

        self.setFont(
            resolve_serif_font(9.0 if is_chip else 9.8, title=(not is_chip), bold=is_chip)
        )
        fm = self.fontMetrics()
        if is_chip:
            w = fm.horizontalAdvance(text) + 20
            h = max(24, fm.height() + 8)
        else:
            w = fm.horizontalAdvance(text) + 4
            h = max(24, fm.height() + 4)
        self.setFixedSize(w, h)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def start_reveal(self, immediate: bool = False) -> None:
        if immediate or not self.isVisible():
            self._alpha = 1.0
            self._offset_x = 0.0
            self._offset_y = 0.0
            self.update()
            return
        self._elapsed_ms = 0.0
        self._alpha = 0.0
        self._offset_x = -6.0
        self._offset_y = 2.0
        _get_clock().register(self, self._step)

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        self._elapsed_ms += dt_ms
        if self._elapsed_ms < self._delay_ms:
            return True
        p = min(1.0, (self._elapsed_ms - self._delay_ms) / self._dur_ms)
        k = _ease_out_cubic(p)
        self._alpha = k
        self._offset_x = -6.0 * (1.0 - k)
        self._offset_y = 2.0 * (1.0 - k)
        self.update()
        return p < 1.0

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        if self._alpha <= 0.01:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self._alpha)
        painter.translate(self._offset_x, self._offset_y)
        painter.setFont(self.font())

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        if self._is_chip:
            if self._is_accent:
                bg = QColor("#221F1A")
                bd = QColor("#171512")
                fg = QColor("#F8F4EA")
            else:
                bg = QColor(PALETTE["paper_folio"])
                bd = QColor(PALETTE["barline"])
                fg = QColor(PALETTE["ink_body"])
            painter.setPen(QPen(bd, 1.0))
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 2.0, 2.0)
            painter.setPen(fg)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._text)
        else:
            painter.setPen(QColor(PALETTE["ink_faint"]))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._text)


class PipelineFlowBar(QFrame):
    """五线谱流程预览条：底层横贯 5 条淡谱线，前景小节节点错峰无缝入场（零闪烁）。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("FlowBanner")
        self._layout = FlowLayout(self, margin=7, h_spacing=5, v_spacing=5)
        self._last_nodes: Optional[List[Tuple[str, bool]]] = None

    def set_nodes(self, nodes: List[Tuple[str, bool]]) -> None:
        """仅在流程实际变化时重建节点并播放平滑错峰渐入，彻底杜绝先亮后暗闪烁。"""
        snapshot = list(nodes)
        if self._last_nodes == snapshot:
            return
        self._last_nodes = snapshot

        while self._layout.count():
            item = self._layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                _get_clock().unregister(widget)
                widget.hide()
                widget.deleteLater()

        immediate = not self.isVisible()
        created: List[_FlowMeasureItem] = []
        for idx, (text, is_accent) in enumerate(snapshot):
            delay = idx * 42.0
            if idx > 0:
                arrow = _FlowMeasureItem("→", is_chip=False, delay_ms=max(0.0, delay - 18.0))
                self._layout.addWidget(arrow)
                created.append(arrow)
            pill = _FlowMeasureItem(text, is_chip=True, is_accent=is_accent, delay_ms=delay)
            self._layout.addWidget(pill)
            created.append(pill)

        self._layout.invalidate()
        self.updateGeometry()
        for item_w in created:
            item_w.start_reveal(immediate=immediate)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())

        painter.setPen(QPen(QColor(PALETTE["stave_line"]), 1.0))
        painter.setBrush(QColor(PALETTE["paper_recess"]))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 2.0, 2.0)

        top_y = max(6.0, (h - 32.0) * 0.5)
        painter.setPen(QPen(QColor(179, 168, 148, 78), 1.0))
        for i in range(5):
            y = round(top_y + i * 8.0) + 0.5
            if 2.0 < y < h - 2.0:
                painter.drawLine(QPointF(1.0, y), QPointF(w - 1.0, y))


class _GhostSlideOverlay(QWidget):
    """完成曲目从待分离曲单向右淡隐滑出的高刷残影覆层。"""

    def __init__(self, pix: QPixmap, start_pos: QPoint, parent: QWidget) -> None:
        super().__init__(parent)
        self._pix = pix
        self._elapsed = 0.0
        self._duration = 240.0
        self._progress = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setGeometry(start_pos.x(), start_pos.y(), pix.width() + 36, pix.height())
        self.show()
        self.raise_()
        _get_clock().register(self, self._step)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        self._elapsed += dt_ms
        t = min(1.0, self._elapsed / self._duration)
        self._progress = _ease_out_cubic(t)
        self.update()
        if t >= 1.0:
            self.hide()
            self.deleteLater()
            return False
        return True

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setOpacity(max(0.0, 1.0 - self._progress))
        painter.drawPixmap(QPointF(28.0 * self._progress, 0.0), self._pix)


class AudioDropListWidget(QListWidget):
    """五线谱手稿纸空白曲单：脏区剪裁五线谱自绘、中央虚线引导卡、高刷拖入高亮与完成滑出动效。"""

    paths_dropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._drag_t = 0.0
        self._target_drag = 0.0
        self.setAcceptDrops(True)
        self.setDragEnabled(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setFont(resolve_serif_font(9.6))
        self.viewport().setAcceptDrops(True)
        self.viewport().installEventFilter(self)

    def hideEvent(self, event) -> None:  # noqa: N802
        _get_clock().unregister(self)
        super().hideEvent(event)

    def _step(self, dt_ms: float, _now_ms: float) -> bool:
        k = 1.0 - math.exp(-dt_ms / 45.0)
        self._drag_t += (self._target_drag - self._drag_t) * k
        if abs(self._target_drag - self._drag_t) < 0.003:
            self._drag_t = self._target_drag
            self.viewport().update()
            return False
        self.viewport().update()
        return True

    def _set_drag_highlight(self, active: bool) -> None:
        self._target_drag = 1.0 if active else 0.0
        if self.isVisible():
            _get_clock().register(self, self._step)

    def trigger_row_slide_out(self, row: int) -> None:
        """在移除完成行前捕捉像素快照，于视口上播放向右淡隐滑出残影动画。"""
        if not self.isVisible() or row < 0 or row >= self.count():
            return
        item = self.item(row)
        if item is None:
            return
        rect = self.visualItemRect(item)
        if rect.isEmpty() or not self.viewport().rect().intersects(rect):
            return
        pix = self.viewport().grab(rect)
        _GhostSlideOverlay(pix, rect.topLeft(), self.viewport())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self.viewport():
            etype = event.type()
            if etype == QEvent.Type.DragEnter:
                if _accept_url_drag_event(event):
                    self._set_drag_highlight(True)
                    return True
            elif etype == QEvent.Type.DragMove:
                if _accept_url_drag_event(event):
                    return True
            elif etype == QEvent.Type.DragLeave:
                self._set_drag_highlight(False)
                return True
            elif etype == QEvent.Type.Drop:
                self._set_drag_highlight(False)
                if _accept_url_drag_event(event):
                    paths = _extract_dropped_local_paths(event)
                    if paths:
                        self.paths_dropped.emit(paths)
                    return True
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            self._set_drag_highlight(True)
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802
        self._set_drag_highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self._set_drag_highlight(False)
        if _accept_url_drag_event(event):
            paths = _extract_dropped_local_paths(event)
            if paths:
                self.paths_dropped.emit(paths)
            return
        super().dropEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        vp_rect = self.viewport().rect()
        dirty = event.rect()
        bg_painter = QPainter(self.viewport())
        bg_painter.fillRect(dirty, QColor("#FAF6EB"))

        stave_pen = QPen(QColor(179, 168, 148, 72), 1.0)
        bg_painter.setPen(stave_pen)
        period = 66
        first_group = max(0, (dirty.top() - 14 - 32) // period)
        y_base = 14 + first_group * period
        while y_base <= dirty.bottom() and y_base < vp_rect.height():
            for line_idx in range(5):
                y = y_base + line_idx * 8
                if dirty.top() - 1 <= y <= dirty.bottom() + 1 and y < vp_rect.height():
                    bg_painter.drawLine(dirty.left(), y, dirty.right(), y)
            y_base += period
        bg_painter.end()

        super().paintEvent(event)

        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.count() == 0:
            box_w = min(float(vp_rect.width()) - 36.0, 390.0)
            box_h = 74.0
            box = QRectF(
                (vp_rect.width() - box_w) * 0.5,
                (vp_rect.height() - box_h) * 0.5,
                box_w,
                box_h,
            )
            box_border = _lerp_color(QColor(PALETTE["barline"]), QColor(PALETTE["ink_deep"]), self._drag_t)
            painter.setPen(QPen(box_border, 1.2 if self._drag_t > 0.3 else 1.0, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(250, 246, 235, 238))
            painter.drawRoundedRect(box, 2.0, 2.0)

            title_font = resolve_serif_font(10.8, title=True, bold=True)
            painter.setFont(title_font)
            painter.setPen(QColor(PALETTE["ink_deep"]))
            title_text = "将音频文件或文件夹拖放至五线谱"
            title_rect = box.adjusted(10, 12, -10, -28)
            fm = painter.fontMetrics()
            txt_w = fm.horizontalAdvance(title_text)
            dpr = float(self.devicePixelRatioF() or 1.0)
            ico_sz = 15
            ico_gap = 6
            note_pix = render_svg_pixmap("note", PALETTE["brass_note"], size=ico_sz, dpr=dpr)
            total_w = ico_sz + ico_gap + txt_w
            start_x = title_rect.center().x() - total_w * 0.5
            ico_y = title_rect.center().y() - ico_sz * 0.5
            if not note_pix.isNull():
                painter.drawPixmap(QPointF(start_x, ico_y), note_pix)
            painter.drawText(
                QRectF(start_x + ico_sz + ico_gap, title_rect.top(), txt_w + 4.0, title_rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                title_text,
            )

            painter.setFont(resolve_serif_font(8.8))
            painter.setPen(QColor(PALETTE["ink_sub"]))
            sub_rect = box.adjusted(10, 38, -10, -8)
            sub_txt = painter.fontMetrics().elidedText(
                "支持 WAV / FLAC / MP3 / M4A / OGG / OPUS · 完成即自动移出",
                Qt.TextElideMode.ElideRight,
                max(int(sub_rect.width()), 40),
            )
            painter.drawText(
                sub_rect,
                Qt.AlignmentFlag.AlignCenter,
                sub_txt,
            )

        if self._drag_t > 0.02:
            fill_col = QColor(23, 21, 18, round(15 * self._drag_t))
            border_col = QColor(23, 21, 18, round(215 * self._drag_t))
            painter.setPen(QPen(border_col, 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(fill_col)
            painter.drawRoundedRect(QRectF(vp_rect).adjusted(3, 3, -3, -3), 2.0, 2.0)


class FileDropSectionCard(QFrame):
    """作为外层队列章节容器时同样接收文件拖放，消除边框区域拖入盲点。"""

    paths_dropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("SectionCard")
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            paths = _extract_dropped_local_paths(event)
            if paths:
                self.paths_dropped.emit(paths)
            return
        super().dropEvent(event)


class MissingModelsDialog(QDialog):
    """当用户点选尚未备齐权重的模式时，弹出古典乐谱出版样式的引导获取窗。"""

    ACTION_DOWNLOAD = 10
    ACTION_OPEN_CENTER = 11
    ACTION_PURE_VOCAL_SKIP = 12

    def __init__(
        self,
        *,
        mode_spec: Optional[WorkflowModeSpec],
        missing_models: List[ModelSpec],
        can_use_pure_vocal_fallback: bool = False,
        custom_title: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("准备组件")
        self.setModal(True)
        self.setMinimumWidth(510)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)

        mode_title = custom_title or (mode_spec.title if mode_spec is not None else "当前作业")
        title = QLabel(f"准备「{mode_title}」")
        title.setFont(resolve_serif_font(12.5, title=True, bold=True))
        title.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        layout.addWidget(title)

        desc = QLabel(
            f"还需下载约 {download_size(missing_models)}，已有的部分会自动复用。"
            "下载后就能在这台电脑上使用，歌曲始终留在本机。"
        )
        desc.setWordWrap(True)
        desc.setObjectName("MutedHint")
        desc.setFont(resolve_serif_font(9.6))
        layout.addWidget(desc)
        warning, detail = license_warning(missing_models)
        if warning:
            notice = QLabel(f"{warning}（详见下载明细）")
            notice.setToolTip(detail)
            notice.setObjectName("BadgeNonCommercial")
            layout.addWidget(notice, alignment=Qt.AlignmentFlag.AlignLeft)

        details = QPushButton(f"查看下载明细（{len(missing_models)} 项）")
        details.setObjectName("SecondaryButton")
        details.setCheckable(True)
        layout.addWidget(details, alignment=Qt.AlignmentFlag.AlignLeft)
        card = QFrame()
        card.hide()

        def show_details(expanded: bool):
            card.setVisible(expanded)
            details.setText("收起下载明细" if expanded else f"查看下载明细（{len(missing_models)} 项）")
            self.adjustSize()

        details.toggled.connect(show_details)
        card.setObjectName("SectionCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(6)
        for spec in missing_models:
            row = QHBoxLayout()
            name_lbl = SvgIconLabel(spec.short_name)
            name_lbl.setToolTip(spec.filename)
            name_lbl.set_leading_icon("dot", PALETTE["brass_note"], size=8, gap=6)
            name_lbl.setFont(resolve_serif_font(9.8, bold=True))
            name_lbl.setStyleSheet(f"color: {PALETTE['ink_deep']};")
            if spec.is_non_commercial or spec.license_unconfirmed:
                lic_lbl = SvgIconLabel("许可待确认" if spec.license_unconfirmed else f"{spec.license_id} · 非商用")
                lic_lbl.setToolTip(spec.license_notice)
                lic_lbl.set_leading_icon("warning", "#664D24", size=11, gap=4)
                lic_lbl.setObjectName("BadgeNonCommercial")
                row.addWidget(name_lbl)
                row.addWidget(lic_lbl)
            else:
                row.addWidget(name_lbl)
            size_lbl = QLabel(spec.size_mb_text)
            size_lbl.setObjectName("BadgeMissing")
            row.addStretch()
            row.addWidget(size_lbl)
            card_layout.addLayout(row)
        layout.addWidget(card)

        tip = QLabel("下载可以暂停，下次会接着下。想自己选版本或导入文件，可以打开组件下载里的「全部模型」。")
        tip.setWordWrap(True)
        tip.setObjectName("MutedHint")
        tip.setFont(resolve_serif_font(9.4))
        layout.addWidget(tip)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        btn_cancel = QPushButton("暂不下载")
        btn_cancel.setObjectName("SecondaryButton")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        btn_row.addStretch()

        if can_use_pure_vocal_fallback:
            btn_skip = QPushButton("音频已是纯人声（直接启用）")
            btn_skip.setObjectName("SecondaryButton")
            btn_skip.clicked.connect(lambda: self.done(self.ACTION_PURE_VOCAL_SKIP))
            btn_row.addWidget(btn_skip)

        btn_center = QPushButton("组件下载")
        btn_center.setObjectName("SecondaryButton")
        btn_center.clicked.connect(lambda: self.done(self.ACTION_OPEN_CENTER))
        btn_row.addWidget(btn_center)

        btn_download = EngravedInkButton("立即自动下载", hero=False)
        btn_download.clicked.connect(lambda: self.done(self.ACTION_DOWNLOAD))
        btn_row.addWidget(btn_download)

        layout.addLayout(btn_row)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())
        painter.fillRect(self.rect(), QColor(PALETTE["paper_sheet"]))
        painter.setPen(QPen(QColor(PALETTE["paper_folio"]), 3.0))
        painter.drawRect(QRectF(2.0, 2.0, w - 4.0, h - 4.0))
        painter.setPen(QPen(QColor(PALETTE["barline_heavy"]), 1.5))
        painter.drawRect(QRectF(0.75, 0.75, w - 1.5, h - 1.5))
