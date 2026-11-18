"""专业音频控制台动态控件库：滑块分段选择器、滑动页签容器、工作流动画卡片、电平指示条与无冲突拖放队列。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QEvent,
    QObject,
    QParallelAnimationGroup,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    QTimer,
    QVariantAnimation,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
)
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
    anim.setStartValue(0.35)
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

        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h_space
            if next_x - self._h_space > effective.right() and line_height > 0:
                x = effective.x()
                y = y + line_height + self._v_space
                next_x = x + hint.width() + self._h_space
                line_height = 0

            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))

            x = next_x
            line_height = max(line_height, hint.height())

        return y + line_height - rect.y() + bottom


class VerticalScrollArea(QScrollArea):
    """锁定内部容器宽度严格贴合视口的垂直滚动区，防止切换工作流时内容横向撑破。"""

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.sync_content_width()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.sync_content_width()

    def sync_content_width(self) -> None:
        """同步内部内容控件宽度为当前可视视口宽度。"""
        content = self.widget()
        if content is not None:
            vp_w = self.viewport().width()
            if vp_w > 0:
                content.setFixedWidth(vp_w)


class SlidingSegmentedControl(QWidget):
    """带有实体胶囊平滑滑动动画的专业分段切换控件。"""

    selection_changed = Signal(object)  # value

    def __init__(
        self,
        items: Sequence[Tuple[object, str]],
        *,
        initial_value: Optional[object] = None,
        accent_style: bool = False,
        compact: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._items: List[Tuple[object, str]] = list(items)
        self._accent_style = accent_style
        self._compact = compact
        self._enabled = True
        self._hover_idx = -1
        self._current_idx = 0
        if initial_value is not None:
            for idx, (val, _) in enumerate(self._items):
                if val == initial_value:
                    self._current_idx = idx
                    break

        self._pill_x = 0.0
        self._pill_w = 0.0
        self._initialized_geom = False

        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(30 if compact else 34)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        self._anim_x = QVariantAnimation(self)
        self._anim_x.setDuration(200)
        self._anim_x.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim_x.valueChanged.connect(self._on_anim_x)

        self._anim_w = QVariantAnimation(self)
        self._anim_w.setDuration(200)
        self._anim_w.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim_w.valueChanged.connect(self._on_anim_w)

    def _on_anim_x(self, val: float) -> None:
        self._pill_x = float(val)
        self.update()

    def _on_anim_w(self, val: float) -> None:
        self._pill_w = float(val)
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        pad = 16 if self._compact else 24
        total_w = sum(fm.horizontalAdvance(lbl) + pad for _, lbl in self._items) + 8
        return QSize(max(total_w, 120), self.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = self.sizeHint()
        return QSize(min(hint.width(), 160), self.height())

    def current_value(self) -> object:
        """返回当前选中项的值。"""
        return self._items[self._current_idx][0]

    def set_current_value(self, value: object, *, emit: bool = False, animate: bool = True) -> None:
        """以编程方式切换当前激活项并驱动滑块平滑过渡。"""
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
        margin = 3.0
        inner_w = max(self.width() - margin * 2, 10.0)
        inner_h = max(self.height() - margin * 2, 10.0)
        fm = self.fontMetrics()
        weights = [max(fm.horizontalAdvance(lbl) + 22, 48) for _, lbl in self._items]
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
        if not animate or not self._initialized_geom or self.width() <= 10:
            self._anim_x.stop()
            self._anim_w.stop()
            self._pill_x = target.x()
            self._pill_w = target.width()
            self._initialized_geom = True
            self.update()
            return

        self._anim_x.stop()
        self._anim_x.setStartValue(self._pill_x)
        self._anim_x.setEndValue(target.x())
        self._anim_x.start()

        self._anim_w.stop()
        self._anim_w.setStartValue(self._pill_w)
        self._anim_w.setEndValue(target.width())
        self._anim_w.start()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        rects = self._segment_rects()
        if rects and self._current_idx < len(rects):
            target = rects[self._current_idx]
            if self._anim_x.state() != QAbstractAnimation.State.Running:
                self._pill_x = target.x()
                self._pill_w = target.width()
                self._initialized_geom = True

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
                    if idx != self._current_idx:
                        self.set_current_value(val, emit=True, animate=True)
                    break
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        outer_rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setPen(QPen(QColor("#2F2F35"), 1.0))
        painter.setBrush(QColor("#121214"))
        painter.drawRoundedRect(outer_rect, 8.0, 8.0)

        rects = self._segment_rects()
        if not self._initialized_geom and rects:
            t = rects[self._current_idx]
            self._pill_x = t.x()
            self._pill_w = t.width()
            self._initialized_geom = True

        # 悬停微弱高亮槽
        if 0 <= self._hover_idx < len(rects) and self._hover_idx != self._current_idx:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#202024"))
            painter.drawRoundedRect(rects[self._hover_idx].adjusted(1, 1, -1, -1), 6.0, 6.0)

        # 滑动选中实体胶囊
        if self._pill_w > 2.0:
            pill_rect = QRectF(self._pill_x, 3.0, self._pill_w, self.height() - 6.0)
            if self._accent_style:
                painter.setPen(QPen(QColor("#F2AC4A"), 1.0))
                painter.setBrush(QColor("#E59424"))
            else:
                painter.setPen(QPen(QColor("#C88428"), 1.0))
                painter.setBrush(QColor("#2B261E"))
            painter.drawRoundedRect(pill_rect, 6.0, 6.0)

        # 绘制文案
        font = QFont(self.font())
        font.setPointSizeF(9.0 if self._compact else 9.5)
        for idx, ((_val, label), rect) in enumerate(zip(self._items, rects)):
            is_sel = idx == self._current_idx
            font.setWeight(QFont.Weight.DemiBold if is_sel else QFont.Weight.Normal)
            painter.setFont(font)
            if not self.isEnabled():
                painter.setPen(QColor("#52525B"))
            elif is_sel and self._accent_style:
                painter.setPen(QColor("#14110C"))
            elif is_sel:
                painter.setPen(QColor("#F7C26E"))
            elif idx == self._hover_idx:
                painter.setPen(QColor("#ECECEF"))
            else:
                painter.setPen(QColor("#9A9AA3"))
            display_txt = painter.fontMetrics().elidedText(
                label, Qt.TextElideMode.ElideRight, max(int(rect.width()) - 6, 12)
            )
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, display_txt)


class AnimatedStackedWidget(QStackedWidget):
    """支持水平错位平滑滑动与淡出交叉过渡的多页面容器。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._anim: Optional[QVariantAnimation] = None
        self._overlay: Optional[_TransitionOverlay] = None

    def setCurrentIndexAnimated(self, target_index: int) -> None:  # noqa: N802
        """从当前页平滑滑动交叉过渡到目标页面。"""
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

        old_pix = old_widget.grab()
        self.setCurrentIndex(target_index)
        new_widget.setGeometry(self.rect())
        if new_widget.layout() is not None:
            new_widget.layout().activate()
        new_pix = new_widget.grab()

        direction = 1 if target_index > old_idx else -1

        if self._anim is not None:
            self._anim.stop()
        if self._overlay is not None:
            self._overlay.deleteLater()
            self._overlay = None

        overlay = _TransitionOverlay(old_pix, new_pix, direction, self)
        overlay.setGeometry(self.rect())
        overlay.show()
        overlay.raise_()
        self._overlay = overlay

        anim = QVariantAnimation(self)
        anim.setDuration(230)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.valueChanged.connect(overlay.set_progress)

        def _done() -> None:
            if self._overlay is overlay:
                overlay.hide()
                overlay.deleteLater()
                self._overlay = None

        anim.finished.connect(_done)
        self._anim = anim
        anim.start()


class _TransitionOverlay(QWidget):
    """仅在页面切换 230ms 期间存在的临时渲染覆层。"""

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
        self._progress = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_progress(self, value: float) -> None:
        self._progress = float(value)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#161618"))

        shift = min(self.width() * 0.14, 110.0)
        old_dx = -self._direction * shift * self._progress
        new_dx = self._direction * shift * (1.0 - self._progress)

        painter.setOpacity(max(0.0, 1.0 - self._progress * 1.15))
        painter.drawPixmap(QPointF(old_dx, 0.0), self._old_pix)

        painter.setOpacity(min(1.0, 0.25 + self._progress * 0.75))
        painter.drawPixmap(QPointF(new_dx, 0.0), self._new_pix)


class AudioLevelMeter(QWidget):
    """专业音频控制台风格多柱电平跳动指示器，用于实时传达后台活跃工作状态。"""

    def __init__(self, bars: int = 5, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._bars = bars
        self._active = False
        self._phase = 0.0
        self._levels = [0.16] * bars

        self.setFixedSize(bars * 6 + 6, 20)
        self._timer = QTimer(self)
        self._timer.setInterval(45)
        self._timer.timeout.connect(self._tick)

    def set_active(self, active: bool) -> None:
        """开启或停止音频律动动画；停止后平滑回落到低亮待机状态。"""
        self._active = active
        if active:
            if not self._timer.isActive():
                self._timer.start()
        elif not self._timer.isActive():
            self.update()

    def _tick(self) -> None:
        if self._active:
            self._phase += 0.24
            for i in range(self._bars):
                wave = 0.5 + 0.45 * math.sin(self._phase * (1.0 + i * 0.17) + i * 1.15)
                self._levels[i] = self._levels[i] * 0.35 + wave * 0.65
        else:
            settled = True
            for i in range(self._bars):
                self._levels[i] += (0.16 - self._levels[i]) * 0.28
                if abs(self._levels[i] - 0.16) > 0.02:
                    settled = False
            if settled:
                self._levels = [0.16] * self._bars
                self._timer.stop()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = self.height() - 4
        bar_w = 3.2
        gap = 2.6
        for i, level in enumerate(self._levels):
            bar_h = max(3.0, h * level)
            x = 2.0 + i * (bar_w + gap)
            y = 2.0 + (h - bar_h)
            if not self._active and level <= 0.18:
                color = QColor("#3E3E45")
            elif level > 0.78:
                color = QColor("#F2A53B")
            else:
                color = QColor("#34C77B")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x, y, bar_w, bar_h), 1.5, 1.5)


class CollapsiblePanel(QWidget):
    """随着工作流模式切换而平滑展开/折叠高度的策略子面板。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._expanded = False
        self.setMaximumHeight(0)
        self.setVisible(False)

        self._anim = QPropertyAnimation(self, b"maximumHeight", self)
        self._anim.setDuration(190)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.finished.connect(self._on_finished)

    def set_expanded(self, expanded: bool, animate: bool = True) -> None:
        """展开或收起策略子区；仅在内容变化时触发高度过渡。"""
        if expanded == self._expanded:
            return
        self._expanded = expanded

        layout = self.layout()
        target_h = max(layout.sizeHint().height(), 1) if layout is not None else 40

        self._anim.stop()
        if not animate:
            if expanded:
                self.setVisible(True)
                self.setMaximumHeight(16777215)
            else:
                self.setMaximumHeight(0)
                self.setVisible(False)
            return

        if expanded:
            self.setVisible(True)
            self._anim.setStartValue(max(0, self.height()))
            self._anim.setEndValue(target_h)
        else:
            self._anim.setStartValue(self.height())
            self._anim.setEndValue(0)
        self._anim.start()

    def _on_finished(self) -> None:
        if self._expanded:
            self.setMaximumHeight(16777215)
        else:
            self.setVisible(False)


class SmoothProgressBar(QProgressBar):
    """支持值插值过渡动画的 VU 进度条。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setRange(0, 1000)
        self.setValue(0)
        self.setTextVisible(False)
        self._anim = QPropertyAnimation(self, b"value", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def setAnimatedPercent(self, percent: float, immediate: bool = False) -> None:
        """以 0~100 的百分比平滑更新进度条数值。"""
        clamped = max(0.0, min(100.0, float(percent)))
        target = int(round(clamped * 10))
        if immediate or abs(target - self.value()) <= 1:
            self._anim.stop()
            self.setValue(target)
            return
        self._anim.stop()
        self._anim.setStartValue(self.value())
        self._anim.setEndValue(target)
        self._anim.start()


class WorkflowModeCard(QFrame):
    """带平滑悬停高光、选中 LED 灯条展开动画的工作流卡片。"""

    clicked = Signal(str)

    def __init__(self, spec: WorkflowModeSpec, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._hovered = False
        self._selected = False
        self._locked = False
        self._hover_t = 0.0
        self._select_t = 0.0

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("selected", False)
        self.setProperty("locked", False)

        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(140)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_step)

        self._select_anim = QVariantAnimation(self)
        self._select_anim.setDuration(200)
        self._select_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._select_anim.valueChanged.connect(self._on_select_step)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 8, 12, 8)
        root.setSpacing(3)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)

        self.title_label = QLabel(spec.title)
        self.title_label.setObjectName("ModeTitle")
        self.title_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        top_row.addWidget(self.title_label)

        self.badge_label = QLabel(spec.badge)
        self.badge_label.setObjectName("BadgeInfo")
        self.badge_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.badge_label)
        top_row.addStretch()

        self.status_pill = QLabel("检测中...")
        self.status_pill.setObjectName("BadgeMuted")
        self.status_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.status_pill)
        root.addLayout(top_row)

        self.subtitle_label = QLabel(spec.subtitle)
        self.subtitle_label.setObjectName("ModeSubtitle")
        self.subtitle_label.setWordWrap(True)
        root.addWidget(self.subtitle_label)

    def _on_hover_step(self, val: float) -> None:
        self._hover_t = float(val)
        self.update()

    def _on_select_step(self, val: float) -> None:
        self._select_t = float(val)
        self.update()

    def update_state(self, *, selected: bool, missing_models: List[ModelSpec]) -> None:
        """刷新卡片选中态与缺失模型锁定态，并触发指示灯平滑展开/收起动画。"""
        locked = len(missing_models) > 0
        eff_selected = selected and not locked
        self._locked = locked
        self.setProperty("selected", eff_selected)
        self.setProperty("locked", locked)

        if eff_selected != self._selected:
            self._selected = eff_selected
            self._select_anim.stop()
            self._select_anim.setStartValue(self._select_t)
            self._select_anim.setEndValue(1.0 if eff_selected else 0.0)
            self._select_anim.start()

        if locked:
            self.status_pill.setText(f"需获取 {len(missing_models)} 个模型")
            self.status_pill.setObjectName("BadgeMissing")
        else:
            self.status_pill.setText("已就绪")
            self.status_pill.setObjectName("BadgeReady")

        repolish(self.status_pill)
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_t)
        self._hover_anim.setEndValue(1.0)
        self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_t)
        self._hover_anim.setEndValue(0.0)
        self._hover_anim.start()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.spec.mode_id)
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        base_bg = QColor("#1D1D20") if self._locked else QColor("#232327")
        hover_bg = QColor("#242220") if self._locked else QColor("#2C2C31")
        sel_bg = QColor("#2E261A")

        bg = _lerp_color(base_bg, hover_bg, self._hover_t)
        bg = _lerp_color(bg, sel_bg, self._select_t)

        base_border = QColor("#36363B") if not self._locked else QColor("#38342D")
        hover_border = QColor("#C88628") if self._locked else QColor("#4C4C55")
        sel_border = QColor("#E59424")

        border = _lerp_color(base_border, hover_border, self._hover_t)
        border = _lerp_color(border, sel_border, self._select_t)

        pen = QPen(border, 1.3 if self._select_t > 0.3 else 1.0)
        if self._locked and not self._selected:
            pen.setStyle(Qt.PenStyle.DashLine)

        painter.setPen(pen)
        painter.setBrush(bg)
        rect = QRectF(0.75, 0.75, self.width() - 1.5, self.height() - 1.5)
        painter.drawRoundedRect(rect, 9.0, 9.0)

        # 选中时左侧暖琥珀 LED 灯条从上下展开
        if self._select_t > 0.02:
            bar_h = max(4.0, (self.height() - 16.0) * self._select_t)
            bar_y = (self.height() - bar_h) * 0.5
            painter.setPen(Qt.PenStyle.NoPen)
            bar_col = QColor("#E59424")
            bar_col.setAlphaF(self._select_t)
            painter.setBrush(bar_col)
            painter.drawRoundedRect(QRectF(4.0, bar_y, 3.5, bar_h), 1.75, 1.75)


class PipelineFlowBar(QFrame):
    """可视化展示当前工作流阶段路径，支持自动折行与节点错峰依次渐入动效。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("FlowBanner")
        self._layout = FlowLayout(self, margin=8, h_spacing=5, v_spacing=5)
        self._stagger_timers: List[QTimer] = []

    def set_nodes(self, nodes: List[Tuple[str, bool]]) -> None:
        """重绘流程节点并触发错峰渐入动画。"""
        for t in self._stagger_timers:
            t.stop()
            t.deleteLater()
        self._stagger_timers.clear()

        while self._layout.count():
            item = self._layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        created_widgets: List[QWidget] = []
        for idx, (text, is_accent) in enumerate(nodes):
            if idx > 0:
                arrow = QLabel("→")
                arrow.setObjectName("FlowArrow")
                self._layout.addWidget(arrow)
            pill = QLabel(text)
            pill.setObjectName("FlowNodeAccent" if is_accent else "FlowNode")
            pill.setWordWrap(False)
            self._layout.addWidget(pill)
            created_widgets.append(pill)

        self._layout.invalidate()
        self.updateGeometry()

        for idx, w in enumerate(created_widgets):
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda target=w: fade_in_widget(target, duration=150))
            timer.start(idx * 45)
            self._stagger_timers.append(timer)


class AudioDropListWidget(QListWidget):
    """无 repolish 冲突的原生拖放音频队列控件，直接通过 viewport 事件与自绘实现完整拖放体验。"""

    paths_dropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._drag_t = 0.0
        self.setAcceptDrops(True)
        self.setDragEnabled(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(False)
        self.viewport().setAcceptDrops(True)
        self.viewport().installEventFilter(self)

        self._drag_anim = QVariantAnimation(self)
        self._drag_anim.setDuration(140)
        self._drag_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._drag_anim.valueChanged.connect(self._on_drag_anim)

    def _on_drag_anim(self, val: float) -> None:
        self._drag_t = float(val)
        self.viewport().update()

    def _set_drag_highlight(self, active: bool) -> None:
        self._drag_anim.stop()
        self._drag_anim.setStartValue(self._drag_t)
        self._drag_anim.setEndValue(1.0 if active else 0.0)
        self._drag_anim.start()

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
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.count() == 0:
            text_color = _lerp_color(QColor("#787882"), QColor("#F2A53B"), self._drag_t)
            painter.setPen(text_color)
            painter.drawText(
                self.viewport().rect().adjusted(24, 24, -24, -24),
                Qt.AlignmentFlag.AlignCenter,
                "把音频文件或整文件夹拖到这里\n支持 WAV / FLAC / MP3 / M4A / OGG / AAC / OPUS\n也可点击上方“添加音频文件 / 添加文件夹”按钮",
            )

        if self._drag_t > 0.02:
            fill_col = QColor("#E59424")
            fill_col.setAlphaF(0.08 * self._drag_t)
            border_col = QColor("#F2A53B")
            border_col.setAlphaF(0.85 * self._drag_t)
            pen = QPen(border_col, 1.6, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(fill_col)
            painter.drawRoundedRect(
                QRectF(self.viewport().rect()).adjusted(4, 4, -4, -4),
                7.0,
                7.0,
            )


class FileDropSectionCard(QFrame):
    """作为外层队列容器时同样接收文件拖放，消除边框区域拖入盲点。"""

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
    """当用户选择尚未下载模型的模式时，自动弹出的引导获取窗口。"""

    ACTION_DOWNLOAD = 10
    ACTION_OPEN_CENTER = 11
    ACTION_PURE_VOCAL_SKIP = 12

    def __init__(
        self,
        *,
        mode_spec: WorkflowModeSpec,
        missing_models: List[ModelSpec],
        can_use_pure_vocal_fallback: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("需要模型文件")
        self.setModal(True)
        self.setMinimumWidth(475)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel(f"使用「{mode_spec.title}」前需要先准备模型")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #F4F4F6;")
        layout.addWidget(title)

        total_mb = sum(m.size_bytes for m in missing_models) / (1024 * 1024)
        desc = QLabel(
            f"程序采用按需获取机制，启动时不强制等待。当前本地缺少以下 {len(missing_models)} 个模型"
            f"（合计约 {total_mb:.1f} MB）："
        )
        desc.setWordWrap(True)
        desc.setObjectName("MutedHint")
        layout.addWidget(desc)

        card = QFrame()
        card.setObjectName("SectionCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(6)
        for spec in missing_models:
            row = QHBoxLayout()
            name_lbl = QLabel(f"• {spec.display_name}（{spec.filename}）")
            name_lbl.setStyleSheet("font-weight: 600; color: #ECECEF;")
            size_lbl = QLabel(spec.size_mb_text)
            size_lbl.setObjectName("BadgeMissing")
            row.addWidget(name_lbl)
            row.addStretch()
            row.addWidget(size_lbl)
            card_layout.addLayout(row)
        layout.addWidget(card)

        tip = QLabel(
            "自动下载支持国内镜像、海外官方与智能双线断点续传；"
            "如果使用 123 网盘下载，可前往模型中心直接拖入 .ckpt 文件。"
        )
        tip.setWordWrap(True)
        tip.setObjectName("MutedHint")
        layout.addWidget(tip)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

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

        btn_center = QPushButton("前往网盘导入")
        btn_center.setObjectName("SecondaryButton")
        btn_center.clicked.connect(lambda: self.done(self.ACTION_OPEN_CENTER))
        btn_row.addWidget(btn_center)

        btn_download = QPushButton("立即自动下载")
        btn_download.setObjectName("PrimaryCTA")
        btn_download.clicked.connect(lambda: self.done(self.ACTION_DOWNLOAD))
        btn_row.addWidget(btn_download)

        layout.addLayout(btn_row)
