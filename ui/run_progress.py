"""工作台的批次计时与模型内部进度。"""

import re
import time
from dataclasses import dataclass

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget

from ui.theme import PALETTE, resolve_serif_font


# 只识别带进度槽、计数与时间栏的 tqdm 行，避免误读日志中的百分数、曲序或路径。
_PROGRESS = re.compile(
    r"(?<!\d)(?P<pct>\d{1,3})%\|[^|\r\n]*\|\s*"
    r"(?P<done>\d+)\s*/\s*(?P<total>\d+)\s*"
    r"\[\d+:\d{2}(?::\d{2})?<(?P<eta>\?|\d+:\d{2}(?::\d{2})?)(?=,|\])"
)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@dataclass(frozen=True)
class StepProgress:
    done: int
    total: int
    eta: str

    @property
    def percent(self) -> int:
        return 100 if self.done == self.total else min(99, round(self.done * 100 / self.total))


def parse_step_progress(line: str) -> StepProgress | None:
    if "%" not in line or "|" not in line:
        return None
    match = _PROGRESS.search(_ANSI.sub("", line))
    if not match:
        return None
    done, total = int(match["done"]), int(match["total"])
    percent = int(match["pct"])
    if not total or done > total or percent > 100 or abs(done * 100 / total - percent) > 1:
        return None
    eta = match["eta"]
    return StepProgress(done, total, "" if eta == "?" or done == total else eta)


def elapsed_text(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours:02d}:" if hours else "") + f"{minutes:02d}:{seconds:02d}"


class RunStatusLabel(QLabel):
    """保留完整阶段提示，长曲名不撑开工作台。"""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:
        self.setToolTip(text)
        self._fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        super().setText(self.fontMetrics().elidedText(
            self.toolTip(), Qt.TextElideMode.ElideRight, self.contentsRect().width()
        ))


class RunDetails(QWidget):
    """在主进度槽下共用一行，左侧为本轮，右侧始终按整批计时。"""

    def __init__(self) -> None:
        super().__init__()
        self.setFont(resolve_serif_font(9))
        self.setFixedHeight(max(20, self.fontMetrics().height() + 2))
        self._start: float | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self.elapsed = "00:00"
        self.step: StepProgress | None = None
        self.hide()

    def begin(self) -> None:
        self._start = time.monotonic()
        self.step = None
        self._tick()
        self._timer.start()
        self.show()

    def finish(self) -> None:
        if self._start is not None:
            self._timer.stop()
            self._tick()
            self._start = None
            self.set_step(None)

    def _tick(self) -> None:
        if self._start is not None:
            self.elapsed = elapsed_text(time.monotonic() - self._start)
            self._refresh()

    def set_step(self, step: StepProgress | None) -> None:
        if self.step != step:
            self.step = step
            self._refresh()

    def _refresh(self) -> None:
        text = f"总用时  {self.elapsed}"
        if self.step:
            s = self.step
            eta = f"，本轮预计剩余 {s.eta}" if s.eta else ""
            text = f"本轮 {s.percent}%（{s.done}/{s.total}）{eta}，{text}"
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        metrics = painter.fontMetrics()
        baseline = (self.height() + metrics.ascent() - metrics.descent()) // 2
        ink = QColor(PALETTE["ink_sub"])
        brass = QColor(PALETTE["brass_note"])
        clock = f"总用时  {self.elapsed}"
        right = self.width() - metrics.horizontalAdvance(clock)
        painter.setPen(ink)
        painter.drawText(right, baseline, clock)
        s = self.step
        if not s:
            return
        ring = QRectF(1, (self.height() - 14) / 2, 14, 14)
        painter.setPen(QPen(QColor(PALETTE["stave_line"]), 2))
        painter.drawEllipse(ring)
        painter.setPen(QPen(brass, 2))
        painter.drawArc(ring, 90 * 16, -round(360 * 16 * s.done / s.total))
        painter.drawText(23, baseline, f"本轮  {s.percent}%")
        x = 23 + metrics.horizontalAdvance("本轮  100%") + 12
        painter.setPen(ink)
        for field in (f"{s.done} / {s.total}", f"预计剩余  {s.eta}" if s.eta else ""):
            width = metrics.horizontalAdvance(field)
            if x + width > right - 12:
                break
            painter.drawText(x, baseline, field)
            x += width + 18
