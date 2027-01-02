"""工作台的批次计时与模型内部进度。"""

import re
import time
from dataclasses import dataclass

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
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
WAIT_SECONDS = 120


def error_advice(error: str) -> str:
    """只依据实际错误提供建议，不以显卡型号推断故障。"""
    text = error.lower()
    if "out of memory" in text and ("cuda" in text or "gpu" in text):
        return "显存不足。请关闭其他占用显存的软件，选择「省显存」后重试。"
    if "no kernel image" in text or "not compatible with the current pytorch" in text:
        return "当前计算组件可能与显卡架构不匹配。请记录显卡型号、驱动版本和完整报错。"
    if "driver version is insufficient" in text or "driver on your system is too old" in text:
        return "驱动版本可能过旧。请检查显卡厂商提供的驱动更新，重启后再试。"
    return ""


def load_guide(cuda_available: bool) -> str:
    gpu = ("在「性能」中点选实际使用的独立显卡。点击图表标题旁的小箭头，"
           "选 CUDA 或 Compute（计算）图表，看看曲线和专用 GPU 内存是否有变化。"
           "只看 3D 图表可能看不到计算负载。没有这些选项时，先看 CPU 和日志。"
           if cuda_available else
           "本次启动没有检测到可用的 CUDA。使用 CPU 处理时，显卡空闲很正常，耗时可能更长。")
    return ("首次加载模型、读取大文件和准备音频都可能需要一些时间。任务仍在运行。\n\n"
            "1. 按 Ctrl + Shift + Esc 打开任务管理器。若只看到应用列表，先点「详细信息」。"
            "在「进程」中找到 Python 或 Music2Idea，观察 CPU、磁盘占用约 30 秒。\n\n"
            f"2. {gpu}\n\n"
            "3. 如果仍有活动或日志在更新，请再等一会儿。若负载持续很低且日志也停了，"
            "点「运行日志」→「复制日志」，再点「停止」。重试时可先用一段短音频。"
            "仍然卡住时，请附上日志、显卡型号和所选模式。")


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

    wait_changed = Signal(bool)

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
        self._stage = None
        self._idle_since: float | None = None
        self._zero_overall = True
        self.waiting = False
        self.hide()

    def begin(self) -> None:
        self._start = time.monotonic()
        self._idle_since = self._start
        self._stage = None
        self._zero_overall = True
        self.step = None
        self._tick()
        self._timer.start()
        self.show()

    def finish(self) -> None:
        if self._start is not None:
            self.stop_watching()
            self._timer.stop()
            self._tick()
            self._start = None
            self.step = None
            self._refresh()

    def _tick(self) -> None:
        if self._start is not None:
            now = time.monotonic()
            self.elapsed = elapsed_text(now - self._start)
            if self._idle_since is not None and now - self._idle_since >= WAIT_SECONDS:
                self._set_waiting(True)
            self._refresh()

    def _set_waiting(self, waiting: bool) -> None:
        if self.waiting != waiting:
            self.waiting = waiting
            self.wait_changed.emit(waiting)

    def stop_watching(self) -> None:
        self._idle_since = None
        self._set_waiting(False)

    def set_stage(self, progress) -> bool:
        """同一阶段重复上报 0% 不延后提醒。阶段切换即使仍是 0% 也重新计时。"""
        stage = (progress.track_index, progress.step_index, progress.stage_title, progress.overall_percent)
        changed = stage != self._stage
        self._stage = stage
        self._zero_overall = round(progress.overall_percent) == 0
        if changed:
            self.restart_watch()
        elif self.step and self.step.done:
            self.step = None
            self._refresh()
        return changed

    def restart_watch(self) -> None:
        self._set_waiting(False)
        self._idle_since = time.monotonic() if self._zero_overall else None
        self.step = None
        self._refresh()

    def set_step(self, step: StepProgress | None) -> None:
        if self.step != step:
            if step is None:
                self.restart_watch()
                return
            if step.done > 0 and (not self.step or self.step.done != step.done):
                self.stop_watching()
                if self._zero_overall:
                    self._idle_since = time.monotonic()
            elif step.done == 0 and self._idle_since is None:
                self._idle_since = time.monotonic()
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
