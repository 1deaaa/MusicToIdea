"""主窗口框架：硬件机架导航栏、滑块切换动画、实时电平指示与双向状态同步。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from core.model_catalog import MODEL_ORDER, get_all_model_statuses
from core.pipeline import HardwareInfo
from ui.model_manager_page import ModelManagerPage
from ui.widgets import (
    AnimatedStackedWidget,
    AudioLevelMeter,
    SlidingSegmentedControl,
    repolish,
)
from ui.workspace_page import WorkspacePage


class MainWindow(QMainWindow):
    """RoFormer Studio PySide6 主窗口。"""

    def __init__(
        self,
        *,
        base_dir: Path,
        models_dir: Path,
        hw_info: HardwareInfo,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.base_dir = base_dir
        self.models_dir = models_dir
        self.hw_info = hw_info
        self._sep_busy = False
        self._dl_busy = False

        self.setWindowTitle("RoFormer Studio — 专业多轨音频分离工作站")
        self.setMinimumSize(980, 640)

        self._build_ui()
        self._fit_window_to_screen()
        self._refresh_header_model_badge()

    def _fit_window_to_screen(self) -> None:
        """结合当前屏幕可用区域与 DPI 缩放设置合适窗口大小并居中显示。"""
        screen = QGuiApplication.primaryScreen()
        target_w, target_h = 1150, 750
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, max(980, avail.width() - 60))
            target_h = min(target_h, max(640, avail.height() - 60))
            self.resize(target_w, target_h)
            x = avail.x() + (avail.width() - target_w) // 2
            y = avail.y() + (avail.height() - target_h) // 2
            self.move(x, y)
        else:
            self.resize(target_w, target_h)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- 顶部专业控制台导航栏 ----
        header = QFrame()
        header.setObjectName("TopHeader")
        header.setFixedHeight(58)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(18, 8, 18, 8)
        h_layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_lbl = QLabel("RoFormer Studio")
        title_lbl.setObjectName("AppTitle")
        sub_lbl = QLabel("多轨音频分离工作站 · 人声 / 主唱和声 / 六轨乐器")
        sub_lbl.setObjectName("AppSubtitle")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        h_layout.addLayout(title_col)

        h_layout.addSpacing(12)

        # 滑动胶囊导航栏
        self.nav_selector = SlidingSegmentedControl(
            [
                (0, "  分离工作台  "),
                (1, "  模型与下载中心  "),
            ],
            initial_value=0,
            accent_style=False,
        )
        self.nav_selector.selection_changed.connect(lambda idx: self.switch_page(int(idx)))
        h_layout.addWidget(self.nav_selector)

        h_layout.addStretch()

        self.activity_meter = AudioLevelMeter(bars=5)
        self.activity_meter.setToolTip("后台运算与传输状态指示")
        h_layout.addWidget(self.activity_meter)

        self.header_model_pill = QLabel("模型检测中...")
        self.header_model_pill.setObjectName("BadgeMuted")
        h_layout.addWidget(self.header_model_pill)

        self.hw_pill = QLabel(self.hw_info.summary_text)
        self.hw_pill.setObjectName(
            "HardwareOkPill" if self.hw_info.cuda_available else "HardwareCpuPill"
        )
        h_layout.addWidget(self.hw_pill)

        root.addWidget(header)

        # ---- 带平滑滑动过渡的多页签容器 ----
        self.stack = AnimatedStackedWidget()
        self.workspace_page = WorkspacePage(
            base_dir=self.base_dir,
            models_dir=self.models_dir,
            hw_info=self.hw_info,
        )
        self.model_page = ModelManagerPage(models_dir=self.models_dir)

        self.stack.addWidget(self.workspace_page)
        self.stack.addWidget(self.model_page)
        root.addWidget(self.stack, stretch=1)

        # ---- 跨页面信号联动 ----
        self.workspace_page.request_download_models.connect(self._on_request_download_models)
        self.workspace_page.request_open_model_center.connect(lambda: self.switch_page(1))
        self.workspace_page.activity_changed.connect(self._on_sep_activity)

        self.model_page.models_changed.connect(self._on_models_changed)
        self.model_page.mode_unlocked_requested.connect(self._on_mode_unlocked)
        self.model_page.log_message.connect(self.workspace_page.append_log)
        self.model_page.activity_changed.connect(self._on_dl_activity)

    def _on_sep_activity(self, active: bool) -> None:
        self._sep_busy = active
        self.activity_meter.set_active(self._sep_busy or self._dl_busy)

    def _on_dl_activity(self, active: bool) -> None:
        self._dl_busy = active
        self.activity_meter.set_active(self._sep_busy or self._dl_busy)

    def switch_page(self, index: int) -> None:
        """切换主功能页并同步滑动导航条与平滑页面过渡动画。"""
        self.nav_selector.set_current_value(index, emit=False, animate=True)
        if index == 1:
            self.model_page.refresh_all_statuses()
        if self.stack.currentIndex() != index:
            self.stack.setCurrentIndexAnimated(index)

    def _on_request_download_models(self, model_ids: List[str], unlock_mode_id: str) -> None:
        self.switch_page(1)
        self.model_page.start_download_queue(model_ids, unlock_mode_id=unlock_mode_id)

    def _on_models_changed(self) -> None:
        self.workspace_page.refresh_model_readiness(auto_pick_if_needed=False)
        self._refresh_header_model_badge()

    def _on_mode_unlocked(self, mode_id: str) -> None:
        self.workspace_page.try_select_unlocked_mode(mode_id)
        self._refresh_header_model_badge()
        self.switch_page(0)
        QMessageBox.information(
            self,
            "模型就绪，已解锁模式",
            "所需模型已全部下载并校验通过，已自动切回工作台并选中对应分离模式。",
        )

    def _refresh_header_model_badge(self) -> None:
        statuses = get_all_model_statuses(self.models_dir)
        ready_count = sum(1 for mid in MODEL_ORDER if statuses[mid].is_ready)
        total = len(MODEL_ORDER)
        if ready_count == total:
            self.header_model_pill.setText(f"模型 {ready_count}/{total} 就绪")
            self.header_model_pill.setObjectName("BadgeReady")
        else:
            self.header_model_pill.setText(f"模型 {ready_count}/{total} 就绪")
            self.header_model_pill.setObjectName("BadgeMissing")
        repolish(self.header_model_pill)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        running_sep = self.workspace_page.is_running()
        running_dl = self.model_page.is_downloading()
        if running_sep or running_dl:
            tasks = []
            if running_sep:
                tasks.append("音频分离任务")
            if running_dl:
                tasks.append("模型下载任务（已下载进度将作为断点保留）")
            reply = QMessageBox.question(
                self,
                "确认退出",
                f"当前仍有{' 与 '.join(tasks)}正在运行，确定要停止并退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        self.workspace_page.shutdown()
        self.model_page.shutdown()
        event.accept()
