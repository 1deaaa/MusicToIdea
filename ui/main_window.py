"""主窗口框架：古典 Urtext 总谱纸画布、扉页五线谱抬头、墨线滑动导航与状态印章联动。"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QPointF, QRectF, QSize, QTimer, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QColor,
    QGuiApplication,
    QLinearGradient,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QMessageBox,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.app_prefs import AppPrefs, load_app_prefs, save_app_prefs
from core.pipeline import HardwareInfo
from core.updater import (
    UpdateCheckResult,
    apply_fast_forward_update,
    check_for_updates,
    launch_deferred_update_and_restart,
)
from ui.ai_guide import GuideDialog, practice_score
from ui.icons import SvgIconLabel, svg_icon
from ui.midi_editor_page import MidiEditorPage
from ui.model_manager_page import ModelManagerPage
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import (
    AnimatedStackedWidget,
    AudioLevelMeter,
    BrandLogoWidget,
    ScoreHeaderFrame,
    SlidingSegmentedControl,
    TrebleClefWidget,
    build_svg_app_icon,
    repolish,
    resolve_app_logo_path,
)
from ui.workspace_page import WorkspacePage


class _ScoreSheetCanvas(QWidget):
    """仿 Web 原型 `.score-window` 的纸张底纹、细点阵质感与装订内框线画布（带高分屏 QPixmap 缓存）。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._bg_cache: Optional[QPixmap] = None
        self._cache_size = QSize()
        self._cache_dpr = 0.0

    def _ensure_bg_cache(self) -> QPixmap:
        dpr = float(self.devicePixelRatioF() or 1.0)
        sz = self.size()
        if (
            self._bg_cache is not None
            and self._cache_size == sz
            and abs(self._cache_dpr - dpr) < 0.01
        ):
            return self._bg_cache

        pix_w = max(1, round(sz.width() * dpr))
        pix_h = max(1, round(sz.height() * dpr))
        pix = QPixmap(pix_w, pix_h)
        pix.setDevicePixelRatio(dpr)

        painter = QPainter(pix)
        w = float(sz.width())
        h = float(sz.height())

        painter.fillRect(QRectF(0.0, 0.0, w, h), QColor(PALETTE["paper_sheet"]))

        grad = QLinearGradient(QPointF(0.0, 0.0), QPointF(0.0, h))
        grad.setColorAt(0.0, QColor(255, 254, 250, 118))
        grad.setColorAt(1.0, QColor(226, 217, 198, 52))
        painter.fillRect(QRectF(0.0, 0.0, w, h), grad)

        painter.setPen(QColor(120, 106, 82, 11))
        for y in range(11, int(h), 22):
            for x in range(11, int(w), 22):
                painter.drawPoint(x, y)

        painter.setPen(QPen(QColor(PALETTE["stave_line"]), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(4.5, 4.5, max(0.0, w - 9.0), max(0.0, h - 9.0)))
        painter.end()

        self._bg_cache = pix
        self._cache_size = QSize(sz)
        self._cache_dpr = dpr
        return pix

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        cache = self._ensure_bg_cache()
        dirty = event.rect()
        dpr = cache.devicePixelRatio()
        src = QRectF(dirty.x() * dpr, dirty.y() * dpr, dirty.width() * dpr, dirty.height() * dpr)
        painter = QPainter(self)
        painter.drawPixmap(QRectF(dirty), cache, src)


class _BrandPlateWidget(QWidget):
    """带品牌矢量徽标与总谱标题的扉页铭牌（轻衬底遮挡下方穿透五线谱，悬停徽标微倾）。"""

    def __init__(
        self,
        emblem_widget: BrandLogoWidget | TrebleClefWidget,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._emblem = emblem_widget

    def enterEvent(self, event) -> None:  # noqa: N802
        self._emblem.set_hovered(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._emblem.set_hovered(False)
        super().leaveEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(249, 245, 234, 242))


class _StampTrayWidget(QWidget):
    """右侧印章托盘（以浅纸半透衬底衔接背后穿越的五线谱）。"""

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(249, 245, 234, 242))


class _ClickablePillLabel(SvgIconLabel):
    """支持点击跳转的顶部状态轻签（保留 QLabel 外观与 QSS 兼容）。"""

    clicked = Signal()

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    """Music2Idea PySide6 古典乐谱纸风格主窗口。"""

    TAB_WORKSPACE = 0
    TAB_EDITOR = 1
    TAB_MODELS = 2
    _update_check_done = Signal(object)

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
        self._checking_update = False
        self._silent_update_check = False
        self._pending_update = None
        self._archive_install = not (self.base_dir / ".git").exists()
        self._editor_maximized = False
        self._pre_max_was_maximized = False
        self._app_prefs: AppPrefs = load_app_prefs(self.base_dir)
        self._update_check_done.connect(self._on_update_check_done)

        self.setWindowTitle("Music2Idea")
        self.setMinimumSize(880, 620)
        self._logo_path = resolve_app_logo_path(self.base_dir)
        app_icon = build_svg_app_icon(self._logo_path)
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)

        self.guide = None
        self.guide_seen = self.base_dir / ".music2idea" / "guide-v1.seen"
        self._build_ui()
        self._fit_window_to_screen()
        self._refresh_header_model_badge()
        if self._archive_install and self._app_prefs.auto_update:
            QTimer.singleShot(1800, lambda: self._on_check_update_clicked(automatic=True))

    def _fit_window_to_screen(self) -> None:
        """结合当前屏幕可用区域与 DPI 缩放设置合适窗口大小并居中显示。"""
        screen = QGuiApplication.primaryScreen()
        target_w, target_h = 1160, 790
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, max(880, avail.width() - 40))
            target_h = min(target_h, max(620, avail.height() - 48))
            self.resize(target_w, target_h)
            x = avail.x() + (avail.width() - target_w) // 2
            y = avail.y() + (avail.height() - target_h) // 2
            self.move(x, y)
        else:
            self.resize(target_w, target_h)

    def _build_ui(self) -> None:
        central = _ScoreSheetCanvas()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(5, 5, 5, 5)
        root.setSpacing(0)
        self._root_layout = root

        # ---- 顶部总谱眉题栏（紧凑单行 48px：五线谱穿底 + 左徽标 + 严格居中导航 + 右单行双签） ----
        header = ScoreHeaderFrame()
        header.setFixedHeight(48)
        self._header = header

        logo_emblem: BrandLogoWidget | TrebleClefWidget
        brand_logo = BrandLogoWidget(self._logo_path, size=28)
        if brand_logo.is_loaded:
            logo_emblem = brand_logo
        else:
            logo_emblem = TrebleClefWidget()
        self.brand_logo = logo_emblem
        brand_plate = _BrandPlateWidget(logo_emblem)
        self._brand_plate = brand_plate
        brand_plate.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        bp_layout = QHBoxLayout(brand_plate)
        bp_layout.setContentsMargins(2, 2, 10, 2)
        bp_layout.setSpacing(8)
        bp_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        bp_layout.addWidget(logo_emblem)

        title_lbl = QLabel("Music2Idea")
        title_lbl.setObjectName("AppTitle")
        title_lbl.setFont(resolve_serif_font(13.5, title=True, bold=True))
        bp_layout.addWidget(title_lbl)

        self.activity_meter = AudioLevelMeter(bars=9, bpm=120.0, auto_beat=True)
        bp_layout.addSpacing(4)
        bp_layout.addWidget(self.activity_meter)
        self.guide_button = QPushButton("入门引导")
        self.guide_button.setObjectName("SecondaryButton")
        self.guide_button.setToolTip("连接自己的 AI 助手，试一段四小节练习")
        self.guide_button.clicked.connect(self.show_ai_guide)
        bp_layout.addWidget(self.guide_button)

        # 滑动墨线导航尺：平级工作台视图切换（在顶栏内严格水平居中）
        self.nav_selector = SlidingSegmentedControl(
            [
                (self.TAB_WORKSPACE, "分轨扒谱"),
                (self.TAB_EDITOR, "编曲台"),
                (self.TAB_MODELS, "组件下载"),
            ],
            initial_value=self.TAB_WORKSPACE,
            accent_style=False,
        )
        self.nav_selector.setFixedHeight(30)
        self.nav_selector.setFont(resolve_serif_font(10.0, title=True, bold=True))
        self.nav_selector.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.nav_selector.selection_changed.connect(lambda idx: self.switch_page(int(idx)))

        stamp_tray = _StampTrayWidget()
        self._stamp_tray = stamp_tray
        stamp_tray.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        st_layout = QHBoxLayout(stamp_tray)
        st_layout.setContentsMargins(6, 2, 2, 2)
        st_layout.setSpacing(6)
        st_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.header_model_pill = _ClickablePillLabel("检测中...")
        self.header_model_pill.setObjectName("BadgeMuted")
        self.header_model_pill.setProperty("headerPill", True)
        self.header_model_pill.setProperty("clickable", True)
        self.header_model_pill.setFont(resolve_serif_font(8.2, bold=True))
        self.header_model_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.header_model_pill.clicked.connect(lambda: self.switch_page(self.TAB_MODELS))
        st_layout.addWidget(self.header_model_pill)

        hw_badge_text = self._format_compact_hw_badge()
        self.hw_pill = QLabel(hw_badge_text)
        self.hw_pill.setObjectName(
            "HardwareOkPill" if self.hw_info.cuda_available else "HardwareCpuPill"
        )
        self.hw_pill.setProperty("headerPill", True)
        self.hw_pill.setFont(resolve_serif_font(8.2, bold=True))
        self.hw_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.hw_pill.setToolTip(self._format_hw_tooltip())
        st_layout.addWidget(self.hw_pill)

        # 极简齿轮设置菜单（常驻顶栏最右端，仅 28px，收纳自动更新/立即检查/更新源/锁定官方源）
        self.settings_button = QPushButton()
        self.settings_button.setObjectName("HeaderGearButton")
        self.settings_button.setFixedSize(28, 28)
        self.settings_button.setIcon(svg_icon("settings", PALETTE["ink_sub"], size=15))
        self.settings_button.setIconSize(QSize(15, 15))
        self.settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_button.setToolTip("设置与更新（自动更新、更新源、网络偏好）")
        self._settings_menu = self._build_settings_menu()
        self.settings_button.setMenu(self._settings_menu)
        st_layout.addWidget(self.settings_button)

        header.set_header_slots(brand_plate, self.nav_selector, stamp_tray)
        root.addWidget(header)

        # ---- 书页翻页过渡容器 ----
        self.stack = AnimatedStackedWidget()
        self.workspace_page = WorkspacePage(
            base_dir=self.base_dir,
            models_dir=self.models_dir,
            hw_info=self.hw_info,
        )
        self.midi_editor_page = MidiEditorPage(
            base_dir=self.base_dir,
            models_dir=self.models_dir,
        )
        self.model_page = ModelManagerPage(
            models_dir=self.models_dir,
            vram_gb=self.hw_info.vram_gb,
            recommended_variant=self.hw_info.recommended_muscriptor_variant,
        )
        self.model_page.set_variant(str(self.workspace_page.muscriptor_selector.current_value()))
        self.workspace_page.variant_changed.connect(self._on_variant_changed)

        self.midi_editor_page.practice.reopen.connect(self.show_ai_guide)
        self.stack.addWidget(self.workspace_page)
        self.stack.addWidget(self.midi_editor_page)
        self.stack.addWidget(self.model_page)
        root.addWidget(self.stack, stretch=1)

        # ---- 跨页面信号联动 ----
        self.workspace_page.request_download_models.connect(self._on_request_download_models)
        self.workspace_page.request_open_model_center.connect(lambda: self.switch_page(self.TAB_MODELS))
        self.workspace_page.request_open_midi_editor.connect(self.open_midi_in_editor)
        self.workspace_page.output_dir_changed.connect(self.midi_editor_page.set_output_dir)
        self.workspace_page.activity_changed.connect(self._on_sep_activity)

        self.model_page.models_changed.connect(self._on_models_changed)
        self.model_page.task_selected.connect(self._open_ready_task)
        self.model_page.mode_unlocked_requested.connect(self._on_mode_unlocked)
        self.model_page.log_message.connect(self.workspace_page.append_log)
        self.model_page.activity_changed.connect(self._on_dl_activity)

        self.midi_editor_page.request_download_soundfont.connect(self._on_request_download_soundfont)
        self.midi_editor_page.request_quick_download_soundfont.connect(self._on_request_quick_download_soundfont)
        self.midi_editor_page.request_download_soundfont_queue.connect(
            lambda ids: self._on_request_download_models(ids, "")
        )
        self.midi_editor_page.maximize_requested.connect(self.set_editor_maximized)
        self.midi_editor_page.soundfonts_changed.connect(self.model_page.refresh_all_statuses)
        self.midi_editor_page.bpm_changed.connect(self.activity_meter.set_bpm)
        self.midi_editor_page.log_message.connect(self.workspace_page.append_log)

    def offer_ai_guide(self):
        """文件直达和已跳过的用户不自动弹窗。"""
        if (self.isVisible() and self.stack.currentIndex() == self.TAB_WORKSPACE
                and not self.guide_seen.exists() and not self._sep_busy):
            self.show_ai_guide()

    def show_ai_guide(self):
        if self.guide is None:
            self.guide = GuideDialog(self.base_dir, self)
            self.guide.finished.connect(self._remember_guide)
            self.guide.start.connect(self._start_practice)
        if not self.guide.isVisible():
            self.guide.page(0)
            self.guide.show()
        self.guide.raise_()
        self.guide.activateWindow()

    def _remember_guide(self, _result):
        try:
            self.guide_seen.parent.mkdir(parents=True, exist_ok=True)
            self.guide_seen.touch()
        except OSError:
            self.workspace_page.append_log("无法保存入门引导偏好，请检查项目目录的写入权限。")

    def _start_practice(self, demo):
        editor = self.midi_editor_page
        if demo:
            try:
                path = practice_score(self.base_dir)
            except OSError as exc:
                QMessageBox.warning(self.guide, "无法创建练习谱", str(exc))
                return
            if not editor.open_midi_file(path):
                return
        self.guide.accept()
        self.switch_page(self.TAB_EDITOR)
        editor.practice.show()

    def _on_sep_activity(self, active: bool) -> None:
        self._sep_busy = active
        self.activity_meter.set_active(self._sep_busy or self._dl_busy)

    def _on_dl_activity(self, active: bool) -> None:
        self._dl_busy = active
        self.activity_meter.set_active(self._sep_busy or self._dl_busy)

    def set_editor_maximized(self, active: bool) -> None:
        """将编曲台（含左侧乐器切换栏）铺满整个窗口，再次点击还原正常大小与顶部导航栏。"""
        target = bool(active)
        if target == self._editor_maximized:
            return
        self._editor_maximized = target
        if target:
            self._pre_max_was_maximized = self.isMaximized()
            self._header.setVisible(False)
            self._root_layout.setContentsMargins(0, 0, 0, 0)
            if not self._pre_max_was_maximized:
                self.showMaximized()
        else:
            self._header.setVisible(True)
            self._root_layout.setContentsMargins(5, 5, 5, 5)
            if not self._pre_max_was_maximized and self.isMaximized():
                self.showNormal()
        self.midi_editor_page.sync_maximized_visual(target)

    def switch_page(self, index: int) -> None:
        """切换主功能页并同步滑动导航尺与书页轻翻过渡动画（状态校验延后以免阻塞首帧）。"""
        if index != self.TAB_EDITOR and self._editor_maximized:
            self.set_editor_maximized(False)
        self.nav_selector.set_current_value(index, emit=False, animate=True)
        if self.stack.currentIndex() != index:
            self.stack.setCurrentIndexAnimated(index)
        if index == self.TAB_MODELS:
            QTimer.singleShot(250, self.model_page.refresh_all_statuses)
        elif index == self.TAB_EDITOR:
            # 延后至翻页过渡动画之后再懒加载 Chromium GPU 视图并刷新最近成谱，杜绝首帧卡顿
            def _activate_editor() -> None:
                self.midi_editor_page.ensure_initialized()
                self.midi_editor_page.notify_workspace_midis_updated()
                self.midi_editor_page.refresh_soundfont_banner()
                if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                    self.midi_editor_page.prompt_missing_soundfont(force=False)

            QTimer.singleShot(220, _activate_editor)

    def open_midi_in_editor(self, midi_path_str: str, ref_audio_str: str) -> None:
        """切换至编曲台并自动载入指定 MIDI 及对应参考原声。"""
        self.switch_page(self.TAB_EDITOR)
        if midi_path_str:
            ref = Path(ref_audio_str) if ref_audio_str else None
            self.midi_editor_page.open_midi_file(Path(midi_path_str), reference_audio=ref)
        else:
            self.midi_editor_page.ensure_initialized()
            self.midi_editor_page.notify_workspace_midis_updated()

    def _on_request_download_soundfont(self, model_id: str) -> None:
        """从编曲台跳转至「组件下载」的 MIDI 音源分区并定位对应音源。"""
        self.switch_page(self.TAB_MODELS)
        self.model_page.advanced_filter.set_current_value("soundfont", emit=True, animate=True)
        if model_id in self.model_page._cards:
            self.model_page._cards[model_id].select_variant(model_id)

    def _on_request_quick_download_soundfont(self, model_id: str) -> None:
        """在不切离编曲台的情况下，后台一键静默下载推荐专业音源并自动加载。"""
        self.model_page.start_download_queue([model_id], unlock_mode_id=None, silent_finish=True)

    def _on_request_download_models(self, model_ids: List[str], unlock_mode_id: str) -> None:
        self.switch_page(self.TAB_MODELS)
        self.model_page.start_download_queue(model_ids, unlock_mode_id=unlock_mode_id)

    def _open_ready_task(self, task: str) -> None:
        if self.workspace_page.is_running():
            QMessageBox.information(self, "正在处理歌曲", "请等当前歌曲处理完成后再切换。")
            return
        self.workspace_page.select_download_task(task)
        self.switch_page(self.TAB_WORKSPACE)

    def _on_models_changed(self) -> None:
        self.workspace_page.refresh_model_readiness(auto_pick_if_needed=False)
        self._refresh_header_model_badge()
        self.midi_editor_page.notify_soundfonts_updated()

    def _format_compact_hw_badge(self) -> str:
        """返回适合单行标题栏紧凑展示的显卡短铭牌（详细架构与精度见悬停提示）。"""
        if not self.hw_info.cuda_available:
            return self.hw_info.summary_text
        short_gpu = self.hw_info.gpu_name.replace("NVIDIA GeForce ", "").strip()
        if len(short_gpu) > 20:
            short_gpu = short_gpu[:19] + "…"
        vram = f"{self.hw_info.vram_gb:.0f}G" if self.hw_info.vram_gb else ""
        parts = [p for p in (short_gpu, vram) if p]
        return " · ".join(parts)

    def _format_hw_tooltip(self) -> str:
        """生成详细硬件能力悬停说明。"""
        if not self.hw_info.cuda_available:
            return f"{self.hw_info.summary_text}\n推理精度：FP32"
        cc = (
            f"SM {self.hw_info.compute_capability[0]}.{self.hw_info.compute_capability[1]}"
            if self.hw_info.compute_capability
            else "未知"
        )
        return (
            f"显卡型号：{self.hw_info.gpu_name}\n"
            f"架构代际：{self.hw_info.gpu_arch} ({cc})\n"
            f"总显存：{self.hw_info.vram_gb:.1f} GB\n"
            f"推荐精度：{self.hw_info.recommended_precision}\n"
            f"ONNX CUDA：{'已就绪' if self.hw_info.onnx_cuda_available else 'CPU 极速回退'}"
        )

    def _on_mode_unlocked(self, mode_id: str) -> None:
        self.workspace_page.try_select_unlocked_mode(mode_id)
        self._refresh_header_model_badge()
        self.switch_page(0)
        QMessageBox.information(
            self,
            "模型就绪，已解锁工作流",
            "所需模型已全部下载并校验通过，已自动切回工作台并选中对应工作模式。",
        )

    def _on_variant_changed(self, variant: str) -> None:
        self.model_page.set_variant(variant)
        self._refresh_header_model_badge()

    def _refresh_header_model_badge(self) -> None:
        ready = self.model_page.task_ready
        labels = []
        if ready("vocal_inst") or ready("six_stem_direct"):
            labels.append("分离")
        if ready("auto"):
            labels.append("分轨转谱")
        if ready("dettato"):
            labels.append("速写")
        pill = self.header_model_pill
        pill.set_leading_icon("check" if labels else None, PALETTE["ink_body"], size=11, gap=4)
        pill.setText(" · ".join(labels) + "可用" if labels else "按需下载")
        pill.setObjectName("BadgeReady" if labels else "BadgeMissing")
        pill.setToolTip("查看可用功能或按用途下载组件\n" + self._format_hw_tooltip())
        repolish(self.header_model_pill)
        self.header_model_pill.adjustSize()
        self._adapt_header()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "hw_pill"):
            self._adapt_header()

    def _build_settings_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.aboutToShow.connect(self._sync_settings_menu_state)

        self._act_auto_update = QAction("启动时自动更新", menu)
        self._act_auto_update.setCheckable(True)
        self._act_auto_update.setToolTip("开启后每次启动自动检查 GitHub / Gitee 上游更新，依赖变更时自动升级")
        if self._archive_install:
            self._act_auto_update.setText("启动时自动检查更新")
            self._act_auto_update.setToolTip("后台检查版本，按网络偏好选择下载线路，确认后安装并重启")
        self._act_auto_update.toggled.connect(self._on_toggle_auto_update)
        menu.addAction(self._act_auto_update)

        self._act_check_update = QAction("立即检查更新", menu)
        self._act_check_update.triggered.connect(self._on_check_update_clicked)
        menu.addAction(self._act_check_update)

        src_menu = menu.addMenu("更新源")
        self._update_source_menu = src_menu
        src_group = QActionGroup(src_menu)
        src_group.setExclusive(True)
        self._src_actions = {}
        self._source_labels = {
            "auto": "自动测速（官方 / 国内镜像）" if self._archive_install else "自动测速（GitHub / Gitee）",
            "github": "优先 GitHub",
            "gitee": "优先国内镜像" if self._archive_install else "优先 Gitee",
        }
        for key, label in self._source_labels.items():
            act = QAction(label, src_menu)
            act.setCheckable(True)
            act.triggered.connect(lambda checked, k=key: self._on_select_update_source(k) if checked else None)
            src_group.addAction(act)
            src_menu.addAction(act)
            self._src_actions[key] = act

        menu.addSeparator()

        self._act_lock_official = QAction("锁定官方源（代理 / 海外）", menu)
        self._act_lock_official.setCheckable(True)
        self._act_lock_official.toggled.connect(self._on_toggle_lock_official)
        menu.addAction(self._act_lock_official)

        menu.addSeparator()

        act_open_dir = QAction("打开程序目录", menu)
        act_open_dir.triggered.connect(self._open_app_dir)
        menu.addAction(act_open_dir)
        return menu

    def _sync_settings_menu_state(self) -> None:
        self._app_prefs = load_app_prefs(self.base_dir)
        self._act_auto_update.blockSignals(True)
        self._act_auto_update.setChecked(self._app_prefs.auto_update)
        self._act_auto_update.blockSignals(False)

        self._act_lock_official.blockSignals(True)
        self._act_lock_official.setChecked(self._app_prefs.lock_official_source)
        self._act_lock_official.blockSignals(False)
        self._update_source_menu.setEnabled(not (self._archive_install and self._app_prefs.lock_official_source))

        for key, act in self._src_actions.items():
            act.blockSignals(True)
            act.setChecked(self._app_prefs.update_source == key)
            act.blockSignals(False)

        self._act_check_update.setEnabled(not self._checking_update)
        self._act_check_update.setText("正在检查更新…" if self._checking_update else "立即检查更新")

    def _on_toggle_auto_update(self, checked: bool) -> None:
        self._app_prefs.auto_update = bool(checked)
        save_app_prefs(self.base_dir, self._app_prefs)
        state = "已开启（下次启动自动检测 GitHub / Gitee，依赖变更时自动升级）" if checked else "已关闭（启动时不再自动检查更新）"
        if checked and self._archive_install:
            state = "已开启（下次启动自动检查源码包）"
        self.workspace_page.append_log(f"[更新] 启动时自动更新{state}。")

    def _on_toggle_lock_official(self, checked: bool) -> None:
        self._app_prefs.lock_official_source = bool(checked)
        save_app_prefs(self.base_dir, self._app_prefs)
        msg = "已锁定官方源" if checked else f"已恢复选源设置：{self._source_labels[self._app_prefs.update_source]}"
        self.workspace_page.append_log(f"[网络] {msg}。")

    def _on_select_update_source(self, source_key: str) -> None:
        self._app_prefs.update_source = source_key
        save_app_prefs(self.base_dir, self._app_prefs)
        self.workspace_page.append_log(f"[更新] 上游更新源已切换为：{self._source_labels[source_key]}。")

    def _open_app_dir(self) -> None:
        try:
            os.startfile(str(self.base_dir))
        except OSError:
            pass

    def _on_check_update_clicked(self, *, automatic=False) -> None:
        if self._checking_update:
            return
        self._checking_update = True
        self._silent_update_check = automatic
        source = "源码包" if self._archive_install else "GitHub / Gitee"
        self.workspace_page.append_log(f"[更新] 正在检查 {source}...")
        prefs_snap = AppPrefs(
            auto_update=self._app_prefs.auto_update,
            update_source=self._app_prefs.update_source,
            lock_official_source=self._app_prefs.lock_official_source,
        )

        def _worker() -> None:
            result = check_for_updates(self.base_dir, prefs=prefs_snap)
            self._update_check_done.emit(result)

        threading.Thread(target=_worker, name="m2i-update-check", daemon=True).start()

    def _on_update_check_done(self, result: UpdateCheckResult) -> None:
        self._checking_update = False
        self.workspace_page.append_log(f"[更新] {result.message}")

        if result.status != "update_available":
            if not self._silent_update_check:
                QMessageBox.information(self, "检查更新", result.message)
            return

        details = [f"来源：{result.remote_name}", f"新增提交：{result.behind_count} 个"]
        if result.archive is not None:
            details = [f"来源：{result.remote_name} · {result.current_branch}",
                       f"有 {len(result.changed_files)} 个文件不同，包括可能的本地修改。",
                       "退出后将备份并同步这些文件，然后自动重启。工程、模型权重和偏好设置会保留。",
                       "备份位置：.music2idea/backups"]
        if result.latest_summary:
            details.append(f"最新说明：{result.latest_summary}")
        if result.needs_dep_sync:
            details.append("注意：本次更新涉及依赖清单变化，拉取后重启将自动升级环境。")
        if result.needs_exe_replace:
            details.append("注意：本次更新包含启动器 Music2Idea.exe，需退出软件后拉取并自动重启。")

        ans = QMessageBox.question(
            self,
            "发现新版本",
            "\n".join(details) + "\n\n是否立即更新？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return

        if result.archive is not None or result.needs_exe_replace or result.needs_dep_sync:
            self._pending_update = result
            self.close()
            self._pending_update = None
            return

        ok, msg = apply_fast_forward_update(self.base_dir, result)
        if ok:
            self.workspace_page.append_log(f"[更新] {msg}")
            QMessageBox.information(self, "更新完成", "已拉取最新代码，重启软件后新功能完全生效。")
        else:
            QMessageBox.warning(self, "更新失败", msg)

    def _adapt_header(self):
        # 窄屏优先保留导航和入门入口，硬件信息折入组件提示。
        width = self.width() - 10
        left = self._brand_plate.sizeHint().width()
        right = self._stamp_tray.sizeHint().width()
        if self.hw_pill.isHidden():
            right += self.hw_pill.sizeHint().width() + self._stamp_tray.layout().spacing()
        if self.activity_meter.isHidden():
            left += self.activity_meter.width() + self._brand_plate.layout().spacing()
        spare = width - 52 - self.nav_selector.sizeHint().width() - left - right
        self.hw_pill.setVisible(spare >= 0)
        self.activity_meter.setVisible(spare + self.hw_pill.sizeHint().width() >= 0)
        self._header.relayout_slots()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        running_sep = self.workspace_page.is_running()
        running_dl = self.model_page.is_downloading()
        dirty_midi = self.midi_editor_page.has_unsaved_changes()
        if running_sep or running_dl or dirty_midi:
            tasks = []
            if running_sep:
                tasks.append("音频分离任务")
            if running_dl:
                tasks.append("模型下载任务（已下载进度将作为断点保留）")
            if dirty_midi:
                tasks.append("编曲台尚未保存的 MIDI 修改")
            reply = QMessageBox.question(
                self,
                "确认退出",
                f"当前仍有{' 与 '.join(tasks)}，确定要停止并退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        # 等用户确认放弃未保存内容后再启动助手，取消退出时不留下后台更新。
        if self._pending_update is not None:
            ok, msg = launch_deferred_update_and_restart(self.base_dir, self._pending_update, pid=os.getpid())
            if not ok:
                QMessageBox.warning(self, "更新失败", msg)
                event.ignore()
                return
        self.workspace_page.shutdown()
        self.model_page.shutdown()
        self.midi_editor_page.shutdown()
        event.accept()
