"""模型与下载馆页面：音频分离/转 MIDI 分栏、同模型多尺寸卡内切换与网盘断点导入。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QEasingCurve, QObject, QRectF, QThread, QUrl, QVariantAnimation, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QGuiApplication,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.downloader import (
    DownloadCancelledError,
    DownloadProgress,
    ROUTE_AUTO,
    ROUTE_CN_MIRROR,
    ROUTE_GLOBAL,
    download_model,
    get_part_file_path,
    import_custom_soundfont_file,
    import_local_model_file,
)
from core.model_catalog import (
    MIDI_CARD_GROUPS,
    MODEL_SPECS,
    NETDISK_URL,
    SEPARATION_CARD_GROUPS,
    SEPARATION_MODEL_ORDER,
    SOUNDFONT_CARD_GROUPS,
    ModelCardGroup,
    ModelSpec,
    ModelStatus,
    get_all_model_statuses,
)
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import (
    EngravedInkButton,
    FlowLayout,
    SlidingSegmentedControl,
    SmoothProgressBar,
    VerticalScrollArea,
    _accept_url_drag_event,
    _extract_dropped_local_paths,
    _lerp_color,
    build_folio_header,
    repolish,
)


RECOMMENDED_MIDI_PACK: tuple[str, ...] = ("adtof_drums", "game_small", "muscriptor_small", "beat_this")


def _format_eta(seconds: Optional[float]) -> str:
    """将剩余秒数格式化为简洁中文时间文本。"""
    if seconds is None or seconds < 0:
        return "计算中"
    sec = int(round(seconds))
    if sec < 60:
        return f"剩余 {sec}s"
    mins, rem = divmod(sec, 60)
    return f"剩余 {mins}m{rem:02d}s"


class _DownloadWorker(QObject):
    """在后台线程顺序执行一个或多个模型的断点下载任务。"""

    progress_changed = Signal(object)  # DownloadProgress
    model_finished = Signal(str, bool, str)  # (model_id, success, message)
    batch_finished = Signal(bool, str)  # (all_ok, summary)
    log_message = Signal(str)

    def __init__(
        self,
        model_ids: List[str],
        models_dir: Path,
        route_mode: str,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.model_ids = model_ids
        self.models_dir = models_dir
        self.route_mode = route_mode
        self.cancel_event = cancel_event

    def run(self) -> None:
        all_ok = True
        cancelled = False
        error_notes: List[str] = []

        for mid in self.model_ids:
            if self.cancel_event.is_set():
                cancelled = True
                all_ok = False
                break

            try:
                download_model(
                    model_id=mid,
                    models_dir=self.models_dir,
                    route_mode=self.route_mode,
                    progress_cb=lambda prog: self.progress_changed.emit(prog),
                    log_cb=lambda msg: self.log_message.emit(msg),
                    cancel_event=self.cancel_event,
                )
                self.model_finished.emit(mid, True, "下载并校验完成")
            except DownloadCancelledError as exc:
                cancelled = True
                all_ok = False
                self.model_finished.emit(mid, False, str(exc))
                break
            except Exception as exc:
                all_ok = False
                msg = str(exc)
                error_notes.append(f"{MODEL_SPECS[mid].short_name}: {msg}")
                self.model_finished.emit(mid, False, msg)

        if cancelled:
            self.batch_finished.emit(False, "下载已暂停（断点进度已保存，可随时继续）")
        elif all_ok:
            self.batch_finished.emit(True, "所选模型已全部下载并校验就绪")
        else:
            self.batch_finished.emit(False, "\n\n".join(error_notes) or "部分模型下载失败")


class NetdiskDropBanner(QFrame):
    """123 网盘分流虚线信封区：悬停拖入时平滑呈古纸选中底纹与浓墨框线。"""

    files_dropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._drag_t = 0.0
        self._drag_anim = QVariantAnimation(self)
        self._drag_anim.setDuration(160)
        self._drag_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._drag_anim.valueChanged.connect(self._on_anim)

    def _on_anim(self, val: float) -> None:
        self._drag_t = float(val)
        self.update()

    def _set_active(self, active: bool) -> None:
        self._drag_anim.stop()
        self._drag_anim.setStartValue(self._drag_t)
        self._drag_anim.setEndValue(1.0 if active else 0.0)
        self._drag_anim.start()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            self._set_active(True)
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802
        self._set_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self._set_active(False)
        if _accept_url_drag_event(event):
            paths = _extract_dropped_local_paths(event)
            if paths:
                self.files_dropped.emit(paths)
            return
        super().dropEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        bg = _lerp_color(QColor(PALETTE["paper_folio"]), QColor(PALETTE["paper_selected"]), self._drag_t)
        border = _lerp_color(QColor(PALETTE["barline_heavy"]), QColor(PALETTE["ink_deep"]), self._drag_t)

        pen = QPen(border, 1.5, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(0.75, 0.75, self.width() - 1.5, self.height() - 1.5), 2.0, 2.0)


class ModelCardWidget(QFrame):
    """单个开源模型族卡片：支持多尺寸规格卡内切换、轨道最佳定位标明与断点下载。"""

    download_clicked = Signal(str)
    cancel_clicked = Signal(str)
    import_clicked = Signal(str)

    def __init__(self, group: ModelCardGroup, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.group = group
        self._active_model_id: str = group.default_variant_id or group.variant_ids[0]
        self.spec: ModelSpec = MODEL_SPECS[self._active_model_id]
        self._is_downloading = False
        self._hover_t = 0.0
        self._last_statuses: Dict[str, ModelStatus] = {}
        self._last_part_bytes: Dict[str, int] = {}
        self._last_downloading_id: Optional[str] = None
        self._last_any_downloading: bool = False

        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(180)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_step)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 10, 14, 10)
        self._layout.setSpacing(5)

        # 第一行：模型家族标题 + 音轨最佳 SOTA 铭牌 + 轻量协议标签（悬停看详尽边界说明）+ 就绪章
        top = QHBoxLayout()
        top.setSpacing(8)

        self.title_label = QLabel(group.title)
        self.title_label.setFont(resolve_serif_font(10.5, title=True, bold=True))
        self.title_label.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        self.title_label.setWordWrap(True)
        top.addWidget(self.title_label)

        badges_wrap = QWidget()
        badges_flow = FlowLayout(badges_wrap, margin=0, h_spacing=6, v_spacing=4)

        self.metric_pill = QLabel("")
        self.metric_pill.setObjectName("BadgeInfo")
        self.metric_pill.setFont(resolve_serif_font(8.5, bold=True))
        badges_flow.addWidget(self.metric_pill)

        self.license_pill = QLabel("")
        badges_flow.addWidget(self.license_pill)

        self.installed_variants_pill = QLabel("")
        self.installed_variants_pill.setObjectName("BadgeReady")
        self.installed_variants_pill.setFont(resolve_serif_font(8.3))
        self.installed_variants_pill.setVisible(False)
        badges_flow.addWidget(self.installed_variants_pill)

        top.addWidget(badges_wrap, stretch=1)

        self.status_pill = QLabel("检测中...")
        self.status_pill.setObjectName("BadgeMuted")
        self.status_pill.setFont(resolve_serif_font(8.7))
        top.addWidget(self.status_pill)
        self._layout.addLayout(top)

        # 可选多尺寸切换尺（同一模型的 Small / Medium / Large 合并为单卡片内切换）
        self.variant_selector: Optional[SlidingSegmentedControl] = None
        if len(group.variant_ids) > 1:
            var_row = QHBoxLayout()
            var_row.setSpacing(8)
            var_lbl = QLabel("规格尺寸：")
            var_lbl.setObjectName("ParamLabel")
            var_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
            var_row.addWidget(var_lbl)

            items = list(group.variant_labels) if group.variant_labels else [
                (vid, MODEL_SPECS[vid].short_name) for vid in group.variant_ids
            ]
            self.variant_selector = SlidingSegmentedControl(
                items,
                initial_value=self._active_model_id,
                compact=True,
            )
            self.variant_selector.selection_changed.connect(self._on_variant_changed)
            var_row.addWidget(self.variant_selector, stretch=1)
            self._layout.addLayout(var_row)

        # 第二行：简洁一句话用途（文件技术详情、上游仓库与完整协议说明收进悬停提示）
        self.role_label = QLabel("")
        self.role_label.setFont(resolve_serif_font(9.0))
        self.role_label.setStyleSheet(f"color: {PALETTE['ink_body']};")
        self.role_label.setWordWrap(True)
        self._layout.addWidget(self.role_label)

        # 保留紧凑技术注脚（仅显示体积，详情悬停查看）
        self.meta_label = QLabel("")
        self.meta_label.setObjectName("FaintHint")
        self.meta_label.setFont(resolve_serif_font(8.4))
        self._layout.addWidget(self.meta_label)

        # 第四行：下载进度区
        self.progress_wrap = QWidget()
        p_layout = QVBoxLayout(self.progress_wrap)
        p_layout.setContentsMargins(0, 2, 0, 2)
        p_layout.setSpacing(3)

        self.progress_bar = SmoothProgressBar()
        self.progress_text = QLabel("")
        self.progress_text.setObjectName("MutedHint")
        self.progress_text.setFont(resolve_serif_font(8.8))

        p_layout.addWidget(self.progress_bar)
        p_layout.addWidget(self.progress_text)
        self.progress_wrap.setVisible(False)
        self._layout.addWidget(self.progress_wrap)

        # 第五行：操作按钮
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.action_btn = EngravedInkButton("下载模型", hero=False)
        self.action_btn.clicked.connect(self._on_action_clicked)
        btn_row.addWidget(self.action_btn)

        self.import_btn = QPushButton("从本地 / 网盘导入")
        self.import_btn.setObjectName("SecondaryButton")
        self.import_btn.clicked.connect(lambda: self.import_clicked.emit(self._active_model_id))
        btn_row.addWidget(self.import_btn)

        btn_row.addStretch()
        self._layout.addLayout(btn_row)

        self._sync_spec_texts()

    def active_model_id(self) -> str:
        """返回卡片当前选中的规格模型 ID。"""
        return self._active_model_id

    def select_variant(self, model_id: str) -> None:
        """以编程方式切换卡片当前激活的尺寸变体。"""
        if model_id not in self.group.variant_ids:
            return
        self._active_model_id = model_id
        self.spec = MODEL_SPECS[model_id]
        if self.variant_selector is not None:
            self.variant_selector.set_current_value(model_id, emit=False, animate=False)
        self._sync_spec_texts()
        if self._last_statuses:
            self.refresh_from_statuses(
                statuses=self._last_statuses,
                part_bytes_map=self._last_part_bytes,
                active_model_id=self._last_downloading_id,
                any_downloading=self._last_any_downloading,
            )

    def _on_variant_changed(self, variant_id: object) -> None:
        self._active_model_id = str(variant_id)
        self.spec = MODEL_SPECS[self._active_model_id]
        self._sync_spec_texts()
        if self._last_statuses:
            self.refresh_from_statuses(
                statuses=self._last_statuses,
                part_bytes_map=self._last_part_bytes,
                active_model_id=self._last_downloading_id,
                any_downloading=self._last_any_downloading,
            )

    def _sync_spec_texts(self) -> None:
        spec = self.spec
        self.metric_pill.setText(spec.metrics_badge)

        if spec.is_non_commercial:
            self.license_pill.setText(f"{spec.license_id} · 禁售权重")
            self.license_pill.setObjectName("BadgeNonCommercial")
        else:
            self.license_pill.setText(f"协议：{spec.license_id}")
            self.license_pill.setObjectName("BadgeMuted")
        self.license_pill.setFont(resolve_serif_font(8.4, bold=spec.is_non_commercial))
        self.license_pill.setToolTip(spec.license_notice or f"开源协议：{spec.license_id}")
        repolish(self.license_pill)

        cfg_note = f"\n配套配置：{spec.yaml_filename}" if spec.requires_yaml else ""
        tech_tip = (
            f"权重文件：{spec.filename} ({spec.size_mb_text}){cfg_note}\n"
            f"定位：{spec.track_role or spec.metrics_badge}\n"
            f"上游来源：{spec.upstream_repo}\n"
            f"{spec.license_notice or f'开源协议：{spec.license_id}'}"
        )
        self.role_label.setText(spec.role_summary)
        self.role_label.setToolTip(tech_tip)
        self.meta_label.setText(f"体积：{spec.size_mb_text}  ·  {spec.filename}（悬停查看技术与来源说明）")
        self.meta_label.setToolTip(tech_tip)

    def _on_hover_step(self, val: float) -> None:
        self._hover_t = float(val)
        shift = round(2.0 * self._hover_t)
        self._layout.setContentsMargins(16 + shift, 10, 14, 10)
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_t)
        self._hover_anim.setEndValue(1.0)
        self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_t)
        self._hover_anim.setEndValue(0.0)
        self._hover_anim.start()
        super().leaveEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setPen(QPen(QColor(PALETTE["barline"]), 1.0))
        painter.setBrush(QColor(PALETTE["paper_folio"]))
        painter.drawRoundedRect(rect, 2.0, 2.0)

        base_bar = QColor(PALETTE["brass_note"]) if self.spec.is_non_commercial else QColor(PALETTE["barline_heavy"])
        left_col = _lerp_color(base_bar, QColor(PALETTE["ink_deep"]), self._hover_t)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(left_col)
        painter.drawRect(QRectF(0.5, 0.5, 4.0, max(0.0, self.height() - 1.0)))

    def _on_action_clicked(self) -> None:
        if self._is_downloading:
            self.cancel_clicked.emit(self._active_model_id)
        else:
            self.download_clicked.emit(self._active_model_id)

    def refresh_from_statuses(
        self,
        *,
        statuses: Dict[str, ModelStatus],
        part_bytes_map: Dict[str, int],
        active_model_id: Optional[str],
        any_downloading: bool,
    ) -> None:
        """根据当前选中变体刷新状态印章、多尺寸已装摘要与下载按钮。"""
        self._last_statuses = statuses
        self._last_part_bytes = part_bytes_map
        self._last_downloading_id = active_model_id
        self._last_any_downloading = any_downloading

        # 若下载中的正好是同族其它尺寸，自动跟随展示该尺寸进度
        if active_model_id in self.group.variant_ids and active_model_id != self._active_model_id:
            self._active_model_id = active_model_id
            self.spec = MODEL_SPECS[active_model_id]
            if self.variant_selector is not None:
                self.variant_selector.set_current_value(active_model_id, emit=False, animate=False)
            self._sync_spec_texts()

        if len(self.group.variant_ids) > 1:
            ready_names = [
                MODEL_SPECS[vid].short_name.split()[-1]
                for vid in self.group.variant_ids
                if statuses[vid].is_ready
            ]
            if ready_names:
                self.installed_variants_pill.setText(f"本机已含：{'/'.join(ready_names)}")
                self.installed_variants_pill.setVisible(True)
            else:
                self.installed_variants_pill.setVisible(False)

        st = statuses[self._active_model_id]
        part_bytes = part_bytes_map.get(self._active_model_id, 0)
        self.refresh_status(
            is_ready=st.is_ready,
            reason=st.reason,
            part_bytes=part_bytes,
            active_model_id=active_model_id,
            any_downloading=any_downloading,
        )

    def refresh_status(
        self,
        *,
        is_ready: bool,
        reason: str,
        part_bytes: int,
        active_model_id: Optional[str],
        any_downloading: bool,
    ) -> None:
        """同步本地权重状态、断点缓存提示与下载按钮可用性。"""
        self._is_downloading = active_model_id == self._active_model_id
        is_builtin = self.spec.model_format == "builtin_pt"

        if self._is_downloading:
            self.status_pill.setText("下载中")
            self.status_pill.setObjectName("BadgeInfo")
            self.progress_wrap.setVisible(True)
            self.action_btn.setEnabled(True)
            self.action_btn.set_running_visual(True, "暂停 / 取消下载")
            self.import_btn.setEnabled(False)
        elif is_ready:
            self.status_pill.setText("✓ 内置就绪" if is_builtin else "✓ 已就绪")
            self.status_pill.setObjectName("BadgeReady")
            self.progress_wrap.setVisible(False)
            self.progress_bar.setAnimatedPercent(100, immediate=True)
            self.action_btn.set_running_visual(False)
            self.action_btn.setText("✓ 随包内置就绪" if is_builtin else "✓ 已就绪")
            self.action_btn.setEnabled(False)
            self.import_btn.setEnabled(not any_downloading)
        else:
            self.progress_wrap.setVisible(False)
            self.action_btn.set_running_visual(False)
            if is_builtin:
                self.status_pill.setText("未检测到内置权重")
                self.status_pill.setObjectName("BadgeMissing")
                self.action_btn.setText("需安装 transkun 包")
                self.action_btn.setEnabled(False)
            elif part_bytes > 0:
                mb = part_bytes / (1024 * 1024)
                self.status_pill.setText(f"已缓存 {mb:.1f} MB")
                self.status_pill.setObjectName("BadgeInfo")
                self.action_btn.setText(f"继续断点下载 ({self.spec.size_mb_text})")
                self.action_btn.setEnabled(not any_downloading)
            else:
                self.status_pill.setText(reason if "缺少配置文件" in reason else "尚未获取")
                self.status_pill.setObjectName("BadgeMissing")
                self.action_btn.setText(f"下载模型 ({self.spec.size_mb_text})")
                self.action_btn.setEnabled(not any_downloading)

            self.import_btn.setEnabled(not any_downloading)

        repolish(self.status_pill)

    def apply_progress(self, prog: DownloadProgress) -> None:
        """更新卡片内实时下载进度与速率提示。"""
        if prog.model_id not in self.group.variant_ids:
            return
        if prog.model_id != self._active_model_id:
            self.select_variant(prog.model_id)
        self.progress_wrap.setVisible(True)
        total = max(prog.total_bytes, 1)
        pct = min((prog.downloaded_bytes / total) * 100.0, 100.0)
        self.progress_bar.setAnimatedPercent(pct)
        dl_mb = prog.downloaded_bytes / (1024 * 1024)
        total_mb = total / (1024 * 1024)
        speed_mb = prog.speed_bps / (1024 * 1024)
        self.progress_text.setText(
            f"{prog.route_label} · {prog.stage_text}  |  "
            f"{dl_mb:.1f} / {total_mb:.1f} MB ({pct:.1f}%)  |  "
            f"{speed_mb:.2f} MB/s  |  {_format_eta(prog.eta_seconds)}"
        )


class ModelManagerPage(QWidget):
    """模型与下载馆主页面（古典乐谱纸版 · 精简顶部区 + 变体合并藏书卡）。"""

    models_changed = Signal()
    mode_unlocked_requested = Signal(str)
    log_message = Signal(str)
    activity_changed = Signal(bool)

    def __init__(self, models_dir: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.models_dir = models_dir
        self._route_mode = ROUTE_AUTO
        self._category_filter = "all"
        self._active_model_id: Optional[str] = None
        self._is_busy = False
        self._pending_unlock_mode: Optional[str] = None
        self._silent_finish = False
        self._thread: Optional[QThread] = None
        self._worker: Optional[_DownloadWorker] = None
        self._cancel_event = threading.Event()
        self._group_cards: Dict[str, ModelCardWidget] = {}
        self._cards: Dict[str, ModelCardWidget] = {}

        self._build_ui()
        self.refresh_all_statuses()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 10, 18, 10)
        outer.setSpacing(8)

        # 紧凑顶部下载控制与分类条
        route_card = QFrame()
        route_card.setObjectName("SectionCard")
        rc_outer = QVBoxLayout(route_card)
        rc_outer.setContentsMargins(12, 7, 12, 7)
        rc_outer.setSpacing(6)

        rc_flow_wrap = QWidget()
        rc_flow = FlowLayout(rc_flow_wrap, margin=0, h_spacing=8, v_spacing=5)

        route_title = QLabel("线路：")
        route_title.setObjectName("ParamLabel")
        route_title.setFont(resolve_serif_font(9.6, title=True, bold=True))
        rc_flow.addWidget(route_title)

        self.route_selector = SlidingSegmentedControl(
            [
                (ROUTE_AUTO, "智能双线"),
                (ROUTE_CN_MIRROR, "国内镜像"),
                (ROUTE_GLOBAL, "海外官方"),
            ],
            initial_value=ROUTE_AUTO,
            compact=True,
        )
        self.route_selector.selection_changed.connect(self._set_route_mode)
        rc_flow.addWidget(self.route_selector)

        self.category_selector = SlidingSegmentedControl(
            [
                ("all", "全部"),
                ("separation", "分轨引擎"),
                ("midi", "扒谱引擎"),
                ("soundfont", "MIDI 音源"),
            ],
            initial_value="all",
            compact=True,
        )
        self.category_selector.selection_changed.connect(self._set_category_filter)
        rc_flow.addWidget(self.category_selector)

        self.btn_download_missing = EngravedInkButton("一键下载缺失分离模型", hero=False)
        self.btn_download_missing.clicked.connect(self.download_all_missing)
        rc_flow.addWidget(self.btn_download_missing)

        self.btn_download_midi_pack = QPushButton("补齐推荐转 MIDI 套件")
        self.btn_download_midi_pack.setObjectName("SecondaryButton")
        self.btn_download_midi_pack.clicked.connect(self.download_recommended_midi_pack)
        rc_flow.addWidget(self.btn_download_midi_pack)

        btn_open_dir = QPushButton("打开 models 目录")
        btn_open_dir.setObjectName("SecondaryButton")
        btn_open_dir.clicked.connect(self._open_models_dir)
        rc_flow.addWidget(btn_open_dir)

        rc_outer.addWidget(rc_flow_wrap)
        outer.addWidget(route_card)

        # 紧凑型 123 网盘分流与本地权重直拖导入条（版权与免责详细说明已收归 README.md）
        netdisk_card = NetdiskDropBanner()
        netdisk_card.files_dropped.connect(self._import_dropped_files)
        nd_layout = QHBoxLayout(netdisk_card)
        nd_layout.setContentsMargins(14, 7, 14, 7)
        nd_layout.setSpacing(10)

        nd_text = QLabel(
            f"✉ <b>手动 / 网盘导入：</b>直接将下载好的权重包或 .sf3 / .sf2 音源拖到此处即可自动校验归位"
        )
        nd_text.setToolTip(f"123 网盘分流地址：{NETDISK_URL}")
        nd_text.setObjectName("MutedHint")
        nd_text.setFont(resolve_serif_font(8.9))
        nd_text.setWordWrap(True)
        nd_layout.addWidget(nd_text, stretch=1)

        btn_copy_nd = QPushButton("复制链接")
        btn_copy_nd.setObjectName("SecondaryButton")
        btn_copy_nd.clicked.connect(self._copy_netdisk_link)
        nd_layout.addWidget(btn_copy_nd)

        btn_open_nd = QPushButton("打开网盘")
        btn_open_nd.setObjectName("SecondaryButton")
        btn_open_nd.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(NETDISK_URL)))
        nd_layout.addWidget(btn_open_nd)

        btn_pick_ckpt = QPushButton("选择文件导入")
        btn_pick_ckpt.setObjectName("SecondaryButton")
        btn_pick_ckpt.clicked.connect(lambda: self._browse_and_import(target_model_id=None))
        nd_layout.addWidget(btn_pick_ckpt)

        outer.addWidget(netdisk_card)

        # 分栏藏书卡滚动区（分离 3 张 + 转 MIDI 5 张，多尺寸卡内切换）
        self.cards_scroll = VerticalScrollArea()
        self.cards_scroll.setWidgetResizable(True)
        self.cards_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cards_scroll.viewport().setAutoFillBackground(False)
        scroll_inner = QWidget()
        scroll_inner.setObjectName("ScrollContent")
        cards_layout = QVBoxLayout(scroll_inner)
        cards_layout.setContentsMargins(0, 0, 8, 4)
        cards_layout.setSpacing(10)

        def _register_group_card(group: ModelCardGroup, parent_layout: QVBoxLayout) -> None:
            card = ModelCardWidget(group)
            card.download_clicked.connect(self._on_download_single)
            card.cancel_clicked.connect(lambda _mid: self.cancel_download())
            card.import_clicked.connect(lambda m_id: self._browse_and_import(target_model_id=m_id))
            self._group_cards[group.group_id] = card
            for vid in group.variant_ids:
                self._cards[vid] = card
            parent_layout.addWidget(card)

        # ---- 分栏一：音频分离模型 ----
        self.sep_section = QWidget()
        sep_col = QVBoxLayout(self.sep_section)
        sep_col.setContentsMargins(0, 0, 0, 0)
        sep_col.setSpacing(7)
        sep_col.addLayout(build_folio_header("Ⅰ. 音频分离模型（RoFormer SOTA）", "人声伴奏 · 6 轨全乐器 · 主唱和声"))
        for grp in SEPARATION_CARD_GROUPS:
            _register_group_card(grp, sep_col)
        cards_layout.addWidget(self.sep_section)

        # ---- 分栏二：转 MIDI 乐谱模型 ----
        self.midi_section = QWidget()
        midi_col = QVBoxLayout(self.midi_section)
        midi_col.setContentsMargins(0, 0, 0, 0)
        midi_col.setSpacing(7)
        midi_col.addLayout(
            build_folio_header(
                "Ⅱ. 转 MIDI 乐谱模型（3 专精 + 1 通用 SOTA）",
                "钢琴/鼓/人声专精 · 吉他贝斯多轨 · 协议见 README",
            )
        )
        for grp in MIDI_CARD_GROUPS:
            _register_group_card(grp, midi_col)
        cards_layout.addWidget(self.midi_section)

        # ---- 分栏三：跨平台 MIDI 专业音源 ----
        self.soundfont_section = QWidget()
        sf_col = QVBoxLayout(self.soundfont_section)
        sf_col.setContentsMargins(0, 0, 0, 0)
        sf_col.setSpacing(7)
        sf_col.addLayout(
            build_folio_header(
                "Ⅲ. MIDI 专业音源（SoundFont · 跨平台）",
                "替代 Windows 内置低质波表 · 供校谱试听台 SpessaSynth 实时渲染",
            )
        )
        for grp in SOUNDFONT_CARD_GROUPS:
            _register_group_card(grp, sf_col)
        cards_layout.addWidget(self.soundfont_section)

        cards_layout.addStretch()
        self.cards_scroll.setWidget(scroll_inner)
        outer.addWidget(self.cards_scroll, stretch=1)

    def _set_route_mode(self, route_mode: object) -> None:
        self._route_mode = str(route_mode)

    def _set_category_filter(self, category: object) -> None:
        self._category_filter = str(category)
        self.sep_section.setVisible(self._category_filter in ("all", "separation"))
        self.midi_section.setVisible(self._category_filter in ("all", "midi"))
        self.soundfont_section.setVisible(self._category_filter in ("all", "soundfont"))
        self.cards_scroll.sync_content_width()

    def _open_models_dir(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.models_dir)))

    def _copy_netdisk_link(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(NETDISK_URL)
        QMessageBox.information(self, "已复制", f"123 网盘地址已复制到剪贴板：\n{NETDISK_URL}")

    def is_downloading(self) -> bool:
        """返回后台是否正在下载模型。"""
        return self._is_busy

    def refresh_all_statuses(self) -> None:
        """重新扫描本地 models 目录并刷新全部卡片和批量下载按钮状态。"""
        statuses = get_all_model_statuses(self.models_dir, include_midi=True, include_soundfonts=True)
        busy = self.is_downloading()
        part_bytes_map: Dict[str, int] = {}
        missing_sep: List[ModelSpec] = []
        missing_midi_pack: List[ModelSpec] = []

        for mid, st in statuses.items():
            part_path = get_part_file_path(mid, self.models_dir)
            part_bytes_map[mid] = part_path.stat().st_size if part_path.is_file() else 0
            if not st.is_ready:
                if mid in SEPARATION_MODEL_ORDER:
                    missing_sep.append(st.spec)
                if mid in RECOMMENDED_MIDI_PACK:
                    missing_midi_pack.append(st.spec)

        for card in self._group_cards.values():
            card.refresh_from_statuses(
                statuses=statuses,
                part_bytes_map=part_bytes_map,
                active_model_id=self._active_model_id,
                any_downloading=busy,
            )

        if busy:
            self.btn_download_missing.setEnabled(False)
            self.btn_download_missing.set_running_visual(True, "正在获取缺失模型…")
            self.btn_download_midi_pack.setEnabled(False)
        else:
            self.btn_download_missing.set_running_visual(False)
            if not missing_sep:
                self.btn_download_missing.setText("✓ 分离模型已备齐 (3/3)")
                self.btn_download_missing.setEnabled(False)
            else:
                total_mb = sum(m.size_bytes for m in missing_sep) / (1024 * 1024)
                self.btn_download_missing.setText(
                    f"补齐分离模型（{len(missing_sep)} 项 · {total_mb:.1f} MB）"
                )
                self.btn_download_missing.setEnabled(True)

            if not missing_midi_pack:
                self.btn_download_midi_pack.setText("✓ 推荐转谱套件已备齐")
                self.btn_download_midi_pack.setEnabled(False)
            else:
                midi_mb = sum(m.size_bytes for m in missing_midi_pack) / (1024 * 1024)
                self.btn_download_midi_pack.setText(
                    f"补齐推荐转 MIDI 套件（{len(missing_midi_pack)} 项 · {midi_mb:.0f} MB）"
                )
                self.btn_download_midi_pack.setEnabled(True)

    def _on_download_single(self, model_id: str) -> None:
        self.start_download_queue([model_id], unlock_mode_id=None)

    def download_all_missing(self) -> None:
        """下载当前所有未就绪的 3 个核心分离模型。"""
        statuses = get_all_model_statuses(self.models_dir, include_midi=False)
        missing_ids = [mid for mid in SEPARATION_MODEL_ORDER if not statuses[mid].is_ready]
        if missing_ids:
            self.start_download_queue(missing_ids, unlock_mode_id=None)

    def download_recommended_midi_pack(self) -> None:
        """下载推荐轻量转 MIDI 套装（ADTOF + GAME Small + MuScriptor Small + Beat This）。"""
        statuses = get_all_model_statuses(self.models_dir, include_midi=True)
        missing_ids = [mid for mid in RECOMMENDED_MIDI_PACK if not statuses[mid].is_ready]
        if missing_ids:
            self.start_download_queue(missing_ids, unlock_mode_id=None)

    def start_download_queue(
        self,
        model_ids: List[str],
        unlock_mode_id: Optional[str] = None,
        *,
        silent_finish: bool = False,
    ) -> None:
        """启动后台线程按顺序断点下载指定模型列表。"""
        if self.is_downloading():
            if not silent_finish:
                QMessageBox.information(self, "下载进行中", "当前已有下载任务正在运行，请等待完成或先暂停。")
            return

        statuses = get_all_model_statuses(self.models_dir, include_midi=True, include_soundfonts=True)
        pending = [mid for mid in model_ids if not statuses[mid].is_ready and MODEL_SPECS[mid].model_format != "builtin_pt"]
        if not pending:
            self.refresh_all_statuses()
            if unlock_mode_id:
                self.mode_unlocked_requested.emit(unlock_mode_id)
            return

        self._pending_unlock_mode = unlock_mode_id
        self._silent_finish = bool(silent_finish)
        self._cancel_event.clear()
        self._active_model_id = pending[0]
        self._is_busy = True
        self.activity_changed.emit(True)

        self._thread = QThread(self)
        self._worker = _DownloadWorker(
            model_ids=pending,
            models_dir=self.models_dir,
            route_mode=self._route_mode,
            cancel_event=self._cancel_event,
        )
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress_changed.connect(self._on_progress_changed)
        self._worker.model_finished.connect(self._on_single_model_finished)
        self._worker.batch_finished.connect(self._on_batch_finished)
        self._worker.log_message.connect(self.log_message.emit)
        self._worker.batch_finished.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)

        self.refresh_all_statuses()
        self._thread.start()

    def _on_progress_changed(self, prog: DownloadProgress) -> None:
        if self._active_model_id != prog.model_id:
            self._active_model_id = prog.model_id
            self.refresh_all_statuses()
        card = self._cards.get(prog.model_id)
        if card is not None:
            card.apply_progress(prog)

    def _on_single_model_finished(self, model_id: str, success: bool, message: str) -> None:
        self.log_message.emit(
            f"[下载馆] {MODEL_SPECS[model_id].short_name}: {'完成' if success else message}"
        )
        self.refresh_all_statuses()
        self.models_changed.emit()

    def _on_batch_finished(self, all_ok: bool, summary: str) -> None:
        self._active_model_id = None
        self._is_busy = False
        self.activity_changed.emit(False)
        unlock_mode = self._pending_unlock_mode
        silent_finish = self._silent_finish
        self._pending_unlock_mode = None
        self._silent_finish = False

        self.refresh_all_statuses()
        self.models_changed.emit()

        if all_ok:
            if unlock_mode:
                self.mode_unlocked_requested.emit(unlock_mode)
            elif not silent_finish:
                QMessageBox.information(self, "下载完成", summary)
        else:
            if "暂停" in summary or "取消" in summary:
                QMessageBox.information(self, "已暂停下载", summary)
            else:
                QMessageBox.warning(
                    self,
                    "模型下载未完全成功",
                    f"{summary}\n\n提示：国内用户可尝试切换“国内镜像”或通过页面上方的 123 网盘下载并拖入导入；"
                    "海外/全局代理用户可切换“海外官方”。",
                )

    def _cleanup_thread(self) -> None:
        self._is_busy = False
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None
        self._active_model_id = None
        self.refresh_all_statuses()

    def cancel_download(self) -> None:
        """优雅取消当前下载任务并保留断点缓存。"""
        if self.is_downloading():
            self._cancel_event.set()
            self.log_message.emit("[下载馆] 正在暂停下载并保存 .part 断点缓存...")

    def _browse_and_import(self, target_model_id: Optional[str]) -> None:
        title = (
            f"选择 {MODEL_SPECS[target_model_id].short_name} ({MODEL_SPECS[target_model_id].filename})"
            if target_model_id
            else "选择从网盘下载的模型文件（.ckpt / .onnx / .safetensors / .zip）"
        )
        files, _ = QFileDialog.getOpenFileNames(
            self,
            title,
            str(self.models_dir),
            "模型权重与音源 (*.ckpt *.onnx *.safetensors *.pt *.zip *.sf3 *.sf2 *.dls);;所有文件 (*.*)",
        )
        if not files:
            return
        self._import_paths([Path(f) for f in files], target_model_id=target_model_id)

    def _import_dropped_files(self, paths: List[Path]) -> None:
        self._import_paths(paths, target_model_id=None)

    def _import_paths(self, paths: List[Path], target_model_id: Optional[str]) -> None:
        if self.is_downloading():
            QMessageBox.warning(self, "正在下载", "请先等待或暂停当前下载后再导入模型文件。")
            return

        imported_names: List[str] = []
        errors: List[str] = []

        for path in paths:
            try:
                spec, dest = import_local_model_file(
                    path,
                    self.models_dir,
                    target_model_id=target_model_id if len(paths) == 1 else None,
                )
                imported_names.append(f"{spec.short_name} ({dest.name})")
                self.log_message.emit(f"[模型导入] 已校验并导入：{spec.short_name} -> {dest}")
            except ValueError:
                if path.suffix.lower() in (".sf3", ".sf2", ".dls"):
                    try:
                        dest = import_custom_soundfont_file(path, self.models_dir)
                        imported_names.append(f"自定义音源 ({dest.name})")
                        self.log_message.emit(f"[音源导入] 已导入自定义 SoundFont：{dest}")
                        continue
                    except Exception as sf_exc:
                        errors.append(f"{path.name}: {sf_exc}")
                        continue
                errors.append(f"{path.name}: 无法识别该模型或音源文件，请检查文件名与完整性。")
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")

        self.refresh_all_statuses()
        self.models_changed.emit()

        if imported_names and not errors:
            QMessageBox.information(
                self,
                "导入成功",
                "已通过完整性校验并启用以下模型：\n• " + "\n• ".join(imported_names),
            )
        elif errors:
            detail = "\n\n".join(errors)
            prefix = f"成功导入：{', '.join(imported_names)}\n\n" if imported_names else ""
            QMessageBox.warning(self, "部分文件未能导入", f"{prefix}{detail}")

    def shutdown(self) -> None:
        """关闭窗口前清理后台下载线程。"""
        if self._thread is not None and self._thread.isRunning():
            self._cancel_event.set()
            self._thread.quit()
            self._thread.wait(3000)
