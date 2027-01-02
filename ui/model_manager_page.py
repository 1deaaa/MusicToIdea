"""模型与下载馆页面：音频分离/转 MIDI 分栏、同模型多尺寸卡内切换与网盘断点导入。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from PySide6.QtCore import QEasingCurve, QObject, QRectF, QSize, QThread, QUrl, QVariantAnimation, Qt, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QGuiApplication,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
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
    delete_model_asset,
    download_model,
    get_part_file_path,
    rescan_and_mount_local_assets,
)
from core.model_catalog import (
    MIDI_CARD_GROUPS,
    MODEL_SPECS,
    NETDISK_URL,
    SEPARATION_CARD_GROUPS,
    SOUNDFONT_CARD_GROUPS,
    ModelCardGroup,
    ModelSpec,
    ModelStatus,
    get_all_model_statuses,
    resolve_effective_default_variant,
    save_preferred_variant,
    load_preferred_variants,
)
from core.model_tasks import available_task, missing_by_task, optional_upgrades, task_license_warnings
from ui.model_task_list import TaskList
from ui.icons import SvgIconLabel, svg_icon
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import (
    AdaptiveCardGridLayout,
    EngravedInkButton,
    FlowLayout,
    SlidingSegmentedControl,
    SmoothProgressBar,
    VerticalScrollArea,
    _lerp_color,
    build_folio_header,
    repolish,
)




def _format_eta(seconds: Optional[float]) -> str:
    """将剩余秒数格式化为简洁中文时间文本。"""
    if seconds is None or seconds < 0:
        return "计算中"
    sec = int(round(seconds))
    if sec < 60:
        return f"剩余 {sec}s"
    mins, rem = divmod(sec, 60)
    return f"剩余 {mins}m{rem:02d}s"


class _ModelDownloadWorker(QObject):
    """在独立后台线程执行单个模型的断点下载任务，支持多模型并发与单独暂停。"""

    progress_changed = Signal(object)  # DownloadProgress
    finished = Signal(str, bool, bool, str)  # (model_id, success, cancelled, message)
    log_message = Signal(str)

    def __init__(
        self,
        model_id: str,
        models_dir: Path,
        route_mode: str,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.models_dir = models_dir
        self.route_mode = route_mode
        self.cancel_event = cancel_event

    def run(self) -> None:
        if self.cancel_event.is_set():
            self.finished.emit(self.model_id, False, True, "下载已暂停（断点进度已保存，可随时继续）")
            return
        try:
            download_model(
                model_id=self.model_id,
                models_dir=self.models_dir,
                route_mode=self.route_mode,
                progress_cb=lambda prog: self.progress_changed.emit(prog),
                log_cb=lambda msg: self.log_message.emit(msg),
                cancel_event=self.cancel_event,
            )
            self.finished.emit(self.model_id, True, False, "下载并校验完成")
        except DownloadCancelledError as exc:
            self.finished.emit(self.model_id, False, True, str(exc))
        except Exception as exc:
            self.finished.emit(self.model_id, False, False, str(exc))


@dataclass
class _ActiveDownload:
    """单个正在运行的并发下载任务句柄。"""

    model_id: str
    worker: _ModelDownloadWorker
    thread: QThread
    cancel_event: threading.Event
    cancelling: bool = False
    progress: Optional[DownloadProgress] = None


@dataclass
class _DownloadBatch:
    """用于跟踪一次下载请求（如按用途下载或解锁模式）的完成聚合状态。"""

    remaining_ids: Set[str]
    failed_notes: List[str] = field(default_factory=list)
    cancelled: bool = False
    unlock_mode_id: Optional[str] = None
    silent_finish: bool = False


class ModelCardWidget(QFrame):
    """单个开源模型族卡片：支持多规格切换、设为工作默认、右侧紧凑操作与按尺寸删除。"""

    download_clicked = Signal(str)
    cancel_clicked = Signal(str)
    set_default_clicked = Signal(str, str)  # (group_id, model_id)
    delete_clicked = Signal(str)  # model_id

    def __init__(self, group: ModelCardGroup, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.group = group
        self._active_model_id: str = group.default_variant_id or group.variant_ids[0]
        self.spec: ModelSpec = MODEL_SPECS[self._active_model_id]
        self._is_downloading = False
        self._action_mode: str = "download"  # "download" | "cancel" | "set_default" | "hidden"
        self._user_picked_variant = False
        self._hover_t = 0.0
        self._last_statuses: Dict[str, ModelStatus] = {}
        self._last_part_bytes: Dict[str, int] = {}
        self._last_downloading_ids: Set[str] = set()
        self._last_cancelling_ids: Set[str] = set()
        self._last_default_variant_id: Optional[str] = None
        self._progress_by_variant: Dict[str, DownloadProgress] = {}

        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(180)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_step)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 9, 14, 9)
        self._layout.setSpacing(5)

        # 第一行：左侧流式标题与铭牌（宽卡同行、窄卡自动折到标题下方） + 右上角就绪状态章
        top = QHBoxLayout()
        top.setSpacing(8)
        top.setAlignment(Qt.AlignmentFlag.AlignTop)

        header_wrap = QWidget()
        header_flow = FlowLayout(header_wrap, margin=0, h_spacing=8, v_spacing=4)

        self.title_label = QLabel(group.title)
        self.title_label.setFont(resolve_serif_font(10.3, title=True, bold=True))
        self.title_label.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        header_flow.addWidget(self.title_label)

        self.metric_pill = QLabel("")
        self.metric_pill.setObjectName("BadgeInfo")
        self.metric_pill.setFont(resolve_serif_font(8.4, bold=True))
        header_flow.addWidget(self.metric_pill)

        self.license_pill = QLabel("")
        header_flow.addWidget(self.license_pill)

        self.installed_variants_pill = QLabel("")
        self.installed_variants_pill.setObjectName("BadgeReady")
        self.installed_variants_pill.setFont(resolve_serif_font(8.2))
        self.installed_variants_pill.setVisible(False)
        header_flow.addWidget(self.installed_variants_pill)

        top.addWidget(header_wrap, stretch=1)

        self.status_pill = SvgIconLabel("检测中...")
        self.status_pill.setObjectName("BadgeMuted")
        self.status_pill.setFont(resolve_serif_font(8.5, bold=True))
        top.addWidget(self.status_pill, alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self._layout.addLayout(top)

        # 可选多尺寸切换尺（同一模型的 Small / Medium / Large 合并为单卡片内切换）
        self.variant_selector: Optional[SlidingSegmentedControl] = None
        if len(group.variant_ids) > 1:
            var_row = QHBoxLayout()
            var_row.setSpacing(8)
            var_lbl = QLabel("选择版本")
            var_lbl.setObjectName("ParamLabel")
            var_lbl.setFont(resolve_serif_font(8.9, title=True, bold=True))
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

        # 第二行：左侧用途说明 + 右侧紧凑操作区；长文件名提示跨全宽置于下方避免挤占按钮空间
        body_row = QHBoxLayout()
        body_row.setSpacing(10)
        body_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.role_label = QLabel("")
        self.role_label.setFont(resolve_serif_font(8.9))
        self.role_label.setStyleSheet(f"color: {PALETTE['ink_body']};")
        self.role_label.setWordWrap(True)
        body_row.addWidget(self.role_label, stretch=1)

        # 右侧紧凑操作栏（下载 / 设为工作默认 / 删除当前尺寸）
        actions_row = QHBoxLayout()
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(6)
        actions_row.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.action_btn = EngravedInkButton("下载", hero=False, compact=True)
        self.action_btn.clicked.connect(self._on_action_clicked)
        actions_row.addWidget(self.action_btn)

        self.delete_btn = QPushButton("删除")
        self.delete_btn.setObjectName("SecondaryButton")
        self.delete_btn.setFont(resolve_serif_font(8.6, bold=True))
        self.delete_btn.setFixedHeight(30)
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.setVisible(False)
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        actions_row.addWidget(self.delete_btn)

        body_row.addLayout(actions_row)
        self._layout.addLayout(body_row)

        # 模型文件名细则（跨卡片全宽，支持鼠标划选复制，明确告知放入 models/ 目录且勿改名）
        self.meta_label = QLabel("")
        self.meta_label.setObjectName("MutedHint")
        self.meta_label.setFont(resolve_serif_font(8.4))
        self.meta_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.meta_label.setWordWrap(True)
        self._layout.addWidget(self.meta_label)

        # 下载进度区（仅下载中展开）
        self.progress_wrap = QWidget()
        p_layout = QVBoxLayout(self.progress_wrap)
        p_layout.setContentsMargins(0, 2, 0, 0)
        p_layout.setSpacing(3)

        self.progress_bar = SmoothProgressBar()
        self.progress_text = QLabel("")
        self.progress_text.setObjectName("MutedHint")
        self.progress_text.setFont(resolve_serif_font(8.6))

        p_layout.addWidget(self.progress_bar)
        p_layout.addWidget(self.progress_text)
        self.progress_wrap.setVisible(False)
        self._layout.addWidget(self.progress_wrap)
        self._layout.addStretch(1)

        self._sync_spec_texts()

    def active_model_id(self) -> str:
        """返回卡片当前选中的规格模型 ID。"""
        return self._active_model_id

    @staticmethod
    def _variant_short_tag(model_id: str) -> str:
        spec = MODEL_SPECS[model_id]
        tokens = spec.short_name.split()
        if spec.category == "soundfont":
            return tokens[0]
        return tokens[-1] if tokens else spec.short_name

    def select_variant(self, model_id: str) -> None:
        """以编程方式切换卡片当前激活的尺寸变体。"""
        if model_id not in self.group.variant_ids:
            return
        self._user_picked_variant = True
        self._active_model_id = model_id
        self.spec = MODEL_SPECS[model_id]
        if self.variant_selector is not None:
            self.variant_selector.set_current_value(model_id, emit=False, animate=False)
        self._sync_spec_texts()
        if self._last_statuses:
            self.refresh_from_statuses(
                statuses=self._last_statuses,
                part_bytes_map=self._last_part_bytes,
                downloading_ids=self._last_downloading_ids,
                cancelling_ids=self._last_cancelling_ids,
                default_variant_id=self._last_default_variant_id,
            )
        cached_prog = self._progress_by_variant.get(model_id)
        if cached_prog is not None and model_id in self._last_downloading_ids:
            self._render_progress(cached_prog)

    def _on_variant_changed(self, variant_id: object) -> None:
        self._user_picked_variant = True
        self._active_model_id = str(variant_id)
        self.spec = MODEL_SPECS[self._active_model_id]
        self._sync_spec_texts()
        if self._last_statuses:
            self.refresh_from_statuses(
                statuses=self._last_statuses,
                part_bytes_map=self._last_part_bytes,
                downloading_ids=self._last_downloading_ids,
                cancelling_ids=self._last_cancelling_ids,
                default_variant_id=self._last_default_variant_id,
            )
        cached_prog = self._progress_by_variant.get(self._active_model_id)
        if cached_prog is not None and self._active_model_id in self._last_downloading_ids:
            self._render_progress(cached_prog)

    def _sync_spec_texts(self) -> None:
        spec = self.spec
        self.metric_pill.setText(spec.metrics_badge)

        if spec.license_unconfirmed:
            self.license_pill.setText("权重许可待确认")
            self.license_pill.setObjectName("BadgeNonCommercial")
        elif spec.is_non_commercial:
            self.license_pill.setText(f"{spec.license_id} · 非商用")
            self.license_pill.setObjectName("BadgeNonCommercial")
        else:
            self.license_pill.setText(f"协议：{spec.license_id}")
            self.license_pill.setObjectName("BadgeMuted")
        self.license_pill.setFont(resolve_serif_font(8.4, bold=spec.is_non_commercial))
        self.license_pill.setToolTip(spec.license_notice or f"开源协议：{spec.license_id}")
        repolish(self.license_pill)

        cfg_note = f"\n配套配置：{spec.yaml_filename}" if spec.requires_yaml else ""
        tech_tip = (
            f"原始文件名：{spec.filename} ({spec.size_mb_text}){cfg_note}\n"
            f"定位：{spec.track_role or spec.metrics_badge}\n"
            f"上游来源：{spec.upstream_repo}\n"
            f"{spec.license_notice or f'开源协议：{spec.license_id}'}"
        )
        self.role_label.setText(
            spec.usage_hint if self.group.group_id == "leap_xe" and spec.model_id == "subroformer_base"
            else spec.role_summary
        )
        self.role_label.setToolTip(tech_tip)
        if spec.model_format == "builtin_pt":
            self.meta_label.setText(f"文件名：{spec.filename}（{spec.size_mb_text} · 已随程序内置，无需额外下载）")
        else:
            self.meta_label.setText(
                f"文件名：{spec.filename}（{spec.size_mb_text} · 自行下载放入 models/ 目录即可，请勿改名）"
            )
        self.meta_label.setToolTip(tech_tip)

    def _on_hover_step(self, val: float) -> None:
        self._hover_t = float(val)
        shift = round(2.0 * self._hover_t)
        self._layout.setContentsMargins(16 + shift, 9, 14, 9)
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
        if self._action_mode == "cancel" or self._is_downloading:
            self.cancel_clicked.emit(self._active_model_id)
        elif self._action_mode == "reset":
            self.set_default_clicked.emit(self.group.group_id, "")
        elif self._action_mode == "set_default":
            self.set_default_clicked.emit(self.group.group_id, self._active_model_id)
        elif self._action_mode == "download":
            self.download_clicked.emit(self._active_model_id)

    def _on_delete_clicked(self) -> None:
        self.delete_clicked.emit(self._active_model_id)

    def refresh_from_statuses(
        self,
        *,
        statuses: Dict[str, ModelStatus],
        part_bytes_map: Dict[str, int],
        active_model_id: Optional[str] = None,
        any_downloading: bool = False,
        default_variant_id: Optional[str] = None,
        downloading_ids: Optional[Set[str]] = None,
        cancelling_ids: Optional[Set[str]] = None,
    ) -> None:
        """根据当前选中变体刷新状态印章、已装与默认摘要、以及右侧操作按钮。"""
        del any_downloading
        dl_ids: Set[str] = set(downloading_ids) if downloading_ids is not None else (
            {active_model_id} if active_model_id else set()
        )
        cl_ids: Set[str] = set(cancelling_ids) if cancelling_ids is not None else set()

        self._last_statuses = statuses
        self._last_part_bytes = part_bytes_map
        self._last_downloading_ids = dl_ids
        self._last_cancelling_ids = cl_ids
        self._last_default_variant_id = default_variant_id
        for vid in list(self._progress_by_variant):
            if vid not in dl_ids:
                self._progress_by_variant.pop(vid, None)

        # 首次加载时自动对齐到当前工作默认已装尺寸，避免覆盖用户正在浏览或切换的变体
        if (
            not self._user_picked_variant
            and default_variant_id in self.group.variant_ids
            and default_variant_id != self._active_model_id
        ):
            self._active_model_id = default_variant_id
            self.spec = MODEL_SPECS[default_variant_id]
            if self.variant_selector is not None:
                self.variant_selector.set_current_value(default_variant_id, emit=False, animate=False)
            self._sync_spec_texts()

        if len(self.group.variant_ids) > 1:
            ready_names = [
                self._variant_short_tag(vid)
                for vid in self.group.variant_ids
                if statuses[vid].is_ready
            ]
            other_dl_names = [
                self._variant_short_tag(vid)
                for vid in self.group.variant_ids
                if vid in dl_ids and vid != self._active_model_id
            ]
            parts: List[str] = []
            if ready_names:
                default_tag = (
                    self._variant_short_tag(default_variant_id)
                    if default_variant_id in self.group.variant_ids
                    else None
                )
                if default_tag and len(ready_names) > 1:
                    parts.append(f"已装：{' / '.join(ready_names)} · 默认：{default_tag}")
                elif default_tag:
                    parts.append(f"已装：{default_tag}（默认）")
                else:
                    parts.append(f"自动选择 · 已装 {' / '.join(ready_names)}")
            if other_dl_names:
                parts.append(f"下载中：{' / '.join(other_dl_names)}")
            if parts:
                self.installed_variants_pill.setText(" · ".join(parts))
                self.installed_variants_pill.setVisible(True)
            else:
                self.installed_variants_pill.setVisible(False)

        st = statuses[self._active_model_id]
        part_bytes = part_bytes_map.get(self._active_model_id, 0)
        is_default = (
            len(self.group.variant_ids) > 1
            and default_variant_id is not None
            and self._active_model_id == default_variant_id
        )
        self.refresh_status(
            is_ready=st.is_ready,
            reason=st.reason,
            part_bytes=part_bytes,
            is_downloading=self._active_model_id in dl_ids,
            is_cancelling=self._active_model_id in cl_ids,
            is_default=is_default,
        )

    def refresh_status(
        self,
        *,
        is_ready: bool,
        reason: str,
        part_bytes: int,
        active_model_id: Optional[str] = None,
        any_downloading: bool = False,
        is_downloading: Optional[bool] = None,
        is_cancelling: bool = False,
        is_default: bool = False,
    ) -> None:
        """同步本地权重状态、工作默认状态、断点缓存与右侧操作按钮（不禁用其他模型下载）。"""
        del any_downloading
        self._is_downloading = (
            is_downloading if is_downloading is not None else (active_model_id == self._active_model_id)
        )
        is_builtin = self.spec.model_format == "builtin_pt"
        is_multi = len(self.group.variant_ids) > 1

        if self._is_downloading:
            self._action_mode = "cancel"
            self.status_pill.set_leading_icon(None)
            self.status_pill.setText("正在暂停" if is_cancelling else "下载中")
            self.status_pill.setObjectName("BadgeInfo")
            self.progress_wrap.setVisible(True)
            self.action_btn.setVisible(True)
            self.action_btn.setEnabled(not is_cancelling)
            self.action_btn.set_running_visual(not is_cancelling, "正在暂停…" if is_cancelling else "暂停下载")
            self.delete_btn.setVisible(False)
            cached_prog = self._progress_by_variant.get(self._active_model_id)
            if cached_prog is not None:
                self._render_progress(cached_prog)
        elif is_ready:
            self.progress_wrap.setVisible(False)
            self.progress_bar.setAnimatedPercent(100, immediate=True)
            self.action_btn.set_running_visual(False)
            if is_builtin:
                self._action_mode = "hidden"
                self.status_pill.set_leading_icon("check", PALETTE["ink_body"], size=11, gap=4)
                self.status_pill.setText("内置就绪")
                self.status_pill.setObjectName("BadgeReady")
                self.action_btn.setVisible(False)
                self.delete_btn.setVisible(False)
            else:
                if is_multi and is_default:
                    self._action_mode = "hidden"
                    self.status_pill.set_leading_icon("check", PALETTE["ink_deep"], size=11, gap=4)
                    self.status_pill.setText("当前默认")
                    self.status_pill.setObjectName("BadgeInfo")
                    self.action_btn.setVisible(False)
                    if self.group.group_id == "leap_xe":
                        self._action_mode = "reset"
                        self.action_btn.setText("恢复自动选择")
                        self.action_btn.setToolTip("分离优先用 SubRoformer，转谱优先用已下载的 Leap Xe。")
                        self.action_btn.setVisible(True)
                        self.action_btn.setEnabled(True)
                elif is_multi:
                    self._action_mode = "set_default"
                    self.status_pill.set_leading_icon("check", PALETTE["ink_body"], size=11, gap=4)
                    self.status_pill.setText("已就绪")
                    self.status_pill.setObjectName("BadgeReady")
                    self.action_btn.setText("设为默认")
                    self.action_btn.setToolTip(f"将 {self.spec.short_name} 设为本组件的工作默认版本")
                    self.action_btn.setVisible(True)
                    self.action_btn.setEnabled(True)
                else:
                    self._action_mode = "hidden"
                    self.status_pill.set_leading_icon("check", PALETTE["ink_body"], size=11, gap=4)
                    self.status_pill.setText("已就绪")
                    self.status_pill.setObjectName("BadgeReady")
                    self.action_btn.setVisible(False)

                self.delete_btn.setText("删除")
                self.delete_btn.setToolTip(f"删除本机 {self.spec.short_name} 权重文件以释放空间")
                self.delete_btn.setVisible(True)
                self.delete_btn.setEnabled(True)
        else:
            self.status_pill.set_leading_icon(None)
            self.progress_wrap.setVisible(False)
            self.action_btn.set_running_visual(False)
            if is_builtin:
                self._action_mode = "hidden"
                self.status_pill.setText("未检测到内置权重")
                self.status_pill.setObjectName("BadgeMissing")
                self.action_btn.setText("需安装 transkun 包")
                self.action_btn.setVisible(True)
                self.action_btn.setEnabled(False)
                self.delete_btn.setVisible(False)
            elif part_bytes > 0:
                self._action_mode = "download"
                mb = part_bytes / (1024 * 1024)
                self.status_pill.setText(f"已缓存 {mb:.1f} MB")
                self.status_pill.setObjectName("BadgeInfo")
                self.action_btn.setText(f"继续下载 ({self.spec.size_mb_text})")
                self.action_btn.setToolTip("从上次中断的位置继续下载")
                self.action_btn.setVisible(True)
                self.action_btn.setEnabled(True)
                self.delete_btn.setText("清缓存")
                self.delete_btn.setToolTip(f"清除 {self.spec.short_name} 未下载完成的缓存文件")
                self.delete_btn.setVisible(True)
                self.delete_btn.setEnabled(True)
            else:
                self._action_mode = "download"
                self.status_pill.setText(reason if "缺少配置文件" in reason else "尚未获取")
                self.status_pill.setObjectName("BadgeMissing")
                self.action_btn.setText(f"下载 ({self.spec.size_mb_text})")
                self.action_btn.setToolTip(f"下载 {self.spec.short_name} ({self.spec.size_mb_text})")
                self.action_btn.setVisible(True)
                self.action_btn.setEnabled(True)
                self.delete_btn.setVisible(False)

        repolish(self.status_pill)

    def _render_progress(self, prog: DownloadProgress) -> None:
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

    def apply_progress(self, prog: DownloadProgress) -> None:
        """更新卡片内对应变体的实时下载进度与速率提示，不强制跳回其他变体。"""
        if prog.model_id not in self.group.variant_ids:
            return
        self._progress_by_variant[prog.model_id] = prog
        if prog.model_id == self._active_model_id:
            self._render_progress(prog)


class ModelManagerPage(QWidget):
    """模型与下载馆主页面（古典乐谱纸版 · 精简顶部区 + 变体合并藏书卡）。"""

    models_changed = Signal()
    task_selected = Signal(str)
    mode_unlocked_requested = Signal(str)
    log_message = Signal(str)
    activity_changed = Signal(bool)

    def __init__(
        self, models_dir: Path, parent: Optional[QWidget] = None, *,
        vram_gb: Optional[float] = None, recommended_variant: str = "medium",
    ) -> None:
        super().__init__(parent)
        self.models_dir = models_dir
        self._route_mode = ROUTE_AUTO
        self._category_filter = "tasks"
        self._vram_gb = vram_gb
        self._recommended_variant = recommended_variant
        self._variant = "auto"
        self._plans: Dict[str, List[ModelSpec]] = {}
        self._active_tasks: Dict[str, _ActiveDownload] = {}
        self._retiring_threads: List[tuple[QThread, _ModelDownloadWorker]] = []
        self._batches: List[_DownloadBatch] = []
        self._was_busy = False
        self._group_cards: Dict[str, ModelCardWidget] = {}
        self._cards: Dict[str, ModelCardWidget] = {}

        self._build_ui()
        self.refresh_all_statuses()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 10, 18, 10)
        outer.setSpacing(8)

        intro = QHBoxLayout()
        self.category_selector = SlidingSegmentedControl(
            [("tasks", "按用途下载"), ("all", "全部模型")],
            initial_value="tasks", compact=True,
        )
        self.category_selector.selection_changed.connect(self._set_category_filter)
        intro.addWidget(self.category_selector)
        self.plan_hint = QLabel("只下载你要用的功能，已有组件会自动共用。")
        self.plan_hint.setWordWrap(True)
        self.plan_hint.setObjectName("MutedHint")
        intro.addWidget(self.plan_hint, 1)
        btn_open_nd = QPushButton("前往网盘下载（中国大陆）")
        btn_open_nd.setObjectName("SecondaryButton")
        btn_open_nd.setToolTip("使用默认浏览器打开网盘。下载后请在「全部模型」中刷新装载。")
        btn_open_nd.clicked.connect(self._open_netdisk)
        intro.addWidget(btn_open_nd)
        outer.addLayout(intro)

        self.queue_panel = QFrame()
        self.queue_panel.setObjectName("SectionCard")
        queue_row = QHBoxLayout(self.queue_panel)
        self.queue_label = QLabel()
        self.queue_label.setWordWrap(True)
        queue_row.addWidget(self.queue_label, 1)
        self.queue_bar = SmoothProgressBar()
        queue_row.addWidget(self.queue_bar, 1)
        self.queue_pause = QPushButton("暂停下载")
        self.queue_pause.setObjectName("SecondaryButton")
        self.queue_pause.clicked.connect(lambda _checked=False: self.cancel_download())
        queue_row.addWidget(self.queue_pause)
        self.queue_panel.hide()
        outer.addWidget(self.queue_panel)

        # 高级页保留分栏、线路、断点及手动装载。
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

        self.advanced_filter = SlidingSegmentedControl(
            [("all", "全部"), ("separation", "分轨引擎"), ("midi", "扒谱引擎"), ("soundfont", "MIDI 音源")],
            initial_value="all", compact=True,
        )
        self.advanced_filter.selection_changed.connect(self._set_category_filter)
        rc_flow.addWidget(self.advanced_filter)

        btn_open_dir = QPushButton("打开 models 目录")
        btn_open_dir.setObjectName("SecondaryButton")
        btn_open_dir.clicked.connect(self._open_models_dir)
        rc_flow.addWidget(btn_open_dir)

        rc_outer.addWidget(rc_flow_wrap)
        self.route_card = route_card

        # 简洁自行下载提示 + 一键刷新装载条（不再做繁琐手动导入流程）
        manual_card = QFrame()
        manual_card.setObjectName("SectionCard")
        manual_card.setStyleSheet(
            "QFrame#SectionCard { background-color: #F4EFE4; border: 1px solid #C6BCA6; border-radius: 2px; }"
        )
        nd_layout = QHBoxLayout(manual_card)
        nd_layout.setContentsMargins(13, 8, 13, 8)
        nd_layout.setSpacing(8)

        nd_text = QLabel(
            "<b>网盘下载：</b>对照下方卡片选择文件，保留原文件名，"
            "放入 <code>models</code> 目录后点击<b>「刷新装载」</b>。"
        )
        nd_text.setObjectName("MutedHint")
        nd_text.setFont(resolve_serif_font(8.8))
        nd_text.setWordWrap(True)
        nd_text.setToolTip(f"网盘下载地址：{NETDISK_URL}")
        nd_layout.addWidget(nd_text, stretch=1)

        btn_copy_nd = QPushButton("复制网盘链接")
        btn_copy_nd.setObjectName("SecondaryButton")
        btn_copy_nd.clicked.connect(self._copy_netdisk_link)
        nd_layout.addWidget(btn_copy_nd)

        self.btn_refresh_mount = EngravedInkButton("刷新装载", hero=False)
        self.btn_refresh_mount.setIcon(svg_icon("refresh", PALETTE["seal_ink_fg"], size=13))
        self.btn_refresh_mount.setIconSize(QSize(13, 13))
        self.btn_refresh_mount.setToolTip("自动扫描 models 目录中自行放入的模型与音源并完成装载")
        self.btn_refresh_mount.clicked.connect(self.rescan_local_assets)
        nd_layout.addWidget(self.btn_refresh_mount)

        self.manual_card = manual_card

        # 两种视图共用滚动区，手动导入提示也随页面滚动。
        self.cards_scroll = VerticalScrollArea()
        self.cards_scroll.setWidgetResizable(True)
        self.cards_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cards_scroll.viewport().setAutoFillBackground(False)
        scroll_inner = QWidget()
        scroll_inner.setObjectName("ScrollContent")
        cards_layout = QVBoxLayout(scroll_inner)
        cards_layout.setContentsMargins(0, 0, 8, 4)
        cards_layout.setSpacing(10)
        self.tasks = TaskList()
        self.tasks.requested.connect(self._download_task)
        self.tasks.upgrade_requested.connect(self._download_upgrade)
        cards_layout.addWidget(self.tasks)
        cards_layout.addWidget(route_card)
        cards_layout.addWidget(manual_card)

        def _register_group_card(group: ModelCardGroup, grid_layout: AdaptiveCardGridLayout) -> None:
            card = ModelCardWidget(group)
            card.download_clicked.connect(self._on_download_single)
            card.cancel_clicked.connect(self.cancel_download)
            card.set_default_clicked.connect(self._on_set_default_variant)
            card.delete_clicked.connect(self._on_delete_single)
            self._group_cards[group.group_id] = card
            for vid in group.variant_ids:
                self._cards[vid] = card
            grid_layout.addWidget(card)

        def _build_card_grid(groups: tuple[ModelCardGroup, ...], parent_layout: QVBoxLayout) -> None:
            grid_host = QWidget()
            grid_layout = AdaptiveCardGridLayout(
                grid_host,
                max_columns=2,
                min_card_width=640,
                h_spacing=10,
                v_spacing=8,
            )
            for grp in groups:
                _register_group_card(grp, grid_layout)
            parent_layout.addWidget(grid_host)

        # ---- 分栏一：音频分离模型 ----
        self.sep_section = QWidget()
        sep_col = QVBoxLayout(self.sep_section)
        sep_col.setContentsMargins(0, 0, 0, 0)
        sep_col.setSpacing(7)
        sep_col.addLayout(
            build_folio_header("音频分离模型", "人声伴奏 · 6 轨全乐器 · 主唱和声 · 弓弦与管乐细拆")
        )
        _build_card_grid(SEPARATION_CARD_GROUPS, sep_col)
        cards_layout.addWidget(self.sep_section)

        # ---- 分栏二：转 MIDI 乐谱模型 ----
        self.midi_section = QWidget()
        midi_col = QVBoxLayout(self.midi_section)
        midi_col.setContentsMargins(0, 0, 0, 0)
        midi_col.setSpacing(7)
        midi_col.addLayout(
            build_folio_header(
                "转 MIDI 乐谱模型",
                "钢琴 / 鼓 / 人声专精 · 吉他贝斯与多乐器 · 多尺寸可设工作默认",
            )
        )
        _build_card_grid(MIDI_CARD_GROUPS, midi_col)
        cards_layout.addWidget(self.midi_section)

        # ---- 分栏三：跨平台 MIDI 专业音源 ----
        self.soundfont_section = QWidget()
        sf_col = QVBoxLayout(self.soundfont_section)
        sf_col.setContentsMargins(0, 0, 0, 0)
        sf_col.setSpacing(7)
        sf_col.addLayout(
            build_folio_header(
                "MIDI 专业音源",
                "替代系统基础音色 · 供编曲台实时渲染试听",
            )
        )
        _build_card_grid(SOUNDFONT_CARD_GROUPS, sf_col)
        cards_layout.addWidget(self.soundfont_section)

        cards_layout.addStretch()
        self.cards_scroll.setWidget(scroll_inner)
        outer.addWidget(self.cards_scroll, stretch=1)
        self._set_category_filter("tasks")

    def _set_route_mode(self, route_mode: object) -> None:
        self._route_mode = str(route_mode)

    def _set_category_filter(self, category: object) -> None:
        self._category_filter = str(category)
        simple = self._category_filter == "tasks"
        self.category_selector.set_current_value("tasks" if simple else "all", emit=False, animate=False)
        if not simple:
            self.advanced_filter.set_current_value(self._category_filter, emit=False, animate=False)
        self.tasks.setVisible(simple)
        self.route_card.setVisible(not simple)
        self.manual_card.setVisible(not simple)
        self.plan_hint.setText(
            "按需选择，已有组件会自动共用，无需全部下载。" if simple else
            "可以更换下载线路、切换型号或清理文件。同类模型通常只需一个。"
        )
        self.cards_scroll.verticalScrollBar().setValue(0)
        self.sep_section.setVisible(self._category_filter in ("all", "separation"))
        self.midi_section.setVisible(self._category_filter in ("all", "midi"))
        self.soundfont_section.setVisible(self._category_filter in ("all", "soundfont"))
        self.cards_scroll.sync_content_width()

    def _open_models_dir(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.models_dir)))

    def _open_netdisk(self) -> None:
        if not QDesktopServices.openUrl(QUrl(NETDISK_URL)):
            QMessageBox.warning(
                self, "无法打开默认浏览器",
                f"请复制以下链接并在浏览器中打开：\n{NETDISK_URL}",
            )

    def _copy_netdisk_link(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(NETDISK_URL)
        QMessageBox.information(self, "已复制", f"网盘地址已复制到剪贴板：\n{NETDISK_URL}")

    def is_downloading(self) -> bool:
        """返回后台是否仍有正在进行的模型下载任务。"""
        return bool(self._active_tasks)

    def active_download_ids(self) -> Set[str]:
        """返回当前正在下载的模型 ID 集合。"""
        return set(self._active_tasks.keys())

    def _sync_activity_state(self) -> None:
        busy = self.is_downloading()
        if busy != self._was_busy:
            self._was_busy = busy
            self.activity_changed.emit(busy)

    def _update_summary_bar(self) -> None:
        tasks = list(self._active_tasks.values())
        if not tasks:
            self.queue_panel.setVisible(False)
            return
        self.queue_panel.setVisible(True)
        all_cancelling = all(t.cancelling for t in tasks)
        if len(tasks) == 1:
            task = tasks[0]
            spec = MODEL_SPECS[task.model_id]
            prog = task.progress
            if prog is not None:
                pct = min(100.0, 100.0 * prog.downloaded_bytes / max(prog.total_bytes, 1))
                self.queue_label.setText(
                    f"正在下载：{spec.short_name} · {prog.stage_text} {pct:.0f}% · {prog.speed_bps / 1024**2:.1f} MB/s"
                )
                self.queue_bar.setAnimatedPercent(pct)
                self.queue_label.setToolTip(prog.filename)
            else:
                self.queue_label.setText(f"正在准备下载：{spec.short_name}")
                self.queue_bar.setAnimatedPercent(0)
                self.queue_label.setToolTip(spec.filename)
            self.queue_pause.setText("正在暂停…" if all_cancelling else "暂停下载")
        else:
            total_dl = 0
            total_all = 0
            total_speed = 0.0
            tips: List[str] = []
            for task in tasks:
                spec = MODEL_SPECS[task.model_id]
                prog = task.progress
                if prog is not None:
                    dl = min(prog.downloaded_bytes, max(prog.total_bytes, 1))
                    tot = max(prog.total_bytes, 1)
                    total_dl += dl
                    total_all += tot
                    if not task.cancelling:
                        total_speed += prog.speed_bps
                    pct = min(100.0, 100.0 * dl / tot)
                    tips.append(
                        f"{spec.short_name}：{pct:.0f}% · {prog.speed_bps / 1024**2:.1f} MB/s"
                        + ("（正在暂停）" if task.cancelling else "")
                    )
                else:
                    total_all += max(spec.size_bytes, 1)
                    tips.append(f"{spec.short_name}：准备中")
            agg_pct = min(100.0, 100.0 * total_dl / max(total_all, 1))
            self.queue_label.setText(
                f"正在同时下载 {len(tasks)} 个模型 · {agg_pct:.0f}% · 合计 {total_speed / 1024**2:.1f} MB/s"
            )
            self.queue_bar.setAnimatedPercent(agg_pct)
            self.queue_label.setToolTip("\n".join(tips))
            self.queue_pause.setText("正在暂停…" if all_cancelling else "暂停全部")
        self.queue_pause.setEnabled(not all_cancelling)

    def refresh_all_statuses(self) -> None:
        """重新扫描本地 models 目录并刷新全部卡片与任务列表状态。"""
        statuses = get_all_model_statuses(self.models_dir, include_midi=True, include_soundfonts=True)
        busy = self.is_downloading()
        downloading_ids = self.active_download_ids()
        cancelling_ids = {mid for mid, t in self._active_tasks.items() if t.cancelling}
        part_bytes_map: Dict[str, int] = {}
        for mid in statuses:
            part_path = get_part_file_path(mid, self.models_dir)
            part_bytes_map[mid] = part_path.stat().st_size if part_path.is_file() else 0

        self._plans = missing_by_task(
            self.models_dir, statuses, vram_gb=self._vram_gb,
            recommended_variant=self._recommended_variant, variant=self._variant,
        )
        prefs = load_preferred_variants(self.models_dir)
        self._upgrades = {} if self._plans["auto"] else optional_upgrades(
            statuses, prefs, vram_gb=self._vram_gb,
            recommended_variant=self._recommended_variant, variant=self._variant,
        )
        warnings = task_license_warnings(self.models_dir, self._plans, self._variant, self._recommended_variant)
        self.tasks.refresh(
            self._plans,
            part_bytes_map,
            busy,
            self._upgrades,
            warnings,
            downloading_ids=downloading_ids,
        )
        self._update_summary_bar()
        for card in self._group_cards.values():
            default_vid = resolve_effective_default_variant(
                self.models_dir,
                card.group,
                statuses=statuses,
            )
            if card.group.group_id == "leap_xe" and prefs.get("leap_xe") != default_vid:
                default_vid = None
            card.refresh_from_statuses(
                statuses=statuses,
                part_bytes_map=part_bytes_map,
                downloading_ids=downloading_ids,
                cancelling_ids=cancelling_ids,
                default_variant_id=default_vid,
            )

    def set_variant(self, variant: str) -> None:
        if self._variant != variant:
            self._variant = variant
            self.refresh_all_statuses()

    def task_ready(self, key: str) -> bool:
        return not self._plans[key]

    def _download_upgrade(self, model_id: str) -> None:
        """点击时复核同一版本，避免设置变化后下载不同大小的文件。"""
        self.refresh_all_statuses()
        if model_id not in self._active_tasks and any(spec.model_id == model_id for spec in self._upgrades.values()):
            self.start_download_queue([model_id])

    def _download_task(self, key: str) -> None:
        self.refresh_all_statuses()
        key = available_task(key, self._plans)
        missing = self._plans[key]
        if not missing:
            self.task_selected.emit(key)
        elif not any(spec.model_format == "builtin_pt" for spec in missing):
            self.start_download_queue([spec.model_id for spec in missing])

    def _on_download_single(self, model_id: str) -> None:
        self.start_download_queue([model_id], unlock_mode_id=None)

    def _on_set_default_variant(self, group_id: str, model_id: str) -> None:
        """将多尺寸模型族中已就绪的指定变体设为工作默认并持久化。"""
        if not model_id and group_id == "leap_xe":
            save_preferred_variant(self.models_dir, group_id, None)
            self.refresh_all_statuses()
            self.models_changed.emit()
            return
        st = get_all_model_statuses(self.models_dir, include_midi=True, include_soundfonts=True).get(model_id)
        if st is None or not st.is_ready:
            return
        save_preferred_variant(self.models_dir, group_id, model_id)
        spec = MODEL_SPECS[model_id]
        self.log_message.emit(f"[组件下载] 已将「{spec.short_name}」设为工作默认版本")
        self.refresh_all_statuses()
        self.models_changed.emit()

    def _on_delete_single(self, model_id: str) -> None:
        """二次确认后安全删除当前选中尺寸的本地权重或断点缓存（仅拦截正在下载的同一模型）。"""
        if model_id in self._active_tasks:
            QMessageBox.information(self, "正在下载", "该模型正在下载中，请先暂停该模型后再删除本地文件。")
            return
        spec = MODEL_SPECS.get(model_id)
        if spec is None or spec.model_format == "builtin_pt":
            return

        reply = QMessageBox.question(
            self,
            "确认删除本地组件",
            f"确定要删除「{spec.short_name}」吗？\n\n"
            f"对应文件：{spec.filename}（约 {spec.size_mb_text}）\n"
            "仅删除当前选中的这一规格，不影响同模型的其他已装尺寸；删除后可随时重新下载。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        ok, msg = delete_model_asset(model_id, self.models_dir)
        self.refresh_all_statuses()
        self.models_changed.emit()
        if ok:
            self.log_message.emit(f"[组件下载] {msg}")
        else:
            QMessageBox.warning(self, "删除未完成", msg)

    def start_download_queue(
        self,
        model_ids: List[str],
        unlock_mode_id: Optional[str] = None,
        *,
        silent_finish: bool = False,
    ) -> None:
        """为指定模型列表启动并发断点下载任务，已下载中或已就绪项自动去重跳过。"""
        statuses = get_all_model_statuses(self.models_dir, include_midi=True, include_soundfonts=True)
        pending = [
            mid for mid in dict.fromkeys(model_ids)
            if mid in MODEL_SPECS
            and not statuses[mid].is_ready
            and MODEL_SPECS[mid].model_format != "builtin_pt"
        ]
        if not pending:
            self.refresh_all_statuses()
            if unlock_mode_id:
                self.mode_unlocked_requested.emit(unlock_mode_id)
            return

        cancelling_ids = [mid for mid in pending if mid in self._active_tasks and self._active_tasks[mid].cancelling]
        for mid in cancelling_ids:
            self.log_message.emit(f"[组件下载] {MODEL_SPECS[mid].short_name} 正在暂停，请稍候再重新下载。")

        already_active = [mid for mid in pending if mid in self._active_tasks and not self._active_tasks[mid].cancelling]
        to_start = [mid for mid in pending if mid not in self._active_tasks]

        if not to_start and not already_active:
            self.refresh_all_statuses()
            return

        batch_ids = set(to_start) | set(already_active)
        if to_start or unlock_mode_id:
            self._batches.append(
                _DownloadBatch(
                    remaining_ids=batch_ids,
                    unlock_mode_id=unlock_mode_id,
                    silent_finish=bool(silent_finish),
                )
            )

        for mid in to_start:
            self._spawn_model_download(mid)

        self._sync_activity_state()
        self.refresh_all_statuses()

    def _spawn_model_download(self, model_id: str) -> None:
        cancel_event = threading.Event()
        thread = QThread(self)
        worker = _ModelDownloadWorker(
            model_id=model_id,
            models_dir=self.models_dir,
            route_mode=self._route_mode,
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)
        task = _ActiveDownload(
            model_id=model_id,
            worker=worker,
            thread=thread,
            cancel_event=cancel_event,
        )
        self._active_tasks[model_id] = task

        thread.started.connect(worker.run)
        worker.progress_changed.connect(self._on_progress_changed)
        # 用页面自身的槽接收完成通知，避免在下载线程操作控件。
        worker.finished.connect(self._on_model_finished)
        worker.log_message.connect(self.log_message.emit)
        worker.finished.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._cleanup_retired_thread)
        thread.start()

    @Slot()
    def _cleanup_retired_thread(self) -> None:
        thread = self.sender()
        self._retiring_threads = [(th, wk) for th, wk in self._retiring_threads if th is not thread]
        thread.deleteLater()

    def _on_progress_changed(self, prog: DownloadProgress) -> None:
        task = self._active_tasks.get(prog.model_id)
        if task is not None:
            task.progress = prog
        self._update_summary_bar()
        card = self._cards.get(prog.model_id)
        if card is not None:
            card.apply_progress(prog)

    @Slot(str, bool, bool, str)
    def _on_model_finished(
        self,
        model_id: str,
        success: bool,
        cancelled: bool,
        message: str,
    ) -> None:
        task = self._active_tasks.get(model_id)
        if task is None or task.worker is not self.sender():
            return
        self._active_tasks.pop(model_id)
        self._retiring_threads.append((task.thread, task.worker))

        spec = MODEL_SPECS[model_id]
        if success:
            self.log_message.emit(f"[下载馆] {spec.short_name}: 完成")
        elif cancelled:
            self.log_message.emit(f"[下载馆] {spec.short_name}: 已暂停（断点进度已保存）")
        else:
            self.log_message.emit(f"[下载馆] {spec.short_name}: {message}")

        completed_batches: List[_DownloadBatch] = []
        remaining_batches: List[_DownloadBatch] = []
        for batch in self._batches:
            if model_id in batch.remaining_ids:
                batch.remaining_ids.discard(model_id)
                if cancelled:
                    batch.cancelled = True
                elif not success:
                    batch.failed_notes.append(f"{spec.short_name}: {message}")
            if not batch.remaining_ids:
                completed_batches.append(batch)
            else:
                remaining_batches.append(batch)
        self._batches = remaining_batches

        self._sync_activity_state()
        self.refresh_all_statuses()
        self.models_changed.emit()

        for batch in completed_batches:
            self._finalize_batch(batch)

    def _finalize_batch(self, batch: _DownloadBatch) -> None:
        if batch.failed_notes:
            summary = "\n\n".join(batch.failed_notes)
            QMessageBox.warning(
                self,
                "模型下载未完全成功",
                f"{summary}\n\n可在「全部模型」切换到「国内镜像」，海外或使用全局代理的用户可选择「海外官方」。"
                "\n也可以点击顶部的「前往网盘下载（中国大陆）」。将下载的文件放入 models 目录后，"
                "在「全部模型」点击「刷新装载」。",
            )
            return
        if batch.cancelled:
            return
        if batch.unlock_mode_id:
            self.mode_unlocked_requested.emit(batch.unlock_mode_id)
        elif not batch.silent_finish and not self._active_tasks:
            QMessageBox.information(self, "下载完成", "所选模型已全部下载并校验就绪")

    def cancel_download(self, model_id: Optional[str] = None) -> None:
        """优雅暂停指定模型或全部正在下载的模型，保留断点缓存。"""
        if model_id is not None:
            task = self._active_tasks.get(model_id)
            if task is not None and not task.cancelling:
                task.cancelling = True
                task.cancel_event.set()
                self.log_message.emit(
                    f"[组件下载] 正在暂停「{MODEL_SPECS[model_id].short_name}」，稍后可以继续下载。"
                )
                self.refresh_all_statuses()
            return

        targets = [t for t in self._active_tasks.values() if not t.cancelling]
        if targets:
            for task in targets:
                task.cancelling = True
                task.cancel_event.set()
            self.log_message.emit("[组件下载] 正在暂停全部下载，稍后可以继续下载。")
            self.refresh_all_statuses()

    def rescan_local_assets(self) -> None:
        """扫描 models 目录并自动校验、归位和装载用户自行下载的本地模型与音源文件。"""
        if self.is_downloading():
            QMessageBox.information(self, "正在下载", "当前有在线下载任务进行中，请等待或暂停后再刷新装载。")
            return

        mounted, errors = rescan_and_mount_local_assets(self.models_dir)
        self.refresh_all_statuses()
        self.models_changed.emit()

        for item in mounted:
            self.log_message.emit(f"[刷新装载] 已自动识别并装载：{item}")
        for err in errors:
            self.log_message.emit(f"[刷新装载] 校验未通过：{err}")

        if mounted and not errors:
            QMessageBox.information(
                self,
                "刷新装载完成",
                "已自动识别并启用以下本地资源：\n• " + "\n• ".join(mounted),
            )
        elif errors:
            prefix = f"已装载：{', '.join(mounted)}\n\n" if mounted else ""
            QMessageBox.warning(
                self,
                "部分本地文件未能装载",
                f"{prefix}以下文件未通过校验（请确认下载完整且未修改文件名）：\n\n" + "\n".join(errors),
            )
        else:
            QMessageBox.information(
                self,
                "刷新完成",
                "已重新扫描本地 models 目录，全部组件状态已同步为最新。",
            )

    def shutdown(self) -> None:
        """关闭窗口前清理全部并发下载线程。"""
        tasks = list(self._active_tasks.values())
        for task in tasks:
            task.cancelling = True
            task.cancel_event.set()
        threads = [t.thread for t in tasks] + [th for th, _wk in self._retiring_threads]
        deadline = time.monotonic() + 3.0
        for th in threads:
            if th.isRunning():
                th.quit()
        for th in threads:
            if th.isRunning():
                remaining_ms = max(100, int((deadline - time.monotonic()) * 1000))
                th.wait(remaining_ms)
