"""模型与下载馆页面：音频分离/转 MIDI 分栏、同模型多尺寸卡内切换与网盘断点导入。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QEasingCurve, QObject, QRectF, QThread, QUrl, QVariantAnimation, Qt, Signal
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
    SEPARATION_MODEL_ORDER,
    SOUNDFONT_CARD_GROUPS,
    ModelCardGroup,
    ModelSpec,
    ModelStatus,
    get_all_model_statuses,
    resolve_effective_default_variant,
    save_preferred_variant,
)
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import (
    EngravedInkButton,
    FlowLayout,
    SlidingSegmentedControl,
    SmoothProgressBar,
    VerticalScrollArea,
    _lerp_color,
    build_folio_header,
    repolish,
)


RECOMMENDED_MIDI_PACK: tuple[str, ...] = ("adtof_drums", "dettato_drums", "dettato_notes", "game_small", "muscriptor_small", "beat_this")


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
        self._last_downloading_id: Optional[str] = None
        self._last_any_downloading: bool = False
        self._last_default_variant_id: Optional[str] = None

        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(180)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_step)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 9, 14, 9)
        self._layout.setSpacing(5)

        # 第一行：模型家族标题 + 音轨铭牌 + 协议标签 + 已装/默认摘要 + 就绪状态章
        top = QHBoxLayout()
        top.setSpacing(8)

        self.title_label = QLabel(group.title)
        self.title_label.setFont(resolve_serif_font(10.3, title=True, bold=True))
        self.title_label.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        self.title_label.setWordWrap(True)
        top.addWidget(self.title_label)

        badges_wrap = QWidget()
        badges_flow = FlowLayout(badges_wrap, margin=0, h_spacing=6, v_spacing=4)

        self.metric_pill = QLabel("")
        self.metric_pill.setObjectName("BadgeInfo")
        self.metric_pill.setFont(resolve_serif_font(8.4, bold=True))
        badges_flow.addWidget(self.metric_pill)

        self.license_pill = QLabel("")
        badges_flow.addWidget(self.license_pill)

        self.installed_variants_pill = QLabel("")
        self.installed_variants_pill.setObjectName("BadgeReady")
        self.installed_variants_pill.setFont(resolve_serif_font(8.2))
        self.installed_variants_pill.setVisible(False)
        badges_flow.addWidget(self.installed_variants_pill)

        top.addWidget(badges_wrap, stretch=1)

        self.status_pill = QLabel("检测中...")
        self.status_pill.setObjectName("BadgeMuted")
        self.status_pill.setFont(resolve_serif_font(8.5, bold=True))
        top.addWidget(self.status_pill)
        self._layout.addLayout(top)

        # 可选多尺寸切换尺（同一模型的 Small / Medium / Large 合并为单卡片内切换）
        self.variant_selector: Optional[SlidingSegmentedControl] = None
        if len(group.variant_ids) > 1:
            var_row = QHBoxLayout()
            var_row.setSpacing(8)
            var_lbl = QLabel("规格尺寸：")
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

        # 第二行：左信息列（用途 + 文件名细则）与右侧紧凑操作区并排，不再单独占用底部一整行
        body_row = QHBoxLayout()
        body_row.setSpacing(12)
        body_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(3)

        self.role_label = QLabel("")
        self.role_label.setFont(resolve_serif_font(8.9))
        self.role_label.setStyleSheet(f"color: {PALETTE['ink_body']};")
        self.role_label.setWordWrap(True)
        info_col.addWidget(self.role_label)

        # 模型文件名细则（支持鼠标划选复制，方便自行下载缺失资源并明确提示切勿改名）
        self.meta_label = QLabel("")
        self.meta_label.setObjectName("MutedHint")
        self.meta_label.setFont(resolve_serif_font(8.4))
        self.meta_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.meta_label.setWordWrap(True)
        info_col.addWidget(self.meta_label)

        body_row.addLayout(info_col, stretch=1)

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
                active_model_id=self._last_downloading_id,
                any_downloading=self._last_any_downloading,
                default_variant_id=self._last_default_variant_id,
            )

    def _on_variant_changed(self, variant_id: object) -> None:
        self._user_picked_variant = True
        self._active_model_id = str(variant_id)
        self.spec = MODEL_SPECS[self._active_model_id]
        self._sync_spec_texts()
        if self._last_statuses:
            self.refresh_from_statuses(
                statuses=self._last_statuses,
                part_bytes_map=self._last_part_bytes,
                active_model_id=self._last_downloading_id,
                any_downloading=self._last_any_downloading,
                default_variant_id=self._last_default_variant_id,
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
            f"原始文件名：{spec.filename} ({spec.size_mb_text}){cfg_note}\n"
            f"定位：{spec.track_role or spec.metrics_badge}\n"
            f"上游来源：{spec.upstream_repo}\n"
            f"{spec.license_notice or f'开源协议：{spec.license_id}'}"
        )
        self.role_label.setText(spec.role_summary)
        self.role_label.setToolTip(tech_tip)
        if spec.model_format == "builtin_pt":
            self.meta_label.setText(f"文件名：{spec.filename}（{spec.size_mb_text} · 已随程序内置，无需额外下载）")
        else:
            subdir_hint = f"models/{spec.relative_subdir}/" if spec.relative_subdir else "models/"
            self.meta_label.setText(
                f"文件名：{spec.filename}（{spec.size_mb_text} · 自行下载请放至 {subdir_hint} 或 models/ 根目录，请勿改名）"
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
        active_model_id: Optional[str],
        any_downloading: bool,
        default_variant_id: Optional[str] = None,
    ) -> None:
        """根据当前选中变体刷新状态印章、已装与默认摘要、以及右侧操作按钮。"""
        self._last_statuses = statuses
        self._last_part_bytes = part_bytes_map
        self._last_downloading_id = active_model_id
        self._last_any_downloading = any_downloading
        self._last_default_variant_id = default_variant_id

        # 若下载中的正好是同族其它尺寸，自动跟随展示该尺寸进度
        if active_model_id in self.group.variant_ids and active_model_id != self._active_model_id:
            self._active_model_id = active_model_id
            self.spec = MODEL_SPECS[active_model_id]
            if self.variant_selector is not None:
                self.variant_selector.set_current_value(active_model_id, emit=False, animate=False)
            self._sync_spec_texts()
        elif (
            not self._user_picked_variant
            and default_variant_id in self.group.variant_ids
            and default_variant_id != self._active_model_id
        ):
            # 首次加载时自动对齐到当前工作默认已装尺寸，方便一眼确认生效档位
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
            if ready_names:
                default_tag = (
                    self._variant_short_tag(default_variant_id)
                    if default_variant_id in self.group.variant_ids
                    else None
                )
                if default_tag and len(ready_names) > 1:
                    self.installed_variants_pill.setText(
                        f"已装：{' / '.join(ready_names)} · 默认：{default_tag}"
                    )
                elif default_tag:
                    self.installed_variants_pill.setText(f"已装：{default_tag}（默认）")
                else:
                    self.installed_variants_pill.setText(f"已装：{' / '.join(ready_names)}")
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
            active_model_id=active_model_id,
            any_downloading=any_downloading,
            is_default=is_default,
        )

    def refresh_status(
        self,
        *,
        is_ready: bool,
        reason: str,
        part_bytes: int,
        active_model_id: Optional[str],
        any_downloading: bool,
        is_default: bool = False,
    ) -> None:
        """同步本地权重状态、工作默认状态、断点缓存与右侧操作按钮。"""
        self._is_downloading = active_model_id == self._active_model_id
        is_builtin = self.spec.model_format == "builtin_pt"
        is_multi = len(self.group.variant_ids) > 1

        if self._is_downloading:
            self._action_mode = "cancel"
            self.status_pill.setText("下载中")
            self.status_pill.setObjectName("BadgeInfo")
            self.progress_wrap.setVisible(True)
            self.action_btn.setVisible(True)
            self.action_btn.setEnabled(True)
            self.action_btn.set_running_visual(True, "暂停下载")
            self.delete_btn.setVisible(False)
        elif is_ready:
            self.progress_wrap.setVisible(False)
            self.progress_bar.setAnimatedPercent(100, immediate=True)
            self.action_btn.set_running_visual(False)
            if is_builtin:
                self._action_mode = "hidden"
                self.status_pill.setText("✓ 内置就绪")
                self.status_pill.setObjectName("BadgeReady")
                self.action_btn.setVisible(False)
                self.delete_btn.setVisible(False)
            else:
                if is_multi and is_default:
                    self._action_mode = "hidden"
                    self.status_pill.setText("✓ 当前默认")
                    self.status_pill.setObjectName("BadgeInfo")
                    self.action_btn.setVisible(False)
                elif is_multi:
                    self._action_mode = "set_default"
                    self.status_pill.setText("✓ 已就绪")
                    self.status_pill.setObjectName("BadgeReady")
                    self.action_btn.setText("设为默认")
                    self.action_btn.setToolTip(f"将 {self.spec.short_name} 设为本组件的工作默认版本")
                    self.action_btn.setVisible(True)
                    self.action_btn.setEnabled(True)
                else:
                    self._action_mode = "hidden"
                    self.status_pill.setText("✓ 已就绪")
                    self.status_pill.setObjectName("BadgeReady")
                    self.action_btn.setVisible(False)

                self.delete_btn.setText("删除")
                self.delete_btn.setToolTip(f"删除本机 {self.spec.short_name} 权重文件以释放空间")
                self.delete_btn.setVisible(True)
                self.delete_btn.setEnabled(not any_downloading)
        else:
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
                self.action_btn.setEnabled(not any_downloading)
                self.delete_btn.setText("清缓存")
                self.delete_btn.setToolTip(f"清除 {self.spec.short_name} 未下载完成的缓存文件")
                self.delete_btn.setVisible(True)
                self.delete_btn.setEnabled(not any_downloading)
            else:
                self._action_mode = "download"
                self.status_pill.setText(reason if "缺少配置文件" in reason else "尚未获取")
                self.status_pill.setObjectName("BadgeMissing")
                self.action_btn.setText(f"下载 ({self.spec.size_mb_text})")
                self.action_btn.setToolTip(f"下载 {self.spec.short_name} ({self.spec.size_mb_text})")
                self.action_btn.setVisible(True)
                self.action_btn.setEnabled(not any_downloading)
                self.delete_btn.setVisible(False)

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
            "<b>自行下载提示：</b>若在线下载失败，可对照下方卡片的<b>原始文件名</b>自行到网盘下载，"
            "<b>请勿更改文件名</b>，直接放入 <code>models</code> 目录后点击右侧<b>「↻ 刷新装载」</b>即可自动识别启用。"
        )
        nd_text.setObjectName("MutedHint")
        nd_text.setFont(resolve_serif_font(8.8))
        nd_text.setWordWrap(True)
        nd_text.setToolTip(f"123 网盘分流地址：{NETDISK_URL}")
        nd_layout.addWidget(nd_text, stretch=1)

        btn_open_nd = QPushButton("前往网盘")
        btn_open_nd.setObjectName("SecondaryButton")
        btn_open_nd.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(NETDISK_URL)))
        nd_layout.addWidget(btn_open_nd)

        btn_copy_nd = QPushButton("复制链接")
        btn_copy_nd.setObjectName("SecondaryButton")
        btn_copy_nd.clicked.connect(self._copy_netdisk_link)
        nd_layout.addWidget(btn_copy_nd)

        self.btn_refresh_mount = EngravedInkButton("↻ 刷新装载", hero=False)
        self.btn_refresh_mount.setToolTip("自动扫描 models 目录中自行放入的模型与音源并完成装载")
        self.btn_refresh_mount.clicked.connect(self.rescan_local_assets)
        nd_layout.addWidget(self.btn_refresh_mount)

        outer.addWidget(manual_card)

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
            card.set_default_clicked.connect(self._on_set_default_variant)
            card.delete_clicked.connect(self._on_delete_single)
            self._group_cards[group.group_id] = card
            for vid in group.variant_ids:
                self._cards[vid] = card
            parent_layout.addWidget(card)

        # ---- 分栏一：音频分离模型 ----
        self.sep_section = QWidget()
        sep_col = QVBoxLayout(self.sep_section)
        sep_col.setContentsMargins(0, 0, 0, 0)
        sep_col.setSpacing(7)
        sep_col.addLayout(
            build_folio_header("音频分离模型", "人声伴奏 · 6 轨全乐器 · 主唱和声 · 弓弦与管乐细拆")
        )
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
                "转 MIDI 乐谱模型",
                "钢琴 / 鼓 / 人声专精 · 吉他贝斯与多乐器 · 多尺寸可设工作默认",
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
                "MIDI 专业音源",
                "替代系统基础音色 · 供编曲台实时渲染试听",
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
            default_vid = resolve_effective_default_variant(
                self.models_dir,
                card.group,
                statuses=statuses,
            )
            card.refresh_from_statuses(
                statuses=statuses,
                part_bytes_map=part_bytes_map,
                active_model_id=self._active_model_id,
                any_downloading=busy,
                default_variant_id=default_vid,
            )

        if busy:
            self.btn_download_missing.setEnabled(False)
            self.btn_download_missing.set_running_visual(True, "正在获取缺失模型…")
            self.btn_download_midi_pack.setEnabled(False)
        else:
            self.btn_download_missing.set_running_visual(False)
            if not missing_sep:
                total_sep = len(SEPARATION_MODEL_ORDER)
                self.btn_download_missing.setText(f"✓ 分离模型已备齐 ({total_sep}/{total_sep})")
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

    def _on_set_default_variant(self, group_id: str, model_id: str) -> None:
        """将多尺寸模型族中已就绪的指定变体设为工作默认并持久化。"""
        st = get_all_model_statuses(self.models_dir, include_midi=True, include_soundfonts=True).get(model_id)
        if st is None or not st.is_ready:
            return
        save_preferred_variant(self.models_dir, group_id, model_id)
        spec = MODEL_SPECS[model_id]
        self.log_message.emit(f"[组件下载] 已将「{spec.short_name}」设为工作默认版本")
        self.refresh_all_statuses()
        self.models_changed.emit()

    def _on_delete_single(self, model_id: str) -> None:
        """二次确认后安全删除当前选中尺寸的本地权重或断点缓存。"""
        if self.is_downloading():
            QMessageBox.information(self, "正在下载", "当前有下载任务进行中，请等待或暂停后再删除本地文件。")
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

    def download_all_missing(self) -> None:
        """下载当前所有未就绪的 3 个核心分离模型。"""
        statuses = get_all_model_statuses(self.models_dir, include_midi=False)
        missing_ids = [mid for mid in SEPARATION_MODEL_ORDER if not statuses[mid].is_ready]
        if missing_ids:
            self.start_download_queue(missing_ids, unlock_mode_id=None)

    def download_recommended_midi_pack(self) -> None:
        """下载推荐轻量转 MIDI 套装（Dettato + GAME Small + MuScriptor Small + Beat This）。"""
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
        """关闭窗口前清理后台下载线程。"""
        if self._thread is not None and self._thread.isRunning():
            self._cancel_event.set()
            self._thread.quit()
            self._thread.wait(3000)
