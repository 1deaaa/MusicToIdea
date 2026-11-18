"""分离工作台主页面：本地模型门控、工作流平滑切换、拖放队列与已完成曲目自动移除。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QObject, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.model_catalog import (
    WORKFLOW_MODES,
    WORKFLOW_ORDER,
    get_missing_models_for_mode,
    get_model_status,
)
from core.pipeline import (
    BatchProgress,
    HardwareInfo,
    SeparationCancelledError,
    SeparationConfig,
    SeparationRunner,
    SUPPORTED_AUDIO_EXTENSIONS,
    TrackResult,
    collect_audio_files,
)
from ui.widgets import (
    AudioDropListWidget,
    CollapsiblePanel,
    FileDropSectionCard,
    FlowLayout,
    MissingModelsDialog,
    PipelineFlowBar,
    SlidingSegmentedControl,
    SmoothProgressBar,
    VerticalScrollArea,
    WorkflowModeCard,
    fade_in_widget,
)


class _SeparationWorker(QObject):
    """后台运行音频批量分离任务的 Qt Worker。"""

    log_line = Signal(str)
    progress_changed = Signal(object)  # BatchProgress
    track_completed = Signal(object)  # Path
    finished = Signal(bool, str, list)  # (ok, summary, results)

    def __init__(self, runner: SeparationRunner, config: SeparationConfig) -> None:
        super().__init__()
        self.runner = runner
        self.config = config

    def run(self) -> None:
        try:
            results = self.runner.run_batch(
                self.config,
                log_cb=lambda line: self.log_line.emit(line),
                progress_cb=lambda prog: self.progress_changed.emit(prog),
                track_done_cb=lambda tr: self.track_completed.emit(tr.input_file),
            )
            total_stems = sum(len(r.generated_files) for r in results)
            self.finished.emit(
                True,
                f"已完成 {len(results)} 个音频文件的分轨，共输出 {total_stems} 个音轨文件（已自动移出待分离队列）。",
                results,
            )
        except SeparationCancelledError as exc:
            self.finished.emit(False, str(exc), [])
        except Exception as exc:
            self.finished.emit(False, str(exc), [])


class WorkspacePage(QWidget):
    """音频分离主工作台界面。"""

    request_download_models = Signal(list, str)  # (model_ids, unlock_mode_id)
    request_open_model_center = Signal()
    activity_changed = Signal(bool)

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

        self._selected_mode_id: Optional[str] = None
        self._hybrid_strategy: str = "parallel"
        self._output_format: str = "WAV"
        self._overlap: int = 4
        self._queued_files: List[Path] = []

        self._runner: Optional[SeparationRunner] = None
        self._thread: Optional[QThread] = None
        self._worker: Optional[_SeparationWorker] = None
        self._is_running: bool = False

        self._mode_cards: Dict[str, WorkflowModeCard] = {}

        self._build_ui()
        self.refresh_model_readiness(auto_pick_if_needed=True)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 14)
        root.setSpacing(10)

        # 本机尚无任何内置模型时展示顶部提示条
        self.empty_model_banner = QFrame()
        self.empty_model_banner.setObjectName("SectionCard")
        self.empty_model_banner.setStyleSheet(
            "QFrame#SectionCard { background-color: #241F17; border: 1px dashed #8F6427; border-radius: 9px; }"
        )
        eb_layout = QHBoxLayout(self.empty_model_banner)
        eb_layout.setContentsMargins(14, 9, 14, 9)
        eb_layout.setSpacing(10)

        eb_label = QLabel(
            "本地尚未检测到任何模型权重（安装阶段已跳过阻塞下载）。"
            "请先点击下方想要的工作模式按需下载，或前往“模型与下载中心”通过镜像或 123 网盘导入。"
        )
        eb_label.setWordWrap(True)
        eb_label.setStyleSheet("color: #ECECEF; font-size: 12px;")
        eb_layout.addWidget(eb_label, stretch=1)

        btn_quick_vocal = QPushButton("下载人声/伴奏模型 (255MB)")
        btn_quick_vocal.setObjectName("PrimaryCTA")
        btn_quick_vocal.clicked.connect(
            lambda: self.request_download_models.emit(["leap_xe"], "vocal_inst")
        )
        eb_layout.addWidget(btn_quick_vocal)

        btn_go_center = QPushButton("前往模型与网盘中心")
        btn_go_center.setObjectName("SecondaryButton")
        btn_go_center.clicked.connect(self.request_open_model_center.emit)
        eb_layout.addWidget(btn_go_center)

        self.empty_model_banner.setVisible(False)
        root.addWidget(self.empty_model_banner)

        # 主体左右分栏 Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(6)

        left_scroll = self._build_left_panel()
        right_panel = self._build_right_panel()

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([505, 615])
        splitter.setStretchFactor(0, 46)
        splitter.setStretchFactor(1, 54)

        root.addWidget(splitter, stretch=1)

    def _build_left_panel(self) -> VerticalScrollArea:
        scroll = VerticalScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setMinimumWidth(445)
        self.left_scroll = scroll

        container = QWidget()
        container.setObjectName("ScrollContent")
        col = QVBoxLayout(container)
        col.setContentsMargins(0, 0, 8, 4)
        col.setSpacing(10)

        # ---- 卡片 1：工作流模式选择 ----
        mode_card = QFrame()
        mode_card.setObjectName("SectionCard")
        mc_layout = QVBoxLayout(mode_card)
        mc_layout.setContentsMargins(12, 10, 12, 10)
        mc_layout.setSpacing(6)

        mc_header = QHBoxLayout()
        mc_title = QLabel("1. 选择分离模式")
        mc_title.setObjectName("SectionTitle")
        mc_hint = QLabel("仅绿色已就绪模式可直接点击")
        mc_hint.setObjectName("MutedHint")
        mc_header.addWidget(mc_title)
        mc_header.addStretch()
        mc_header.addWidget(mc_hint)
        mc_layout.addLayout(mc_header)

        for mode_id in WORKFLOW_ORDER:
            card = WorkflowModeCard(WORKFLOW_MODES[mode_id])
            card.clicked.connect(self._on_mode_card_clicked)
            self._mode_cards[mode_id] = card
            mc_layout.addWidget(card)

        flow_title = QLabel("处理流程预览")
        flow_title.setObjectName("MutedHint")
        mc_layout.addWidget(flow_title)

        self.flow_bar = PipelineFlowBar()
        mc_layout.addWidget(self.flow_bar)

        self.mode_desc_label = QLabel("")
        self.mode_desc_label.setObjectName("MutedHint")
        self.mode_desc_label.setWordWrap(True)
        mc_layout.addWidget(self.mode_desc_label)

        col.addWidget(mode_card)

        # ---- 卡片 2：策略与输出参数 ----
        opts_card = QFrame()
        opts_card.setObjectName("SectionCard")
        oc_layout = QVBoxLayout(opts_card)
        oc_layout.setContentsMargins(12, 10, 12, 10)
        oc_layout.setSpacing(8)

        oc_title = QLabel("2. 分离策略与编码参数")
        oc_title.setObjectName("SectionTitle")
        oc_layout.addWidget(oc_title)

        # 可折叠子面板 A：六轨混合 / 全音轨拆解策略
        self.hybrid_panel = CollapsiblePanel()
        hb_layout = QVBoxLayout(self.hybrid_panel)
        hb_layout.setContentsMargins(0, 0, 0, 2)
        hb_layout.setSpacing(6)

        hb_lbl = QLabel("人声与五轨乐器组合方式：")
        hb_lbl.setObjectName("MutedHint")
        hb_layout.addWidget(hb_lbl)

        self.hybrid_selector = SlidingSegmentedControl(
            [
                ("parallel", "并行取优（推荐）"),
                ("cascade", "先去人声再分轨"),
            ],
            initial_value="parallel",
            compact=True,
        )
        self.hybrid_selector.selection_changed.connect(self._set_hybrid_strategy)
        hb_layout.addWidget(self.hybrid_selector)

        self.chk_keep_debug = QCheckBox("额外保存第 2 阶段残余人声文件（用于对比）")
        hb_layout.addWidget(self.chk_keep_debug)
        oc_layout.addWidget(self.hybrid_panel)

        # 可折叠子面板 B：纯人声直拆开关
        self.pure_vocal_panel = CollapsiblePanel()
        pv_layout = QVBoxLayout(self.pure_vocal_panel)
        pv_layout.setContentsMargins(0, 0, 0, 2)
        self.chk_skip_vocal = QCheckBox("输入音频已是纯人声（跳过人声提取，直接拆主唱与和声）")
        self.chk_skip_vocal.toggled.connect(self._on_skip_vocal_toggled)
        pv_layout.addWidget(self.chk_skip_vocal)
        oc_layout.addWidget(self.pure_vocal_panel)

        # 可折叠子面板 C：单模六轨纯伴奏合并开关
        self.merge_acc_panel = CollapsiblePanel()
        ma_layout = QVBoxLayout(self.merge_acc_panel)
        ma_layout.setContentsMargins(0, 0, 0, 2)
        self.chk_merge_acc = QCheckBox("额外将 5 条乐器轨合成为纯伴奏总轨 (Instrumental_Merged)")
        self.chk_merge_acc.setChecked(True)
        ma_layout.addWidget(self.chk_merge_acc)
        oc_layout.addWidget(self.merge_acc_panel)

        # 输出格式滑块条
        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(8)
        fmt_lbl = QLabel("输出格式：")
        fmt_lbl.setObjectName("MutedHint")
        fmt_row.addWidget(fmt_lbl)

        self.format_selector = SlidingSegmentedControl(
            [
                ("WAV", "WAV 无损"),
                ("FLAC", "FLAC 无损"),
                ("MP3", "MP3 320k"),
            ],
            initial_value="WAV",
            compact=True,
        )
        self.format_selector.selection_changed.connect(self._set_output_format)
        fmt_row.addWidget(self.format_selector)
        fmt_row.addStretch()
        oc_layout.addLayout(fmt_row)

        # Overlap 精细度滑块条
        ov_row = QHBoxLayout()
        ov_row.setSpacing(8)
        ov_lbl = QLabel("精细度：")
        ov_lbl.setObjectName("MutedHint")
        ov_row.addWidget(ov_lbl)

        self.overlap_selector = SlidingSegmentedControl(
            [
                (2, "2 · 快速"),
                (4, "4 · 均衡"),
                (8, "8 · 精细"),
            ],
            initial_value=4,
            compact=True,
        )
        self.overlap_selector.selection_changed.connect(self._set_overlap)
        ov_row.addWidget(self.overlap_selector)
        ov_row.addStretch()
        oc_layout.addLayout(ov_row)

        # 显存/速度开关（自适应流式折行，避免窄窗右侧裁切）
        perf_wrap = QWidget()
        perf_flow = FlowLayout(perf_wrap, margin=0, h_spacing=14, v_spacing=4)
        self.chk_autocast = QCheckBox("FP16 混合精度加速（推荐）")
        self.chk_autocast.setChecked(self.hw_info.recommend_autocast)
        self.chk_autocast.setEnabled(self.hw_info.cuda_available)

        self.chk_low_vram = QCheckBox("低显存分段优化 (<6GB 建议)")
        self.chk_low_vram.setChecked(self.hw_info.recommend_low_vram)
        self.chk_low_vram.setEnabled(self.hw_info.cuda_available)

        perf_flow.addWidget(self.chk_autocast)
        perf_flow.addWidget(self.chk_low_vram)
        oc_layout.addWidget(perf_wrap)

        col.addWidget(opts_card)
        col.addStretch()

        scroll.setWidget(container)
        return scroll

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(400)
        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 0, 0, 0)
        col.setSpacing(10)

        # ---- 队列卡片（外框与列表双层支持拖放，彻底消除禁用游标盲点） ----
        self.queue_card = FileDropSectionCard()
        self.queue_card.paths_dropped.connect(self._enqueue_paths)
        qc_layout = QVBoxLayout(self.queue_card)
        qc_layout.setContentsMargins(14, 11, 14, 11)
        qc_layout.setSpacing(8)

        q_top_wrap = QWidget()
        q_top_flow = FlowLayout(q_top_wrap, margin=0, h_spacing=6, v_spacing=6)

        q_title = QLabel("3. 待分离队列")
        q_title.setObjectName("SectionTitle")
        q_top_flow.addWidget(q_title)

        self.queue_count_pill = QLabel("已选 0 首")
        self.queue_count_pill.setObjectName("BadgeMuted")
        self.queue_count_pill.setToolTip("每首分离完成后会自动从队列中移出")
        q_top_flow.addWidget(self.queue_count_pill)

        self.btn_add_files = QPushButton("添加文件")
        self.btn_add_files.setObjectName("SecondaryButton")
        self.btn_add_files.clicked.connect(self._browse_files)
        q_top_flow.addWidget(self.btn_add_files)

        self.btn_add_folder = QPushButton("添加文件夹")
        self.btn_add_folder.setObjectName("SecondaryButton")
        self.btn_add_folder.clicked.connect(self._browse_folder)
        q_top_flow.addWidget(self.btn_add_folder)

        self.btn_remove_sel = QPushButton("移除")
        self.btn_remove_sel.setObjectName("SecondaryButton")
        self.btn_remove_sel.clicked.connect(self._remove_selected_files)
        q_top_flow.addWidget(self.btn_remove_sel)

        self.btn_clear_queue = QPushButton("清空")
        self.btn_clear_queue.setObjectName("SecondaryButton")
        self.btn_clear_queue.clicked.connect(self._clear_queue)
        q_top_flow.addWidget(self.btn_clear_queue)

        qc_layout.addWidget(q_top_wrap)

        self.queue_list = AudioDropListWidget()
        self.queue_list.setMinimumHeight(140)
        self.queue_list.paths_dropped.connect(self._enqueue_paths)
        qc_layout.addWidget(self.queue_list, stretch=1)

        col.addWidget(self.queue_card, stretch=4)

        # ---- 输出目录与执行区 ----
        run_card = QFrame()
        run_card.setObjectName("SectionCard")
        rc_layout = QVBoxLayout(run_card)
        rc_layout.setContentsMargins(14, 11, 14, 11)
        rc_layout.setSpacing(9)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_lbl = QLabel("输出目录：")
        out_lbl.setObjectName("MutedHint")
        out_row.addWidget(out_lbl)

        self.output_dir_edit = QLineEdit(str((self.base_dir / "output").resolve()))
        out_row.addWidget(self.output_dir_edit, stretch=1)

        btn_pick_out = QPushButton("浏览...")
        btn_pick_out.setObjectName("SecondaryButton")
        btn_pick_out.clicked.connect(self._browse_output_dir)
        out_row.addWidget(btn_pick_out)

        btn_open_out = QPushButton("打开目录")
        btn_open_out.setObjectName("SecondaryButton")
        btn_open_out.clicked.connect(self._open_output_dir)
        out_row.addWidget(btn_open_out)
        rc_layout.addLayout(out_row)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(10)

        self.btn_start = QPushButton("开始音频分离")
        self.btn_start.setObjectName("PrimaryCTA")
        self.btn_start.clicked.connect(self._start_separation)
        cta_row.addWidget(self.btn_start, stretch=1)

        self.btn_stop = QPushButton("停止当前任务")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_separation)
        cta_row.addWidget(self.btn_stop)

        rc_layout.addLayout(cta_row)

        self.progress_bar = SmoothProgressBar()
        rc_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("准备就绪：请选择分离模式并拖入音频文件")
        self.status_label.setObjectName("MutedHint")
        rc_layout.addWidget(self.status_label)

        col.addWidget(run_card)

        # ---- 实时日志区 ----
        log_card = QFrame()
        log_card.setObjectName("SectionCard")
        lc_layout = QVBoxLayout(log_card)
        lc_layout.setContentsMargins(14, 10, 14, 11)
        lc_layout.setSpacing(6)

        log_top = QHBoxLayout()
        log_title = QLabel("运行日志")
        log_title.setObjectName("SectionTitle")
        log_top.addWidget(log_title)
        log_top.addStretch()

        btn_clear_log = QPushButton("清空日志")
        btn_clear_log.setObjectName("SecondaryButton")
        btn_clear_log.clicked.connect(lambda: self.log_console.clear())
        log_top.addWidget(btn_clear_log)
        lc_layout.addLayout(log_top)

        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(3000)
        self.log_console.setMinimumHeight(130)
        lc_layout.addWidget(self.log_console, stretch=1)

        col.addWidget(log_card, stretch=3)
        return panel

    # ================= 模型就绪检测与模式门控 =================

    def refresh_model_readiness(self, auto_pick_if_needed: bool = False) -> None:
        """重新校验本地模型，锁定未就绪模式并在必要时自动选中可用模式。"""
        skip_vocal = self.chk_skip_vocal.isChecked()
        ready_modes: List[str] = []

        for mid in WORKFLOW_ORDER:
            missing = get_missing_models_for_mode(
                mid,
                self.models_dir,
                skip_vocal_extract=(skip_vocal if mid == "lead_backing" else False),
            )
            if not missing:
                ready_modes.append(mid)

        if self._selected_mode_id is not None and self._selected_mode_id not in ready_modes:
            self._selected_mode_id = None

        if self._selected_mode_id is None and auto_pick_if_needed and ready_modes:
            for preferred in ("six_stem_hybrid", "vocal_inst", "six_stem_direct", "lead_backing", "full_flagship"):
                if preferred in ready_modes:
                    self._selected_mode_id = preferred
                    break

        for mid in WORKFLOW_ORDER:
            missing = get_missing_models_for_mode(
                mid,
                self.models_dir,
                skip_vocal_extract=(skip_vocal if mid == "lead_backing" else False),
            )
            self._mode_cards[mid].update_state(
                selected=(mid == self._selected_mode_id),
                missing_models=missing,
            )

        self.empty_model_banner.setVisible(len(ready_modes) == 0)
        self._update_contextual_options(animate=self.isVisible())
        self._update_flow_preview()

    def try_select_unlocked_mode(self, mode_id: str) -> None:
        """在下载完成后自动校验并高亮选中目标模式。"""
        self.refresh_model_readiness(auto_pick_if_needed=False)
        skip_vocal = self.chk_skip_vocal.isChecked() and mode_id == "lead_backing"
        missing = get_missing_models_for_mode(
            mode_id,
            self.models_dir,
            skip_vocal_extract=skip_vocal,
        )
        if not missing:
            self._selected_mode_id = mode_id
            self.refresh_model_readiness(auto_pick_if_needed=False)
            self.append_log(f"[工作台] 模型已就绪，已切换到「{WORKFLOW_MODES[mode_id].title}」。")

    def _on_mode_card_clicked(self, mode_id: str) -> None:
        if self._is_running:
            QMessageBox.information(self, "任务运行中", "请先等待当前分离完成或停止后再切换分离模式。")
            return

        skip_vocal = self.chk_skip_vocal.isChecked() and mode_id == "lead_backing"
        missing = get_missing_models_for_mode(
            mode_id,
            self.models_dir,
            skip_vocal_extract=skip_vocal,
        )

        if not missing:
            self._selected_mode_id = mode_id
            self.refresh_model_readiness(auto_pick_if_needed=False)
            return

        can_pure_vocal_fallback = (
            mode_id == "lead_backing"
            and get_model_status("karaoke_anvuew", self.models_dir).is_ready
        )
        dlg = MissingModelsDialog(
            mode_spec=WORKFLOW_MODES[mode_id],
            missing_models=missing,
            can_use_pure_vocal_fallback=can_pure_vocal_fallback,
            parent=self,
        )
        choice = dlg.exec()
        if choice == MissingModelsDialog.ACTION_DOWNLOAD:
            self.request_download_models.emit([m.model_id for m in missing], mode_id)
        elif choice == MissingModelsDialog.ACTION_OPEN_CENTER:
            self.request_open_model_center.emit()
        elif choice == MissingModelsDialog.ACTION_PURE_VOCAL_SKIP:
            self.chk_skip_vocal.blockSignals(True)
            self.chk_skip_vocal.setChecked(True)
            self.chk_skip_vocal.blockSignals(False)
            self._selected_mode_id = "lead_backing"
            self.refresh_model_readiness(auto_pick_if_needed=False)

    def _on_skip_vocal_toggled(self, checked: bool) -> None:
        if not checked and self._selected_mode_id == "lead_backing":
            missing = get_missing_models_for_mode("lead_backing", self.models_dir, skip_vocal_extract=False)
            if missing:
                self.chk_skip_vocal.blockSignals(True)
                self.chk_skip_vocal.setChecked(True)
                self.chk_skip_vocal.blockSignals(False)
                dlg = MissingModelsDialog(
                    mode_spec=WORKFLOW_MODES["lead_backing"],
                    missing_models=missing,
                    can_use_pure_vocal_fallback=False,
                    parent=self,
                )
                choice = dlg.exec()
                if choice == MissingModelsDialog.ACTION_DOWNLOAD:
                    self.request_download_models.emit([m.model_id for m in missing], "lead_backing")
                elif choice == MissingModelsDialog.ACTION_OPEN_CENTER:
                    self.request_open_model_center.emit()
                return

        self.refresh_model_readiness(auto_pick_if_needed=False)

    def _set_hybrid_strategy(self, strategy: object) -> None:
        self._hybrid_strategy = str(strategy)
        self._update_flow_preview()

    def _set_output_format(self, fmt: object) -> None:
        self._output_format = str(fmt)

    def _set_overlap(self, overlap: object) -> None:
        self._overlap = int(overlap)

    def _update_contextual_options(self, *, animate: bool = True) -> None:
        mode = self._selected_mode_id
        spec = WORKFLOW_MODES.get(mode) if mode else None
        self.hybrid_panel.set_expanded(bool(spec and spec.supports_hybrid_strategy), animate=animate)
        self.pure_vocal_panel.set_expanded(bool(spec and spec.supports_pure_vocal_skip), animate=animate)
        self.merge_acc_panel.set_expanded(bool(spec and spec.supports_accompaniment_merge), animate=animate)
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(0, self.left_scroll.sync_content_width)
            QTimer.singleShot(210, self.left_scroll.sync_content_width)

    def _update_flow_preview(self) -> None:
        mode = self._selected_mode_id
        if not mode:
            self.flow_bar.set_nodes([("请先点选绿色“已就绪”模式，或点击橙色模式自动获取模型", False)])
            self.mode_desc_label.setText(
                "本地缺少模型的工作模式已带橙色提示，点选后即可一键自动下载或通过网盘导入。"
            )
            return

        spec = WORKFLOW_MODES[mode]
        self.mode_desc_label.setText(spec.description)

        nodes: List[Tuple[str, bool]] = [("原曲音频", False)]
        if mode == "vocal_inst":
            nodes.extend([("人声与伴奏模型", True), ("输出：人声、伴奏", False)])
        elif mode == "six_stem_direct":
            nodes.extend([("六轨乐器模型", True), ("输出：人声、贝斯、鼓组、吉他、钢琴、其他", False)])
        elif mode == "six_stem_hybrid":
            if self._hybrid_strategy == "cascade":
                nodes.extend(
                    [
                        ("1. 先剥离人声", True),
                        ("2. 拆纯伴奏五乐器", True),
                        ("输出：人声/伴奏 + 五乐器", False),
                    ]
                )
            else:
                nodes.extend(
                    [
                        ("并行：人声模型 + 六轨模型", True),
                        ("输出：高纯度人声/伴奏 + 五乐器", False),
                    ]
                )
        elif mode == "lead_backing":
            if self.chk_skip_vocal.isChecked():
                nodes.extend([("主唱与和声模型", True), ("输出：主唱干声、和声", False)])
            else:
                nodes.extend(
                    [
                        ("1. 提取人声", True),
                        ("2. 拆分主唱与和声", True),
                        ("输出：主唱、和声、伴奏", False),
                    ]
                )
        elif mode == "full_flagship":
            step3 = "3. 拆纯伴奏五乐器" if self._hybrid_strategy == "cascade" else "3. 并行拆五乐器"
            nodes.extend(
                [
                    ("1. 人声/伴奏", True),
                    ("2. 主唱/和声", True),
                    (step3, True),
                    ("共 9 轨输出", False),
                ]
            )

        self.flow_bar.set_nodes(nodes)

    # ================= 队列管理（含拖放与自动移出） =================

    def _browse_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_AUDIO_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择要分离的音频文件",
            str(self.base_dir),
            f"音频文件 ({exts});;所有文件 (*.*)",
        )
        if files:
            self._enqueue_paths([Path(f) for f in files])

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择包含音频的文件夹", str(self.base_dir))
        if folder:
            self._enqueue_paths([Path(folder)])

    def _enqueue_paths(self, raw_paths: List[Path]) -> None:
        if self._is_running:
            QMessageBox.information(self, "任务运行中", "分离任务运行期间暂不支持修改队列。")
            return

        new_files = collect_audio_files(raw_paths)
        if not new_files:
            QMessageBox.information(self, "未发现音频文件", "所选路径中没有受支持的音频格式文件。")
            return

        existing = set(self._queued_files)
        added = 0
        for p in new_files:
            if p not in existing:
                self._queued_files.append(p)
                existing.add(p)
                added += 1

        self._render_queue()
        if added > 0:
            self.append_log(f"[队列] 新增 {added} 首音频，当前队列共 {len(self._queued_files)} 首。")

    def _remove_selected_files(self) -> None:
        rows = sorted({idx.row() for idx in self.queue_list.selectedIndexes()}, reverse=True)
        for row in rows:
            if 0 <= row < len(self._queued_files):
                self._queued_files.pop(row)
        self._render_queue()

    def _clear_queue(self) -> None:
        self._queued_files.clear()
        self._render_queue()

    def _on_track_completed(self, finished_path: object) -> None:
        """每首音频分离成功后自动从待分离队列中移出，防止重复分离。"""
        target = Path(str(finished_path)).resolve()
        before = len(self._queued_files)
        self._queued_files = [p for p in self._queued_files if p.resolve() != target]
        if len(self._queued_files) != before:
            self._render_queue()
            self.append_log(f"[队列] 已自动移出完成曲目：{target.name}")

    def _render_queue(self) -> None:
        self.queue_list.clear()
        for path in self._queued_files:
            size_mb = path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0
            item = QListWidgetItem(f"{path.name}   —   {path.parent}   ({size_mb:.1f} MB)")
            item.setToolTip(str(path))
            self.queue_list.addItem(item)
        self.queue_count_pill.setText(f"待处理 {len(self._queued_files)} 首")

    def _browse_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择输出保存目录", self.output_dir_edit.text().strip())
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _open_output_dir(self) -> None:
        out_path = Path(self.output_dir_edit.text().strip() or (self.base_dir / "output"))
        out_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_path)))

    # ================= 分离执行控制 =================

    def is_running(self) -> bool:
        """返回当前是否正在执行音频分离作业。"""
        return self._is_running

    def _set_running_state(self, running: bool) -> None:
        self._is_running = running
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_add_files.setEnabled(not running)
        self.btn_add_folder.setEnabled(not running)
        self.btn_remove_sel.setEnabled(not running)
        self.btn_clear_queue.setEnabled(not running)
        self.queue_list.setAcceptDrops(not running)
        self.queue_card.setAcceptDrops(not running)
        self.activity_changed.emit(running)

    def _start_separation(self) -> None:
        if self._is_running:
            return

        if not self._selected_mode_id:
            QMessageBox.warning(
                self,
                "尚未选择可用模式",
                "请先点击左侧带绿色“已就绪”标志的分离模式；如果全部模式都提示缺失模型，请先下载或导入所需模型。",
            )
            return

        if not self._queued_files:
            QMessageBox.information(self, "队列为空", "请先将要分离的音频文件拖入右侧队列或点击添加按钮。")
            return

        skip_vocal = self.chk_skip_vocal.isChecked() and self._selected_mode_id == "lead_backing"
        missing = get_missing_models_for_mode(
            self._selected_mode_id,
            self.models_dir,
            skip_vocal_extract=skip_vocal,
        )
        if missing:
            self.refresh_model_readiness(auto_pick_if_needed=False)
            self._on_mode_card_clicked(self._selected_mode_id)
            return

        out_dir = Path(self.output_dir_edit.text().strip() or (self.base_dir / "output"))
        config = SeparationConfig(
            mode_id=self._selected_mode_id,
            input_files=tuple(self._queued_files),
            output_dir=out_dir,
            output_format=self._output_format,
            overlap=self._overlap,
            use_autocast=self.chk_autocast.isChecked(),
            low_vram_mode=self.chk_low_vram.isChecked(),
            hybrid_strategy=self._hybrid_strategy,
            skip_vocal_extract=skip_vocal,
            merge_accompaniment=self.chk_merge_acc.isChecked(),
            keep_debug_stems=self.chk_keep_debug.isChecked(),
        )

        self._runner = SeparationRunner(self.base_dir, self.models_dir)
        self._thread = QThread(self)
        self._worker = _SeparationWorker(self._runner, config)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.log_line.connect(self.append_log)
        self._worker.progress_changed.connect(self._on_progress_changed)
        self._worker.track_completed.connect(self._on_track_completed)
        self._worker.finished.connect(self._on_batch_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_worker)

        self.progress_bar.setAnimatedPercent(0, immediate=True)
        self.status_label.setText("正在加载模型与推理环境...")
        self._set_running_state(True)
        self._thread.start()

    def _stop_separation(self) -> None:
        if self._runner is not None and self._is_running:
            self.append_log("[系统] 正在中止当前推理任务，未完成的曲目将保留在队列中...")
            self.status_label.setText("正在停止当前任务...")
            self.btn_stop.setEnabled(False)
            self._runner.cancel()

    def _on_progress_changed(self, prog: BatchProgress) -> None:
        self.progress_bar.setAnimatedPercent(prog.overall_percent)
        self.status_label.setText(
            f"[{prog.track_index}/{prog.total_tracks}] {prog.track_name}  ·  "
            f"步骤 {prog.step_index}/{prog.total_steps}：{prog.stage_title}"
        )

    def _on_batch_finished(self, ok: bool, summary: str, _results: list) -> None:
        self._set_running_state(False)
        if ok:
            self.progress_bar.setAnimatedPercent(100)
            self.status_label.setText(summary)
            fade_in_widget(self.status_label, duration=200)
            QMessageBox.information(self, "分离完成", summary)
        else:
            if "中止" in summary:
                self.status_label.setText("任务已停止（未完成曲目已保留在队列）")
                self.append_log(f"[系统] {summary}")
            else:
                self.status_label.setText("分离遇到错误，请查看日志")
                self.append_log(f"[错误] {summary}")
                QMessageBox.critical(self, "分离失败", summary)

    def _cleanup_worker(self) -> None:
        self._set_running_state(False)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None
        self._runner = None

    def append_log(self, text: str) -> None:
        """向日志窗口追加一行文本并自动滚动到底部。"""
        self.log_console.appendPlainText(text)
        sb = self.log_console.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def shutdown(self) -> None:
        """关闭窗口前清理正在运行的推理进程。"""
        if self._runner is not None:
            self._runner.cancel()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
