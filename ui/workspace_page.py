"""分离与扒谱工作台主页面：古典乐谱分谱面板、五线谱曲单、硬件自适配与实时显存预估。"""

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
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.model_catalog import (
    MIDI_DIRECT_TARGET_ORDER,
    MIDI_STEM_EXPORT_ORDER,
    MIDI_TARGET_PROFILES,
    MODEL_SPECS,
    WORKFLOW_MODES,
    WORKFLOW_ORDER,
    get_missing_models_for_direct_midi,
    get_missing_models_for_midi_targets,
    get_missing_models_for_mode,
    get_model_status,
    get_stem_sota_routing_table,
)
from core.pipeline import (
    BatchProgress,
    DirectMidiConfig,
    HardwareInfo,
    SeparationCancelledError,
    SeparationConfig,
    SeparationRunner,
    SUPPORTED_AUDIO_EXTENSIONS,
    collect_audio_files,
    estimate_peak_vram,
    resolve_preset_parameters,
)
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import (
    AudioDropListWidget,
    CollapsiblePanel,
    EngravedInkButton,
    FileDropSectionCard,
    FlowLayout,
    MissingModelsDialog,
    PipelineFlowBar,
    SlidingSegmentedControl,
    SmoothProgressBar,
    VerticalScrollArea,
    WorkflowModeCard,
    build_folio_header,
    fade_in_widget,
    repolish,
)


class _SeparationWorker(QObject):
    """后台运行音频批量分离（及可选联动转 MIDI）任务的 Qt Worker。"""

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
            total_files = sum(len(r.generated_files) for r in results)
            midi_count = sum(
                1 for r in results for p in r.generated_files if p.suffix.lower() == ".mid"
            )
            midi_note = f"（含 {midi_count} 个 MIDI 乐谱）" if midi_count > 0 else ""
            self.finished.emit(
                True,
                f"已完成 {len(results)} 个音频文件的处理，共输出 {total_files} 个文件{midi_note}（已自动移出曲目单）。",
                results,
            )
        except SeparationCancelledError as exc:
            self.finished.emit(False, str(exc), [])
        except Exception as exc:
            self.finished.emit(False, str(exc), [])


class _DirectMidiWorker(QObject):
    """后台运行纯音频直转 MIDI 任务的 Qt Worker。"""

    log_line = Signal(str)
    progress_changed = Signal(object)  # BatchProgress
    track_completed = Signal(object)  # Path
    finished = Signal(bool, str, list)  # (ok, summary, results)

    def __init__(self, runner: SeparationRunner, config: DirectMidiConfig) -> None:
        super().__init__()
        self.runner = runner
        self.config = config

    def run(self) -> None:
        try:
            results = self.runner.run_direct_midi_batch(
                self.config,
                log_cb=lambda line: self.log_line.emit(line),
                progress_cb=lambda prog: self.progress_changed.emit(prog),
                track_done_cb=lambda tr: self.track_completed.emit(tr.input_file),
            )
            self.finished.emit(
                True,
                f"已完成 {len(results)} 个音频文件的 MIDI 乐谱转写（已自动移出曲目单）。",
                results,
            )
        except SeparationCancelledError as exc:
            self.finished.emit(False, str(exc), [])
        except Exception as exc:
            self.finished.emit(False, str(exc), [])


class WorkspacePage(QWidget):
    """音频分离与转 MIDI 扒谱一体主工作台界面（古典乐谱纸版）。"""

    request_download_models = Signal(list, str)  # (model_ids, unlock_mode_id)
    request_open_model_center = Signal()
    request_open_midi_editor = Signal(str, str)  # (midi_path, reference_audio_path)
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

        self._workflow_kind: str = "separate"  # "separate" | "midi_only"
        self._selected_mode_id: Optional[str] = None
        self._direct_midi_profile: str = "auto"
        self._hybrid_strategy: str = "parallel"
        self._output_format: str = "WAV"

        # 由硬件探测自动开启当前机器性能最强配置
        init_preset = hw_info.recommended_preset if hw_info.recommended_preset in ("max_perf", "balanced", "low_vram") else "balanced"
        preset_vals = resolve_preset_parameters(init_preset, hw_info)
        self._perf_preset: str = init_preset
        self._precision: str = str(preset_vals["precision"])
        self._segment_size_override: int = int(preset_vals["segment_size"])
        self._overlap: int = int(preset_vals["overlap"])
        self._muscriptor_variant: str = "auto"
        self._game_language: str = "auto"
        self._piano_pedal_mode: str = "bake"

        self._queued_files: List[Path] = []

        self._runner: Optional[SeparationRunner] = None
        self._thread: Optional[QThread] = None
        self._worker: Optional[QObject] = None
        self._is_running: bool = False
        self._applying_preset: bool = False

        self._mode_cards: Dict[str, WorkflowModeCard] = {}
        self._midi_target_checks: Dict[str, QCheckBox] = {}

        self._build_ui()
        self.refresh_model_readiness(auto_pick_if_needed=True)
        self._update_vram_estimate()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 10)
        root.setSpacing(8)

        # 本机尚无任何内置分离模型时展示羊皮纸淡黄铜虚线引导条
        self.empty_model_banner = QFrame()
        self.empty_model_banner.setObjectName("SectionCard")
        self.empty_model_banner.setStyleSheet(
            "QFrame#SectionCard { background-color: #F2ECE0; border: 1px dashed #7B633A; border-radius: 2px; }"
        )
        eb_layout = QHBoxLayout(self.empty_model_banner)
        eb_layout.setContentsMargins(14, 8, 14, 8)
        eb_layout.setSpacing(10)

        eb_label = QLabel(
            "本地尚未检测到音频分离权重（安装阶段已跳过阻塞下载）。"
            "可点选下方模式按需下载，或先切至「一键转 MIDI」使用「钢琴」单轨体验随包内置的 Transkun V2。"
        )
        eb_label.setWordWrap(True)
        eb_label.setFont(resolve_serif_font(9.5))
        eb_label.setStyleSheet(f"color: {PALETTE['ink_body']};")
        eb_layout.addWidget(eb_label, stretch=1)

        btn_quick_vocal = EngravedInkButton("下载人声/伴奏模型 (255MB)", hero=False)
        btn_quick_vocal.clicked.connect(
            lambda: self.request_download_models.emit(["leap_xe"], "vocal_inst")
        )
        eb_layout.addWidget(btn_quick_vocal)

        btn_go_center = QPushButton("前往网盘导入")
        btn_go_center.setObjectName("SecondaryButton")
        btn_go_center.clicked.connect(self.request_open_model_center.emit)
        eb_layout.addWidget(btn_go_center)

        self.empty_model_banner.setVisible(False)
        root.addWidget(self.empty_model_banner)

        # 主体左右分栏
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        left_scroll = self._build_left_panel()
        right_panel = self._build_right_panel()

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([530, 590])
        splitter.setStretchFactor(0, 46)
        splitter.setStretchFactor(1, 54)

        root.addWidget(splitter, stretch=1)

    def _build_left_panel(self) -> VerticalScrollArea:
        scroll = VerticalScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setMinimumWidth(365)
        self.left_scroll = scroll

        container = QWidget()
        container.setObjectName("ScrollContent")
        col = QVBoxLayout(container)
        col.setContentsMargins(0, 0, 6, 2)
        col.setSpacing(8)

        # ---- 工作方式切换尺：分轨+联动转谱 vs 纯音频直转 MIDI ----
        kind_wrap = QFrame()
        kind_wrap.setObjectName("SectionCard")
        kw_layout = QHBoxLayout(kind_wrap)
        kw_layout.setContentsMargins(10, 7, 10, 7)
        kw_layout.setSpacing(8)

        self.workflow_kind_selector = SlidingSegmentedControl(
            [
                ("separate", "Ⅰ. 分轨与联动扒谱"),
                ("midi_only", "Ⅱ. 一键转 MIDI 乐谱"),
            ],
            initial_value="separate",
            compact=True,
        )
        self.workflow_kind_selector.selection_changed.connect(self._set_workflow_kind)
        kw_layout.addWidget(self.workflow_kind_selector, stretch=1)
        col.addWidget(kind_wrap)

        # ---- 分谱卷 I：分离模式 / 直转目标 ----
        mode_card = QFrame()
        mode_card.setObjectName("SectionCard")
        mc_layout = QVBoxLayout(mode_card)
        mc_layout.setContentsMargins(12, 8, 12, 9)
        mc_layout.setSpacing(5)

        # A. 5 种分离模式子容器
        self.sep_modes_container = QWidget()
        sm_layout = QVBoxLayout(self.sep_modes_container)
        sm_layout.setContentsMargins(0, 0, 0, 0)
        sm_layout.setSpacing(5)
        sm_layout.addLayout(build_folio_header("I. 分离模式选择", "保留全部 5 种 SOTA 分层工作流"))

        for mode_id in WORKFLOW_ORDER:
            card = WorkflowModeCard(WORKFLOW_MODES[mode_id])
            card.clicked.connect(self._on_mode_card_clicked)
            self._mode_cards[mode_id] = card
            sm_layout.addWidget(card)
        mc_layout.addWidget(self.sep_modes_container)

        # B. 一键转 MIDI 目标乐器与各轨 SOTA 自动路由子容器
        self.direct_midi_container = QWidget()
        dm_layout = QVBoxLayout(self.direct_midi_container)
        dm_layout.setContentsMargins(0, 0, 0, 0)
        dm_layout.setSpacing(6)
        dm_layout.addLayout(build_folio_header("I. 一键转 MIDI 目标乐器", "全曲走各轨 SOTA · 单轨直通专精"))

        dm_hint = QLabel("输入完整歌曲请选「全曲一键SOTA」（自动分轨后各走最佳模型）；单乐器音频请点选对应乐器：")
        dm_hint.setObjectName("MutedHint")
        dm_hint.setFont(resolve_serif_font(9.0))
        dm_hint.setWordWrap(True)
        dm_hint.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        dm_layout.addWidget(dm_hint)

        self.direct_target_selector = SlidingSegmentedControl(
            [
                ("auto", "全曲一键SOTA"),
                ("piano", "钢琴"),
                ("drums", "鼓组"),
                ("vocals", "人声"),
                ("guitar", "吉他"),
                ("bass", "贝斯"),
            ],
            initial_value="auto",
            compact=True,
        )
        self.direct_target_selector.selection_changed.connect(self._set_direct_midi_profile)
        dm_layout.addWidget(self.direct_target_selector)

        status_wrap = QWidget()
        status_flow = FlowLayout(status_wrap, margin=0, h_spacing=8, v_spacing=4)
        self.direct_profile_title = QLabel("")
        self.direct_profile_title.setFont(resolve_serif_font(9.5, bold=True))
        self.direct_profile_title.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        self.direct_profile_title.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        status_flow.addWidget(self.direct_profile_title)

        self.direct_profile_status = QLabel("检测中...")
        self.direct_profile_status.setObjectName("BadgeMuted")
        self.direct_profile_status.setFont(resolve_serif_font(8.8))
        self.direct_profile_status.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        status_flow.addWidget(self.direct_profile_status)
        dm_layout.addWidget(status_wrap)

        # 全曲自动 SOTA 路由对照卡（明确标注每个音轨各自的最佳模型）
        self.direct_sota_route_card = QFrame()
        self.direct_sota_route_card.setObjectName("VramBanner")
        sr_layout = QVBoxLayout(self.direct_sota_route_card)
        sr_layout.setContentsMargins(10, 6, 10, 6)
        sr_layout.setSpacing(4)

        self.direct_sota_route_label = QLabel("")
        self.direct_sota_route_label.setObjectName("MutedHint")
        self.direct_sota_route_label.setFont(resolve_serif_font(8.8))
        self.direct_sota_route_label.setWordWrap(True)
        self.direct_sota_route_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        sr_layout.addWidget(self.direct_sota_route_label)

        self.chk_direct_keep_stems = QCheckBox("同时保留分离音频分轨（不勾选仅导 MIDI）")
        self.chk_direct_keep_stems.setChecked(False)
        self.chk_direct_keep_stems.setFont(resolve_serif_font(8.7))
        sr_layout.addWidget(self.chk_direct_keep_stems)

        self.chk_direct_skip_sep = QCheckBox("跳过分轨，仅用 MuScriptor 单模型直扒整曲")
        self.chk_direct_skip_sep.setChecked(False)
        self.chk_direct_skip_sep.setFont(resolve_serif_font(8.7))
        self.chk_direct_skip_sep.toggled.connect(self._on_direct_skip_sep_toggled)
        sr_layout.addWidget(self.chk_direct_skip_sep)

        dm_layout.addWidget(self.direct_sota_route_card)

        self.direct_midi_container.setVisible(False)
        mc_layout.addWidget(self.direct_midi_container)

        # 流程预览条 + 当前说明
        self.flow_bar = PipelineFlowBar()
        mc_layout.addWidget(self.flow_bar)

        self.mode_desc_label = QLabel("")
        self.mode_desc_label.setObjectName("MutedHint")
        self.mode_desc_label.setFont(resolve_serif_font(9.1))
        self.mode_desc_label.setWordWrap(True)
        mc_layout.addWidget(self.mode_desc_label)

        col.addWidget(mode_card)

        # ---- 分谱卷 II：策略、性能预设与显存控制 ----
        opts_card = QFrame()
        opts_card.setObjectName("SectionCard")
        oc_layout = QVBoxLayout(opts_card)
        oc_layout.setContentsMargins(12, 8, 12, 9)
        oc_layout.setSpacing(6)

        oc_layout.addLayout(build_folio_header("II. 策略、算力与导出", "自动最强 · 实时显存预估"))

        # 1. 上下文动态分离策略抽屉
        self.hybrid_panel = CollapsiblePanel()
        hb_layout = QVBoxLayout(self.hybrid_panel)
        hb_layout.setContentsMargins(0, 0, 0, 2)
        hb_layout.setSpacing(5)

        hb_lbl = QLabel("人声与五轨乐器组合方式：")
        hb_lbl.setObjectName("MutedHint")
        hb_lbl.setFont(resolve_serif_font(9.2))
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

        self.pure_vocal_panel = CollapsiblePanel()
        pv_layout = QVBoxLayout(self.pure_vocal_panel)
        pv_layout.setContentsMargins(0, 0, 0, 2)
        self.chk_skip_vocal = QCheckBox("输入音频已是纯人声（跳过伴奏提取，直接拆主唱与和声）")
        self.chk_skip_vocal.toggled.connect(self._on_skip_vocal_toggled)
        pv_layout.addWidget(self.chk_skip_vocal)
        oc_layout.addWidget(self.pure_vocal_panel)

        self.merge_acc_panel = CollapsiblePanel()
        ma_layout = QVBoxLayout(self.merge_acc_panel)
        ma_layout.setContentsMargins(0, 0, 0, 2)
        self.chk_merge_acc = QCheckBox("额外将 5 条乐器轨合成为纯伴奏总轨 (Instrumental_Merged)")
        self.chk_merge_acc.setChecked(True)
        ma_layout.addWidget(self.chk_merge_acc)
        oc_layout.addWidget(self.merge_acc_panel)

        # 2. 联动转 MIDI 乐谱导出开关与抽屉（仅在分轨模式显示）
        self.midi_link_section = QWidget()
        mls_layout = QVBoxLayout(self.midi_link_section)
        mls_layout.setContentsMargins(0, 0, 0, 0)
        mls_layout.setSpacing(4)

        self.chk_export_midi = QCheckBox("分离完成后同步导出各轨 MIDI 乐谱（3 专精 + 1 通用混血）")
        self.chk_export_midi.setFont(resolve_serif_font(9.3, bold=True))
        self.chk_export_midi.toggled.connect(self._on_export_midi_toggled)
        mls_layout.addWidget(self.chk_export_midi)

        self.midi_options_panel = CollapsiblePanel()
        mo_layout = QVBoxLayout(self.midi_options_panel)
        mo_layout.setContentsMargins(8, 4, 4, 4)
        mo_layout.setSpacing(5)

        targets_wrap = QWidget()
        targets_flow = FlowLayout(targets_wrap, margin=0, h_spacing=10, v_spacing=4)
        target_labels = {
            "vocals": "人声 (GAME · 最佳)",
            "piano": "钢琴 (Transkun V2 · 最佳)",
            "drums": "鼓组 (ADTOF · 最佳)",
            "guitar": "吉他 (MuScriptor · 最佳)",
            "bass": "贝斯 (MuScriptor · 最佳)",
            "other": "其他/伴奏 (MuScriptor)",
        }
        for tid in MIDI_STEM_EXPORT_ORDER:
            chk = QCheckBox(target_labels[tid])
            chk.setChecked(tid in ("vocals", "piano", "drums", "guitar", "bass"))
            chk.toggled.connect(self._on_midi_option_changed)
            self._midi_target_checks[tid] = chk
            targets_flow.addWidget(chk)
        mo_layout.addWidget(targets_wrap)

        self.chk_merge_midi = QCheckBox("同步合成多轨总谱 MIDI (*_Full_Score.mid)")
        self.chk_merge_midi.setChecked(True)
        mo_layout.addWidget(self.chk_merge_midi)

        self.midi_readiness_hint = QLabel("")
        self.midi_readiness_hint.setObjectName("LicenseNotice")
        self.midi_readiness_hint.setFont(resolve_serif_font(8.8))
        self.midi_readiness_hint.setWordWrap(True)
        mo_layout.addWidget(self.midi_readiness_hint)

        mls_layout.addWidget(self.midi_options_panel)
        oc_layout.addWidget(self.midi_link_section)

        # 3. 音频输出格式（分轨模式下可见）
        self.format_row_wrap = QWidget()
        fmt_flow = FlowLayout(self.format_row_wrap, margin=0, h_spacing=8, v_spacing=4)
        fmt_lbl = QLabel("音频格式")
        fmt_lbl.setObjectName("ParamLabel")
        fmt_lbl.setFont(resolve_serif_font(9.5, title=True, bold=True))
        fmt_flow.addWidget(fmt_lbl)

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
        fmt_flow.addWidget(self.format_selector)
        oc_layout.addWidget(self.format_row_wrap)

        # 4. 简洁三档性能预设（日常直接点选，不乱）
        preset_wrap = QWidget()
        preset_flow = FlowLayout(preset_wrap, margin=0, h_spacing=8, v_spacing=4)
        preset_lbl = QLabel("算力预设")
        preset_lbl.setObjectName("ParamLabel")
        preset_lbl.setFont(resolve_serif_font(9.5, title=True, bold=True))
        preset_flow.addWidget(preset_lbl)

        self.perf_preset_selector = SlidingSegmentedControl(
            [
                ("max_perf", "自动最强"),
                ("balanced", "均衡"),
                ("low_vram", "省显存"),
            ],
            initial_value=self._perf_preset,
            compact=True,
        )
        self.perf_preset_selector.selection_changed.connect(self._on_preset_selected)
        preset_flow.addWidget(self.perf_preset_selector)
        oc_layout.addWidget(preset_wrap)

        # 5. 实时显存预估印记条
        vram_banner = QFrame()
        vram_banner.setObjectName("VramBanner")
        vb_layout = QHBoxLayout(vram_banner)
        vb_layout.setContentsMargins(10, 6, 10, 6)
        self.vram_estimate_label = QLabel("预计峰值显存计算中...")
        self.vram_estimate_label.setObjectName("VramOk")
        self.vram_estimate_label.setFont(resolve_serif_font(9.0, bold=True))
        self.vram_estimate_label.setWordWrap(True)
        vb_layout.addWidget(self.vram_estimate_label)
        oc_layout.addWidget(vram_banner)

        # 6. 可折叠高级推理微调抽屉（默认收起，保持页面清爽）
        self.btn_advanced_toggle = QPushButton("▸ 高级推理微调（精度 · 分段 · 精细度 · 乐谱规模）")
        self.btn_advanced_toggle.setObjectName("DrawerToggle")
        self.btn_advanced_toggle.setCheckable(True)
        self.btn_advanced_toggle.setChecked(False)
        self.btn_advanced_toggle.toggled.connect(self._on_advanced_toggled)
        oc_layout.addWidget(self.btn_advanced_toggle)

        self.advanced_drawer = CollapsiblePanel()
        adv_layout = QVBoxLayout(self.advanced_drawer)
        adv_layout.setContentsMargins(6, 4, 4, 4)
        adv_layout.setSpacing(6)

        # 精度切换（Ampere/Ada/Blackwell 支持 BF16，Turing 支持 FP16）
        prec_wrap = QWidget()
        prec_flow = FlowLayout(prec_wrap, margin=0, h_spacing=8, v_spacing=4)
        prec_lbl = QLabel("推理精度")
        prec_lbl.setObjectName("ParamLabel")
        prec_lbl.setFont(resolve_serif_font(9.2, title=True, bold=True))
        prec_flow.addWidget(prec_lbl)

        disabled_prec = []
        if not self.hw_info.supports_bf16:
            disabled_prec.append("BF16")
        if not self.hw_info.supports_fp16:
            disabled_prec.append("FP16")
        self.precision_selector = SlidingSegmentedControl(
            [
                ("BF16", "BF16"),
                ("FP16", "FP16"),
                ("FP32", "FP32"),
            ],
            initial_value=self._precision,
            compact=True,
            disabled_values=disabled_prec,
        )
        self.precision_selector.setToolTip(
            "Ampere/Ada/Blackwell 显卡优先 BF16；Turing 显卡自动使用 FP16；纯 CPU 使用 FP32"
        )
        self.precision_selector.selection_changed.connect(self._on_precision_changed)
        prec_flow.addWidget(self.precision_selector)
        adv_layout.addWidget(prec_wrap)

        # 分段尺寸 Override
        seg_wrap = QWidget()
        seg_flow = FlowLayout(seg_wrap, margin=0, h_spacing=8, v_spacing=4)
        seg_lbl = QLabel("分轨分段")
        seg_lbl.setObjectName("ParamLabel")
        seg_lbl.setFont(resolve_serif_font(9.2, title=True, bold=True))
        seg_flow.addWidget(seg_lbl)

        self.segment_selector = SlidingSegmentedControl(
            [
                (0, "原生大窗"),
                (1024, "1024"),
                (512, "512 省显存"),
            ],
            initial_value=self._segment_size_override,
            compact=True,
        )
        self.segment_selector.selection_changed.connect(self._on_segment_changed)
        seg_flow.addWidget(self.segment_selector)
        adv_layout.addWidget(seg_wrap)

        # Overlap 精细度
        ov_wrap = QWidget()
        ov_flow = FlowLayout(ov_wrap, margin=0, h_spacing=8, v_spacing=4)
        ov_lbl = QLabel("重叠精细")
        ov_lbl.setObjectName("ParamLabel")
        ov_lbl.setFont(resolve_serif_font(9.2, title=True, bold=True))
        ov_flow.addWidget(ov_lbl)

        self.overlap_selector = SlidingSegmentedControl(
            [
                (2, "2 · 快"),
                (4, "4 · 均"),
                (8, "8 · 精"),
            ],
            initial_value=self._overlap,
            compact=True,
        )
        self.overlap_selector.selection_changed.connect(self._set_overlap)
        ov_flow.addWidget(self.overlap_selector)
        adv_layout.addWidget(ov_wrap)

        # MuScriptor 模型规模档位
        mus_wrap = QWidget()
        mus_flow = FlowLayout(mus_wrap, margin=0, h_spacing=8, v_spacing=4)
        mus_lbl = QLabel("多乐器规模")
        mus_lbl.setObjectName("ParamLabel")
        mus_lbl.setFont(resolve_serif_font(9.2, title=True, bold=True))
        mus_flow.addWidget(mus_lbl)

        self.muscriptor_selector = SlidingSegmentedControl(
            [
                ("auto", "自动"),
                ("small", "Small"),
                ("medium", "Medium"),
                ("large", "Large"),
            ],
            initial_value="auto",
            compact=True,
        )
        self.muscriptor_selector.selection_changed.connect(self._on_muscriptor_variant_changed)
        mus_flow.addWidget(self.muscriptor_selector)
        adv_layout.addWidget(mus_wrap)

        # GAME 人声语种提示
        lang_wrap = QWidget()
        lang_flow = FlowLayout(lang_wrap, margin=0, h_spacing=8, v_spacing=4)
        lang_lbl = QLabel("人声语种")
        lang_lbl.setObjectName("ParamLabel")
        lang_lbl.setFont(resolve_serif_font(9.2, title=True, bold=True))
        lang_flow.addWidget(lang_lbl)

        self.game_lang_selector = SlidingSegmentedControl(
            [
                ("auto", "自动"),
                ("zh", "中文"),
                ("yue", "粤语"),
                ("ja", "日语"),
                ("en", "英语"),
            ],
            initial_value="auto",
            compact=True,
        )
        self.game_lang_selector.selection_changed.connect(lambda v: setattr(self, "_game_language", str(v)))
        lang_flow.addWidget(self.game_lang_selector)
        adv_layout.addWidget(lang_wrap)

        # 钢琴延音导出策略（通用饱满时值 vs 专业踏板 CC64 分离）
        pedal_wrap = QWidget()
        pedal_flow = FlowLayout(pedal_wrap, margin=0, h_spacing=8, v_spacing=4)
        pedal_lbl = QLabel("钢琴延音")
        pedal_lbl.setObjectName("ParamLabel")
        pedal_lbl.setFont(resolve_serif_font(9.2, title=True, bold=True))
        pedal_flow.addWidget(pedal_lbl)

        self.piano_pedal_selector = SlidingSegmentedControl(
            [
                ("bake", "通用饱满时值"),
                ("preserve_cc64", "专业踏板 (CC64)"),
            ],
            initial_value="bake",
            compact=True,
        )
        self.piano_pedal_selector.setToolTip(
            "通用饱满时值（推荐）：自动将延音踏板融合进音符长度并防止同音重叠，兼容所有播放器与打谱软件；\n"
            "专业踏板 (CC64)：保留原始手指离键与 CC64 延音曲线，适合 Pianoteq / Kontakt 等拟真钢琴音源。"
        )
        self.piano_pedal_selector.selection_changed.connect(lambda v: setattr(self, "_piano_pedal_mode", str(v)))
        pedal_flow.addWidget(self.piano_pedal_selector)
        adv_layout.addWidget(pedal_wrap)

        # 兼容保留隐式状态复选框，并与精度/分段滑块保持双向同步
        compat_wrap = QWidget()
        compat_flow = FlowLayout(compat_wrap, margin=0, h_spacing=12, v_spacing=2)
        self.chk_autocast = QCheckBox("混合精度加速 (Autocast)")
        self.chk_autocast.setChecked(self._precision in ("BF16", "FP16") and self.hw_info.cuda_available)
        self.chk_autocast.setEnabled(self.hw_info.cuda_available)
        self.chk_autocast.toggled.connect(self._on_compat_autocast_toggled)

        self.chk_low_vram = QCheckBox("低显存分段 (512)")
        self.chk_low_vram.setChecked(self._segment_size_override == 512)
        self.chk_low_vram.setEnabled(self.hw_info.cuda_available)
        self.chk_low_vram.toggled.connect(self._on_compat_low_vram_toggled)

        compat_flow.addWidget(self.chk_autocast)
        compat_flow.addWidget(self.chk_low_vram)
        adv_layout.addWidget(compat_wrap)

        oc_layout.addWidget(self.advanced_drawer)

        col.addWidget(opts_card)
        col.addStretch()

        scroll.setWidget(container)
        return scroll

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(340)
        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 0, 0, 0)
        col.setSpacing(10)

        # ---- 分谱卷 III：待处理曲目单（五线谱手稿拖放区） ----
        self.queue_card = FileDropSectionCard()
        self.queue_card.paths_dropped.connect(self._enqueue_paths)
        qc_layout = QVBoxLayout(self.queue_card)
        qc_layout.setContentsMargins(14, 10, 14, 11)
        qc_layout.setSpacing(8)

        self.queue_count_pill = QLabel("待处理 0 首 · 完成后自动移出")
        self.queue_count_pill.setObjectName("FaintHint")
        self.queue_count_pill.setFont(resolve_serif_font(9.0))
        self.queue_count_pill.setToolTip("每首处理完成后会自动从曲目单中移出")
        qc_layout.addLayout(build_folio_header("III. 待处理曲目单", right_widget=self.queue_count_pill))

        q_top_wrap = QWidget()
        q_top_flow = FlowLayout(q_top_wrap, margin=0, h_spacing=6, v_spacing=6)

        self.btn_add_files = QPushButton("+ 添加音频文件")
        self.btn_add_files.setObjectName("SecondaryButton")
        self.btn_add_files.clicked.connect(self._browse_files)
        q_top_flow.addWidget(self.btn_add_files)

        self.btn_add_folder = QPushButton("+ 添加文件夹")
        self.btn_add_folder.setObjectName("SecondaryButton")
        self.btn_add_folder.clicked.connect(self._browse_folder)
        q_top_flow.addWidget(self.btn_add_folder)

        self.btn_remove_sel = QPushButton("移除选中")
        self.btn_remove_sel.setObjectName("SecondaryButton")
        self.btn_remove_sel.clicked.connect(self._remove_selected_files)
        q_top_flow.addWidget(self.btn_remove_sel)

        self.btn_clear_queue = QPushButton("清空曲目")
        self.btn_clear_queue.setObjectName("SecondaryButton")
        self.btn_clear_queue.clicked.connect(self._clear_queue)
        q_top_flow.addWidget(self.btn_clear_queue)

        qc_layout.addWidget(q_top_wrap)

        self.queue_list = AudioDropListWidget()
        self.queue_list.setMinimumHeight(140)
        self.queue_list.paths_dropped.connect(self._enqueue_paths)
        qc_layout.addWidget(self.queue_list, stretch=1)

        col.addWidget(self.queue_card, stretch=4)

        # ---- 成谱目录、雕版黑金主按钮与钢笔进度槽 ----
        run_card = QFrame()
        run_card.setObjectName("SectionCard")
        rc_layout = QVBoxLayout(run_card)
        rc_layout.setContentsMargins(14, 10, 14, 11)
        rc_layout.setSpacing(8)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_lbl = QLabel("成谱目录")
        out_lbl.setObjectName("ParamLabel")
        out_lbl.setFont(resolve_serif_font(9.6, title=True, bold=True))
        out_lbl.setMinimumWidth(60)
        out_row.addWidget(out_lbl)

        self.output_dir_edit = QLineEdit(str((self.base_dir / "output").resolve()))
        out_row.addWidget(self.output_dir_edit, stretch=1)

        btn_pick_out = QPushButton("浏览")
        btn_pick_out.setObjectName("SecondaryButton")
        btn_pick_out.clicked.connect(self._browse_output_dir)
        out_row.addWidget(btn_pick_out)

        btn_open_out = QPushButton("打开目录")
        btn_open_out.setObjectName("SecondaryButton")
        btn_open_out.clicked.connect(self._open_output_dir)
        out_row.addWidget(btn_open_out)

        self.btn_open_midi_editor = QPushButton("校谱试听")
        self.btn_open_midi_editor.setObjectName("SecondaryButton")
        self.btn_open_midi_editor.setToolTip("打开 GPU 加速 MIDI 校谱试听台预览或快速修音")
        self.btn_open_midi_editor.clicked.connect(self._open_last_midi_in_editor)
        out_row.addWidget(self.btn_open_midi_editor)
        rc_layout.addLayout(out_row)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        cta_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.btn_start = EngravedInkButton("开始音轨分离提取", hero=True)
        self.btn_start.clicked.connect(self._start_separation)
        cta_row.addWidget(self.btn_start, stretch=1)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setFixedHeight(44)
        self.btn_stop.setMinimumWidth(78)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_separation)
        cta_row.addWidget(self.btn_stop)

        rc_layout.addLayout(cta_row)

        self.progress_bar = SmoothProgressBar()
        rc_layout.addWidget(self.progress_bar)

        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        self.status_label = QLabel("纸面就绪：选择工作模式并添加待处理音频")
        self.status_label.setObjectName("MutedHint")
        self.status_label.setFont(resolve_serif_font(9.2))
        status_row.addWidget(self.status_label, stretch=1)

        self.status_pct_label = QLabel("0%")
        self.status_pct_label.setObjectName("MutedHint")
        self.status_pct_label.setStyleSheet("font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 11.5px;")
        status_row.addWidget(self.status_pct_label)
        rc_layout.addLayout(status_row)

        col.addWidget(run_card)

        # ---- 分谱卷 IV：制谱手记 ----
        log_card = QFrame()
        log_card.setObjectName("SectionCard")
        lc_layout = QVBoxLayout(log_card)
        lc_layout.setContentsMargins(14, 10, 14, 11)
        lc_layout.setSpacing(7)

        btn_clear_log = QPushButton("清页")
        btn_clear_log.setObjectName("SecondaryButton")
        btn_clear_log.setStyleSheet("padding: 2px 10px; font-size: 11.5px;")
        btn_clear_log.clicked.connect(lambda: self.log_console.clear())
        lc_layout.addLayout(build_folio_header("IV. 工作日志", right_widget=btn_clear_log))

        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(3000)
        self.log_console.setMinimumHeight(110)
        lc_layout.addWidget(self.log_console, stretch=1)

        col.addWidget(log_card, stretch=3)
        return panel

    # ================= 模型就绪检测、模式门控与算力显存联动 =================

    def _set_workflow_kind(self, kind: object) -> None:
        if self._is_running:
            self.workflow_kind_selector.set_current_value(self._workflow_kind, emit=False, animate=False)
            QMessageBox.information(self, "任务运行中", "请先等待或停止当前任务后再切换工作方式。")
            return
        self._workflow_kind = str(kind)
        is_sep = self._workflow_kind == "separate"
        self.sep_modes_container.setVisible(is_sep)
        self.direct_midi_container.setVisible(not is_sep)
        self.midi_link_section.setVisible(is_sep)
        self.format_row_wrap.setVisible(is_sep)

        self.refresh_model_readiness(auto_pick_if_needed=False, animate_context=False)
        self._update_cta_label()
        self._update_vram_estimate()
        if hasattr(self, "left_scroll"):
            self.left_scroll.sync_content_width()
            QTimer.singleShot(0, self.left_scroll.sync_content_width)

    def _set_direct_midi_profile(self, profile: object) -> None:
        self._direct_midi_profile = str(profile)
        self._refresh_direct_midi_status()
        self._update_flow_preview()
        self._update_vram_estimate()
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(0, self.left_scroll.sync_content_width)

    def _on_direct_skip_sep_toggled(self, _checked: bool) -> None:
        self._refresh_direct_midi_status()
        self._update_flow_preview()
        self._update_vram_estimate()

    def _refresh_direct_midi_status(self) -> None:
        prof = MIDI_TARGET_PROFILES[self._direct_midi_profile]
        is_auto = self._direct_midi_profile == "auto"
        skip_sep = self.chk_direct_skip_sep.isChecked() if is_auto else False
        self.direct_sota_route_card.setVisible(is_auto)
        self.chk_direct_keep_stems.setVisible(is_auto and not skip_sep)

        if is_auto and skip_sep:
            self.direct_profile_title.setText("全曲快速直扒 · MuScriptor 单模型兜底（跳过分轨）")
        else:
            self.direct_profile_title.setText(f"{prof.title}")

        if is_auto:
            route_rows = get_stem_sota_routing_table(
                self.models_dir,
                muscriptor_variant=self._muscriptor_variant,
            )
            short_map = {
                "钢琴轨": "钢琴→Transkun V2",
                "鼓组轨": "鼓组→ADTOF",
                "人声轨": "人声→GAME",
                "吉他/贝斯/其他": "吉他/贝斯→MuScriptor",
            }
            route_items = [
                f"{'✓' if ok else '○'} {short_map.get(stem, f'{stem}→{model_name}')}"
                for stem, model_name, ok in route_rows
            ]
            line_a = "  ·  ".join(route_items[:2])
            line_b = "  ·  ".join(route_items[2:])
            sep_ok = not get_missing_models_for_mode("six_stem_hybrid", self.models_dir)
            sep_tag = "✓ 六轨分离 (Leap Xe + SW-Fixed)" if sep_ok else "○ 需分轨模型 (Leap Xe + SW-Fixed)"
            self.direct_sota_route_label.setText(
                f"<b>各轨 SOTA 路由：</b>{sep_tag}<br/>{line_a}<br/>{line_b}"
            )

        missing = get_missing_models_for_direct_midi(
            self._direct_midi_profile,
            self.models_dir,
            skip_separation=skip_sep,
            muscriptor_variant=self._muscriptor_variant,
            recommended_muscriptor=f"muscriptor_{self.hw_info.recommended_muscriptor_variant}",
        )
        if not missing:
            self.direct_profile_status.setText("✓ 模型已就绪")
            self.direct_profile_status.setObjectName("BadgeReady")
        else:
            if len(missing) == 1:
                self.direct_profile_status.setText(f"需获取 {missing[0].short_name}")
            else:
                self.direct_profile_status.setText(f"需补齐 {len(missing)} 项模型")
            self.direct_profile_status.setObjectName("BadgeMissing")
        repolish(self.direct_profile_status)

    def _selected_midi_targets(self) -> Tuple[str, ...]:
        selected = tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if self._midi_target_checks[tid].isChecked())
        return selected or ("vocals", "piano", "drums")

    def _effective_midi_targets_for_mode(self) -> Tuple[str, ...]:
        """按当前所选分离模式过滤实际会触发转 MIDI 的轨道集合。"""
        selected = set(self._selected_midi_targets())
        if self._selected_mode_id == "vocal_inst":
            filtered = selected & {"vocals", "other"}
            return tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if tid in filtered)
        if self._selected_mode_id == "lead_backing":
            allowed = {"vocals"} if self.chk_skip_vocal.isChecked() else {"vocals", "other"}
            filtered = selected & allowed
            return tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if tid in filtered)
        return tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if tid in selected)

    def _on_export_midi_toggled(self, checked: bool) -> None:
        self.midi_options_panel.set_expanded(checked, animate=self.isVisible())
        self._refresh_midi_readiness_hint()
        self._update_cta_label()
        self._update_flow_preview()
        self._update_vram_estimate()
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(230, self.left_scroll.sync_content_width)

    def _on_midi_option_changed(self, _checked: bool = False) -> None:
        self._refresh_midi_readiness_hint()
        self._update_vram_estimate()

    def _refresh_midi_readiness_hint(self) -> None:
        targets = self._effective_midi_targets_for_mode()
        if not targets:
            self.midi_readiness_hint.setText("⚠ 当前两轨/人声分离模式仅产出人声或伴奏，请勾选「人声」或「其他/伴奏」或切至六轨模式。")
            self.midi_readiness_hint.setObjectName("LicenseNotice")
            repolish(self.midi_readiness_hint)
            return
        missing = get_missing_models_for_midi_targets(
            targets,
            self.models_dir,
            muscriptor_variant=self._muscriptor_variant,
            recommended_muscriptor=f"muscriptor_{self.hw_info.recommended_muscriptor_variant}",
        )
        if not missing:
            self.midi_readiness_hint.setText("✓ 所选转谱轨道对应模型均已就绪。")
            self.midi_readiness_hint.setObjectName("LicenseNoticeMuted")
        else:
            names = "、".join(m.short_name for m in missing)
            self.midi_readiness_hint.setText(f"⚠ 尚缺转谱模型：{names}（开始时将弹窗引导一键补齐）。")
            self.midi_readiness_hint.setObjectName("LicenseNotice")
        repolish(self.midi_readiness_hint)

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.btn_advanced_toggle.setText(
            ("▾ " if checked else "▸ ") + "高级推理微调（精度 · 分段 · 精细度 · 乐谱规模）"
        )
        self.advanced_drawer.set_expanded(checked, animate=self.isVisible())
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(0, self.left_scroll.sync_content_width)
            QTimer.singleShot(230, self.left_scroll.sync_content_width)

    def _on_preset_selected(self, preset: object) -> None:
        self._perf_preset = str(preset)
        vals = resolve_preset_parameters(self._perf_preset, self.hw_info)
        self._applying_preset = True
        try:
            self._precision = str(vals["precision"])
            self._segment_size_override = int(vals["segment_size"])
            self._overlap = int(vals["overlap"])
            self.precision_selector.set_current_value(self._precision, emit=False, animate=True)
            self.segment_selector.set_current_value(self._segment_size_override, emit=False, animate=True)
            self.overlap_selector.set_current_value(self._overlap, emit=False, animate=True)

            self.chk_autocast.blockSignals(True)
            self.chk_autocast.setChecked(self._precision in ("BF16", "FP16") and self.hw_info.cuda_available)
            self.chk_autocast.blockSignals(False)

            self.chk_low_vram.blockSignals(True)
            self.chk_low_vram.setChecked(self._segment_size_override == 512)
            self.chk_low_vram.blockSignals(False)
        finally:
            self._applying_preset = False
        self._update_vram_estimate()

    def _on_precision_changed(self, prec: object) -> None:
        self._precision = str(prec)
        self.chk_autocast.blockSignals(True)
        self.chk_autocast.setChecked(self._precision in ("BF16", "FP16") and self.hw_info.cuda_available)
        self.chk_autocast.blockSignals(False)
        self._update_vram_estimate()

    def _on_segment_changed(self, seg: object) -> None:
        self._segment_size_override = int(seg)
        self.chk_low_vram.blockSignals(True)
        self.chk_low_vram.setChecked(self._segment_size_override == 512)
        self.chk_low_vram.blockSignals(False)
        self._update_vram_estimate()

    def _on_compat_autocast_toggled(self, checked: bool) -> None:
        if self._applying_preset:
            return
        if checked:
            target = self.hw_info.recommended_precision if self.hw_info.recommended_precision in ("BF16", "FP16") else "FP16"
        else:
            target = "FP32"
        self._precision = target
        self.precision_selector.set_current_value(target, emit=False, animate=True)
        self._update_vram_estimate()

    def _on_compat_low_vram_toggled(self, checked: bool) -> None:
        if self._applying_preset:
            return
        self._segment_size_override = 512 if checked else 0
        self.segment_selector.set_current_value(self._segment_size_override, emit=False, animate=True)
        self._update_vram_estimate()

    def _on_muscriptor_variant_changed(self, variant: object) -> None:
        self._muscriptor_variant = str(variant)
        self._refresh_midi_readiness_hint()
        self._refresh_direct_midi_status()
        self._update_vram_estimate()

    def _update_cta_label(self) -> None:
        if self._is_running:
            return
        if self._workflow_kind == "midi_only":
            self.btn_start.setText("开始转写 MIDI 乐谱")
        elif self.chk_export_midi.isChecked():
            self.btn_start.setText("开始分离并转写 MIDI")
        else:
            self.btn_start.setText("开始音轨分离提取")

    def _update_vram_estimate(self) -> None:
        est = estimate_peak_vram(
            self.hw_info,
            workflow_kind=self._workflow_kind,
            mode_id=self._selected_mode_id,
            skip_vocal_extract=self.chk_skip_vocal.isChecked(),
            overlap=self._overlap,
            precision=self._precision,
            segment_size_override=self._segment_size_override,
            enable_midi=self.chk_export_midi.isChecked(),
            midi_targets=self._effective_midi_targets_for_mode(),
            direct_midi_profile=self._direct_midi_profile,
            direct_skip_separation=self.chk_direct_skip_sep.isChecked(),
            muscriptor_variant=self._muscriptor_variant,
            models_dir=self.models_dir,
        )
        self.vram_estimate_label.setText(est.label_text)
        obj_name = {
            "ok": "VramOk",
            "tight": "VramTight",
            "exceed": "VramExceed",
            "cpu": "VramOk",
        }.get(est.risk_level, "VramOk")
        self.vram_estimate_label.setObjectName(obj_name)
        repolish(self.vram_estimate_label)

    def refresh_model_readiness(
        self,
        auto_pick_if_needed: bool = False,
        *,
        animate_context: Optional[bool] = None,
    ) -> None:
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

        self.empty_model_banner.setVisible(len(ready_modes) == 0 and self._workflow_kind == "separate")
        self._refresh_midi_readiness_hint()
        self._refresh_direct_midi_status()
        use_anim = self.isVisible() if animate_context is None else animate_context
        self._update_contextual_options(animate=use_anim)
        self._update_flow_preview()
        self._update_vram_estimate()

    def try_select_unlocked_mode(self, mode_id: str) -> None:
        """在下载完成后自动校验并高亮选中目标模式。"""
        if mode_id.startswith("midi_direct:"):
            profile = mode_id.split(":", 1)[1]
            self.workflow_kind_selector.set_current_value("midi_only", emit=True, animate=False)
            self.direct_target_selector.set_current_value(profile, emit=True, animate=False)
            self.refresh_model_readiness(auto_pick_if_needed=False)
            return

        self.refresh_model_readiness(auto_pick_if_needed=False)
        if mode_id not in WORKFLOW_MODES:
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
            self.append_log(f"[工作台] 模型已就绪，已切换到「{WORKFLOW_MODES[mode_id].title}」。")

    def _on_mode_card_clicked(self, mode_id: str) -> None:
        if self._is_running:
            QMessageBox.information(self, "任务运行中", "请先等待当前任务完成或停止后再切换分离模式。")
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
        self._update_vram_estimate()

    def _update_contextual_options(self, *, animate: bool = True) -> None:
        if self._workflow_kind != "separate":
            self.hybrid_panel.set_expanded(False, animate=animate)
            self.pure_vocal_panel.set_expanded(False, animate=animate)
            self.merge_acc_panel.set_expanded(False, animate=animate)
        else:
            mode = self._selected_mode_id
            spec = WORKFLOW_MODES.get(mode) if mode else None
            self.hybrid_panel.set_expanded(bool(spec and spec.supports_hybrid_strategy), animate=animate)
            self.pure_vocal_panel.set_expanded(bool(spec and spec.supports_pure_vocal_skip), animate=animate)
            self.merge_acc_panel.set_expanded(bool(spec and spec.supports_accompaniment_merge), animate=animate)
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(0, self.left_scroll.sync_content_width)
            QTimer.singleShot(230, self.left_scroll.sync_content_width)

    def _update_flow_preview(self) -> None:
        if self._workflow_kind == "midi_only":
            prof = MIDI_TARGET_PROFILES[self._direct_midi_profile]
            if self._direct_midi_profile == "auto" and not self.chk_direct_skip_sep.isChecked():
                self.mode_desc_label.setText(prof.subtitle)
                self.flow_bar.set_nodes(
                    [
                        ("原曲混音", False),
                        ("1. 高纯六轨分离", True),
                        ("人声 GAME", True),
                        ("钢琴 Transkun", True),
                        ("鼓组 ADTOF", True),
                        ("吉他/贝斯 MuScriptor", True),
                        ("合成多轨总谱", False),
                    ]
                )
            elif self._direct_midi_profile == "auto":
                self.mode_desc_label.setText("已开启跳过分轨：直接使用 MuScriptor 单模型识别多乐器并导出 .mid（精校建议关闭跳过分轨以启用各轨 SOTA）。")
                self.flow_bar.set_nodes(
                    [
                        ("待转写音频", False),
                        ("MuScriptor 单模型直扒兜底", True),
                        ("输出 .mid 乐谱", False),
                    ]
                )
            else:
                self.mode_desc_label.setText(f"{prof.subtitle} · 单轨专精音频直接直通对应最佳 SOTA 模型。")
                self.flow_bar.set_nodes(
                    [
                        ("单乐器音频", False),
                        (prof.engine_label, True),
                        ("输出标准 .mid 乐谱", False),
                    ]
                )
            return

        mode = self._selected_mode_id
        if not mode:
            self.flow_bar.set_nodes([("请点选上方「✓ 已就绪」模式，或点击缺权重模式获取", False)])
            self.mode_desc_label.setText(
                "本地缺少模型的工作模式已呈虚线锁定印记，点选后即可一键自动下载或前往网盘导入。"
            )
            return

        spec = WORKFLOW_MODES[mode]
        self.mode_desc_label.setText(spec.description)

        nodes: List[Tuple[str, bool]] = [("原曲总谱", False)]
        if mode == "vocal_inst":
            nodes.extend([("人声与伴奏模型", True), ("成谱：人声 · 伴奏", False)])
        elif mode == "six_stem_direct":
            nodes.extend([("六轨乐器模型", True), ("人声 · 贝斯 · 鼓组 · 吉他 · 钢琴 · 其他", False)])
        elif mode == "six_stem_hybrid":
            if self._hybrid_strategy == "cascade":
                nodes.extend(
                    [
                        ("1. 先剥离人声", True),
                        ("2. 拆纯伴奏五乐器", True),
                        ("高纯度 7 轨", False),
                    ]
                )
            else:
                nodes.extend(
                    [
                        ("并行：人声模型 + 六轨模型", True),
                        ("高纯度 7 轨", False),
                    ]
                )
        elif mode == "lead_backing":
            if self.chk_skip_vocal.isChecked():
                nodes.extend([("主唱与和声模型", True), ("主唱干声 · 和声", False)])
            else:
                nodes.extend(
                    [
                        ("1. 提取人声", True),
                        ("2. 拆分主唱与和声", True),
                        ("主唱 · 和声 · 伴奏", False),
                    ]
                )
        elif mode == "full_flagship":
            step3 = "3. 拆纯伴奏五乐器" if self._hybrid_strategy == "cascade" else "3. 并行拆五乐器"
            nodes.extend(
                [
                    ("1. 人声/伴奏", True),
                    ("2. 主唱/和声", True),
                    (step3, True),
                    ("共 9 轨完整拆解", False),
                ]
            )

        if self.chk_export_midi.isChecked():
            nodes.append(("专精转写 MIDI 乐谱", True))

        self.flow_bar.set_nodes(nodes)

    # ================= 队列管理（含五线谱拖放与滑出移出动画） =================

    def _browse_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_AUDIO_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择要处理的音频文件",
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
            QMessageBox.information(self, "任务运行中", "作业运行期间暂不支持修改曲目单。")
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
            self.append_log(f"[曲单] 新增 {added} 首曲目，当前共 {len(self._queued_files)} 首。")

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
        """每首音频处理成功后自动播放向右滑出动画并从曲目单中移出，防止重复处理。"""
        target = Path(str(finished_path)).resolve()
        matched_row = next(
            (idx for idx, p in enumerate(self._queued_files) if p.resolve() == target),
            -1,
        )
        if matched_row >= 0:
            self.queue_list.trigger_row_slide_out(matched_row)
            self._queued_files.pop(matched_row)
            self._render_queue()
            self.append_log(f"[完成] 《{target.name}》成谱输出成功，已自动移出曲目单")

    def _render_queue(self) -> None:
        self.queue_list.clear()
        for path in self._queued_files:
            size_mb = path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0
            folder_name = path.parent.name or str(path.parent)
            item = QListWidgetItem(f"♪ {path.name}   ·   {folder_name}   ({size_mb:.1f} MB)")
            item.setToolTip(str(path))
            self.queue_list.addItem(item)
        self.queue_count_pill.setText(f"待处理 {len(self._queued_files)} 首 · 完成后自动移出")

    def _browse_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择成谱输出目录", self.output_dir_edit.text().strip())
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _open_output_dir(self) -> None:
        out_path = Path(self.output_dir_edit.text().strip() or (self.base_dir / "output"))
        out_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_path)))

    def _open_last_midi_in_editor(self) -> None:
        last_mid = getattr(self, "_last_midi_path", None)
        last_ref = getattr(self, "_last_midi_ref_audio", None)
        if last_mid and Path(last_mid).is_file():
            self.request_open_midi_editor.emit(str(last_mid), str(last_ref or ""))
            return
        self.request_open_midi_editor.emit("", "")

    # ================= 执行控制 =================

    def is_running(self) -> bool:
        """返回当前是否正在执行分离或转 MIDI 作业。"""
        return self._is_running

    def _set_running_state(self, running: bool) -> None:
        self._is_running = running
        self.btn_start.setEnabled(not running)
        run_text = "正在转写 MIDI 乐谱…" if self._workflow_kind == "midi_only" else "正在提取分离音轨…"
        self.btn_start.set_running_visual(running, run_text)
        if not running:
            self._update_cta_label()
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

        if not self._queued_files:
            QMessageBox.information(self, "曲目单为空", "请先将要处理的音频文件拖入五线谱区或点击添加按钮。")
            return

        out_dir = Path(self.output_dir_edit.text().strip() or (self.base_dir / "output"))

        if self._workflow_kind == "midi_only":
            skip_sep = self.chk_direct_skip_sep.isChecked() if self._direct_midi_profile == "auto" else False
            missing_midi = get_missing_models_for_direct_midi(
                self._direct_midi_profile,
                self.models_dir,
                skip_separation=skip_sep,
                muscriptor_variant=self._muscriptor_variant,
                recommended_muscriptor=f"muscriptor_{self.hw_info.recommended_muscriptor_variant}",
            )
            if missing_midi:
                prof = MIDI_TARGET_PROFILES[self._direct_midi_profile]
                dlg = MissingModelsDialog(
                    mode_spec=None,
                    custom_title=prof.title,
                    missing_models=missing_midi,
                    parent=self,
                )
                choice = dlg.exec()
                if choice == MissingModelsDialog.ACTION_DOWNLOAD:
                    self.request_download_models.emit(
                        [m.model_id for m in missing_midi], f"midi_direct:{self._direct_midi_profile}"
                    )
                elif choice == MissingModelsDialog.ACTION_OPEN_CENTER:
                    self.request_open_model_center.emit()
                return

            direct_cfg = DirectMidiConfig(
                target_profile=self._direct_midi_profile,
                input_files=tuple(self._queued_files),
                output_dir=out_dir,
                precision=self._precision,
                muscriptor_variant=self._muscriptor_variant,
                game_language=self._game_language,
                piano_pedal_mode=self._piano_pedal_mode,
                skip_separation=skip_sep,
                keep_separated_stems=self.chk_direct_keep_stems.isChecked(),
                overlap=self._overlap,
                segment_size_override=self._segment_size_override,
                use_autocast=(self._precision in ("BF16", "FP16")) and self.hw_info.cuda_available,
            )
            self._launch_worker(_DirectMidiWorker, direct_cfg, "正在加载转谱模型...")
            return

        # ---- 分轨（及可选联动转 MIDI）分支 ----
        if not self._selected_mode_id:
            QMessageBox.warning(
                self,
                "尚未选择可用模式",
                "请先点选左侧带「✓ 已就绪」标志的分离模式；如果全部模式都提示缺权重，请先下载或导入所需模型。",
            )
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

        enable_midi = self.chk_export_midi.isChecked()
        midi_targets = self._selected_midi_targets()
        if enable_midi:
            effective_targets = self._effective_midi_targets_for_mode()
            if not effective_targets:
                QMessageBox.information(
                    self,
                    "未匹配到可转谱轨道",
                    "当前选择的分离模式不会产出已勾选的乐器分轨；请勾选「人声」或「其他/伴奏」，或切换至六轨分轨模式。",
                )
                return
            missing_midi = get_missing_models_for_midi_targets(
                effective_targets,
                self.models_dir,
                muscriptor_variant=self._muscriptor_variant,
                recommended_muscriptor=f"muscriptor_{self.hw_info.recommended_muscriptor_variant}",
            )
            if missing_midi:
                dlg = MissingModelsDialog(
                    mode_spec=WORKFLOW_MODES[self._selected_mode_id],
                    custom_title=f"{WORKFLOW_MODES[self._selected_mode_id].title} + 联动转 MIDI",
                    missing_models=missing_midi,
                    parent=self,
                )
                choice = dlg.exec()
                if choice == MissingModelsDialog.ACTION_DOWNLOAD:
                    self.request_download_models.emit(
                        [m.model_id for m in missing_midi], self._selected_mode_id
                    )
                elif choice == MissingModelsDialog.ACTION_OPEN_CENTER:
                    self.request_open_model_center.emit()
                return

        config = SeparationConfig(
            mode_id=self._selected_mode_id,
            input_files=tuple(self._queued_files),
            output_dir=out_dir,
            output_format=self._output_format,
            overlap=self._overlap,
            use_autocast=(self._precision in ("BF16", "FP16")) and self.hw_info.cuda_available,
            low_vram_mode=(self._segment_size_override == 512),
            hybrid_strategy=self._hybrid_strategy,
            skip_vocal_extract=skip_vocal,
            merge_accompaniment=self.chk_merge_acc.isChecked(),
            keep_debug_stems=self.chk_keep_debug.isChecked(),
            precision=self._precision,
            segment_size_override=self._segment_size_override,
            enable_midi=enable_midi,
            midi_targets=midi_targets,
            midi_merge_score=self.chk_merge_midi.isChecked(),
            muscriptor_variant=self._muscriptor_variant,
            game_language=self._game_language,
            piano_pedal_mode=self._piano_pedal_mode,
        )
        self._launch_worker(_SeparationWorker, config, "正在加载模型与推理环境...")

    def _launch_worker(self, worker_cls: type, config: object, initial_status: str) -> None:
        self._runner = SeparationRunner(self.base_dir, self.models_dir)
        self._thread = QThread(self)
        self._worker = worker_cls(self._runner, config)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.log_line.connect(self.append_log)
        self._worker.progress_changed.connect(self._on_progress_changed)
        self._worker.track_completed.connect(self._on_track_completed)
        self._worker.finished.connect(self._on_batch_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_worker)

        self.progress_bar.setAnimatedPercent(0, immediate=True)
        self.status_pct_label.setText("0%")
        self.status_label.setText(initial_status)
        self._set_running_state(True)
        self._thread.start()

    def _stop_separation(self) -> None:
        if self._runner is not None and self._is_running:
            self.append_log("[停止] 正在中止当前任务，未完成曲目保留在曲单中...")
            self.status_label.setText("正在停止当前任务...")
            self.btn_stop.setEnabled(False)
            self._runner.cancel()

    def _on_progress_changed(self, prog: BatchProgress) -> None:
        self.progress_bar.setAnimatedPercent(prog.overall_percent)
        self.status_pct_label.setText(f"{round(prog.overall_percent)}%")
        self.status_label.setText(
            f"正在处理 [{prog.track_index}/{prog.total_tracks}] {prog.track_name}  ·  "
            f"步骤 {prog.step_index}/{prog.total_steps}：{prog.stage_title}"
        )

    @staticmethod
    def _pick_latest_midi_from_results(results: list) -> Tuple[Optional[Path], Optional[Path]]:
        """从最近一批分离/转谱结果中挑选最适合预览的主 MIDI（优先总谱）及其原始参考音频。"""
        for item in reversed(results or []):
            gen = list(getattr(item, "generated_files", ()) or ())
            midis = [Path(p) for p in gen if Path(p).suffix.lower() in (".mid", ".midi") and Path(p).is_file()]
            if not midis:
                continue
            # 优先选取合并总谱，其次第一个生成的 MIDI
            preferred = next(
                (m for m in midis if "full" in m.stem.lower() or "总谱" in m.stem or "score" in m.stem.lower()),
                midis[0],
            )
            src_audio = getattr(item, "input_file", None)
            ref_path = Path(src_audio) if src_audio and Path(src_audio).is_file() else None
            return preferred, ref_path
        return None, None

    def _on_batch_finished(self, ok: bool, summary: str, results: list) -> None:
        self._set_running_state(False)
        if ok:
            self.progress_bar.setAnimatedPercent(100)
            self.status_pct_label.setText("100%")
            self.status_label.setText(summary)
            fade_in_widget(self.status_label, duration=200)

            midi_path, ref_audio = self._pick_latest_midi_from_results(results)
            if midi_path is not None:
                self._last_midi_path = midi_path
                self._last_midi_ref_audio = ref_audio
                msg = QMessageBox(self)
                msg.setIcon(QMessageBox.Icon.Information)
                msg.setWindowTitle("成谱作业完成")
                msg.setText(summary)
                msg.setInformativeText(f"已产出 MIDI：{midi_path.name}\n可立即在校谱试听台进行 A/B 原声对比与快速修音。")
                btn_open_score = msg.addButton("打开校谱试听台", QMessageBox.ButtonRole.AcceptRole)
                msg.addButton("稍后查看", QMessageBox.ButtonRole.RejectRole)
                msg.exec()
                if msg.clickedButton() == btn_open_score:
                    self.request_open_midi_editor.emit(str(midi_path), str(ref_audio or ""))
            else:
                QMessageBox.information(self, "成谱作业完成", summary)
        else:
            if "中止" in summary:
                self.status_label.setText("已停止，未完成曲目保留在曲单中")
                self.append_log(f"[系统] {summary}")
            else:
                self.status_label.setText("执行遇到错误，请查看工作日志")
                self.append_log(f"[错误] {summary}")
                QMessageBox.critical(self, "执行失败", summary)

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
        """向工作日志窗口追加一行文本并自动滚动到底部。"""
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
