"""分轨与扒谱主工作台：面向音乐创作者的三步走极简布局、进阶参数折叠抽屉与成谱成果工作区。"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QObject, QSize, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.midi_editor_service import _friendly_midi_role_label, find_matching_reference_audio, scan_workspace_midis
from core.model_catalog import (
    MIDI_STEM_EXPORT_ORDER,
    MIDI_TARGET_PROFILES,
    SONG_PROFILES,
    STEM_SCORE_PROFILES,
    MODEL_SPECS,
    OTHER_REFINE_SUPPORTED_MODES,
    WORKFLOW_MODES,
    discover_soundfonts,
    get_missing_models_for_direct_midi,
    get_missing_models_for_midi_targets,
    get_missing_models_for_mode,
    get_missing_models_for_other_refine,
    get_model_status,
    get_stem_sota_routing_table,
)
from core.model_tasks import download_size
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
    model_error_line,
    resolve_preset_parameters,
)
from ui.icons import SvgIconLabel, svg_icon
from core.midi.instrumentation import GM_NAMES, Palette
from ui.instrumentation import PaletteDialog
from ui.run_progress import RunDetails, RunStatusLabel, WAIT_SECONDS, error_advice, load_guide, parse_step_progress
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import (
    AudioDropListWidget,
    CollapsiblePanel,
    EngravedInkButton,
    FileDropSectionCard,
    FlowLayout,
    MissingModelsDialog,
    SlidingSegmentedControl,
    SmoothProgressBar,
    VerticalScrollArea,
    WorkflowModeCard,
    build_folio_header,
    fade_in_widget,
    repolish,
)

# 工作台左侧展示的 4 个清爽主分离模式（六轨单模型/混合统一收编至“六轨全乐器分离”）
PRIMARY_SEPARATION_CARD_ORDER: Tuple[str, ...] = (
    "vocal_inst",
    "six_stem_hybrid",
    "lead_backing",
    "full_flagship",
)


@dataclass
class WorkspaceOutputEntry:
    """成果工作区中的单首曲目产出条目（聚合该曲的所有 MIDI 与对应原声/目录）。"""

    song_title: str
    folder_path: Path
    midi_files: List[Tuple[str, Path]]  # [(友好标签, midi_path), ...]
    primary_midi: Optional[Path]
    reference_audio: Optional[Path]
    stem_audio_count: int = 0
    is_fresh: bool = False


def _log_worker_error(log_cb: Callable[[str], None], exc: Exception) -> str:
    """在运行日志中保留异常链，为弹窗生成单行摘要。"""
    detail = "".join(traceback.format_exception(exc)).rstrip()
    log_cb(f"[异常详情]\n{detail}")
    message = str(exc).partition("\n")[0].strip()
    name = type(exc).__name__
    summary = f"{name}: {message}" if message else name
    advice = error_advice(summary)
    return f"{summary}\n\n{advice}" if advice else summary


class _SeparationWorker(QObject):
    """后台运行音频批量分离（及可选联动转 MIDI）任务的 Qt Worker。"""

    log_line = Signal(str)
    progress_changed = Signal(object)  # BatchProgress
    track_completed = Signal(object)  # TrackResult
    finished = Signal(bool, str, list)  # (ok, summary, results)

    def __init__(self, runner: SeparationRunner, config: SeparationConfig) -> None:
        super().__init__()
        self.runner = runner
        self.config = config

    def run(self) -> None:
        try:
            results = self.runner.run_batch(
                self.config,
                log_cb=lambda msg: self.log_line.emit(msg),
                progress_cb=lambda prog: self.progress_changed.emit(prog),
                track_done_cb=lambda result: self.track_completed.emit(result),
            )
            total_files = sum(len(r.generated_files) for r in results)
            midi_count = sum(
                1 for r in results for p in r.generated_files if Path(p).suffix.lower() in (".mid", ".midi")
            )
            extra = f"（含 {midi_count} 个 MIDI 乐谱）" if midi_count else ""
            summary = f"全部完成：处理 {len(results)} 首曲目，共生成 {total_files} 个文件{extra}。"
            self.finished.emit(True, summary, results)
        except SeparationCancelledError as exc:
            self.finished.emit(False, str(exc), [])
        except Exception as exc:
            summary = _log_worker_error(self.log_line.emit, exc)
            self.finished.emit(False, summary, [])


class _DirectMidiWorker(QObject):
    """后台运行「一键转 MIDI」的独立 Qt Worker。"""

    log_line = Signal(str)
    progress_changed = Signal(object)  # BatchProgress
    track_completed = Signal(object)  # TrackResult
    finished = Signal(bool, str, list)  # (ok, summary, results)

    def __init__(self, runner: SeparationRunner, config: DirectMidiConfig) -> None:
        super().__init__()
        self.runner = runner
        self.config = config

    def run(self) -> None:
        try:
            results = self.runner.run_direct_midi_batch(
                self.config,
                log_cb=lambda msg: self.log_line.emit(msg),
                progress_cb=lambda prog: self.progress_changed.emit(prog),
                track_done_cb=lambda result: self.track_completed.emit(result),
            )
            total_midis = sum(
                1 for r in results for p in r.generated_files if Path(p).suffix.lower() in (".mid", ".midi")
            )
            summary = f"扒谱完成：共处理 {len(results)} 首音频，生成 {total_midis} 个 MIDI 乐谱。"
            self.finished.emit(True, summary, results)
        except SeparationCancelledError as exc:
            self.finished.emit(False, str(exc), [])
        except Exception as exc:
            summary = _log_worker_error(self.log_line.emit, exc)
            self.finished.emit(False, summary, [])


def _format_folder_mtime(folder: Path) -> Tuple[str, str]:
    """读取文件夹修改时间，返回 (展示文本, 悬停完整时间)。"""
    try:
        mtime = folder.stat().st_mtime
    except OSError:
        return "", ""
    dt = datetime.fromtimestamp(mtime)
    return dt.strftime("%Y-%m-%d %H:%M"), dt.strftime("%Y-%m-%d %H:%M:%S")


class _OutputResultCard(QFrame):
    """右侧「成谱成果区」中的单曲成果卡片：一眼看到所有产出并提供一键快捷预览。"""

    preview_requested = Signal(str, str)  # (midi_path, ref_audio_path)

    def __init__(self, entry: WorkspaceOutputEntry, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.entry = entry
        self.setObjectName("SectionCard")
        if entry.is_fresh:
            self.setStyleSheet(
                "QFrame#SectionCard { background-color: #FBF8F0; border: 1.5px solid #7B633A; border-radius: 3px; }"
            )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 8, 11, 8)
        lay.setSpacing(6)

        # 第一行：曲目名 + 新完成标记 + 主操作按钮（快捷预览 / 打开目录）
        top = QHBoxLayout()
        top.setSpacing(8)

        title = SvgIconLabel(entry.song_title)
        title.set_leading_icon("note", PALETTE["brass_note"], size=13, gap=5)
        title.setFont(resolve_serif_font(9.8, title=True, bold=True))
        title.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        title.setToolTip(str(entry.folder_path))
        top.addWidget(title, stretch=1)

        if entry.is_fresh:
            fresh_tag = QLabel("刚完成")
            fresh_tag.setObjectName("BadgeInfo")
            fresh_tag.setFont(resolve_serif_font(8.1, bold=True))
            top.addWidget(fresh_tag)

        summary_parts: List[str] = []
        if entry.midi_files:
            summary_parts.append(f"{len(entry.midi_files)} 个 MIDI")
        if entry.stem_audio_count > 0:
            summary_parts.append(f"{entry.stem_audio_count} 条分轨")
        if summary_parts:
            meta = QLabel(" · ".join(summary_parts))
            meta.setObjectName("FaintHint")
            meta.setFont(resolve_serif_font(8.4))
            top.addWidget(meta)

        if entry.primary_midi is not None:
            btn_prev = EngravedInkButton("快捷预览", hero=False)
            btn_prev.setIcon(svg_icon("play", PALETTE["seal_ink_fg"], size=11))
            btn_prev.setIconSize(QSize(11, 11))
            btn_prev.setFixedHeight(27)
            ref_str = str(entry.reference_audio) if entry.reference_audio else ""
            btn_prev.clicked.connect(
                lambda _=False, m=str(entry.primary_midi), r=ref_str: self.preview_requested.emit(m, r)
            )
            top.addWidget(btn_prev)

        btn_dir = QPushButton("文件夹")
        btn_dir.setObjectName("SecondaryButton")
        btn_dir.setFixedHeight(27)
        btn_dir.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(entry.folder_path))))
        top.addWidget(btn_dir)
        lay.addLayout(top)

        # 第二行：多条 MIDI 时展示精巧的直达轨道按钮（点哪条就预览哪条）
        if len(entry.midi_files) > 1:
            pills_wrap = QWidget()
            pills_flow = FlowLayout(pills_wrap, margin=0, h_spacing=6, v_spacing=4)
            for label, mp in entry.midi_files:
                btn = QPushButton(label)
                btn.setIcon(svg_icon("note", PALETTE["ink_body"], size=11))
                btn.setIconSize(QSize(11, 11))
                btn.setObjectName("SecondaryButton")
                btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")
                btn.setToolTip(f"在编曲台预览 {mp.name}")
                matched_ref = find_matching_reference_audio(mp) or entry.reference_audio
                ref_s = str(matched_ref) if matched_ref else ""
                btn.clicked.connect(lambda _=False, m=str(mp), r=ref_s: self.preview_requested.emit(m, r))
                pills_flow.addWidget(btn)
            lay.addWidget(pills_wrap)

        # 右下角：文件夹修改时间
        folder_time_short, folder_time_full = _format_folder_mtime(entry.folder_path)
        if folder_time_short:
            bottom = QHBoxLayout()
            bottom.setContentsMargins(0, 0, 0, 0)
            bottom.addStretch()
            self.time_label = QLabel(folder_time_short)
            self.time_label.setObjectName("FaintHint")
            self.time_label.setFont(resolve_serif_font(8.0))
            self.time_label.setToolTip(f"文件夹修改时间：{folder_time_full}")
            bottom.addWidget(self.time_label)
            lay.addLayout(bottom)


class WorkspacePage(QWidget):
    """分轨与扒谱主工作台：左侧三步走极简配置 + 右侧曲单/执行/成果快捷预览区。"""

    request_download_models = Signal(list, str)  # (model_ids, unlock_mode_id)
    request_open_model_center = Signal()
    variant_changed = Signal(str)
    request_open_midi_editor = Signal(str, str)  # (midi_path, reference_audio_path)
    output_dir_changed = Signal(str)
    activity_changed = Signal(bool)

    def __init__(
        self,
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
        self._six_stem_engine: str = "hybrid_parallel"  # "hybrid_parallel" | "hybrid_cascade" | "direct"
        self._direct_midi_profile: str = "auto"
        self._output_format: str = "WAV"
        self._perf_preset: str = hw_info.recommended_preset
        preset_params = resolve_preset_parameters(self._perf_preset, hw_info)
        self._precision = str(preset_params["precision"])
        self._segment_size_override = int(preset_params["segment_size"])
        self._overlap = int(preset_params["overlap"])
        self._hybrid_strategy: str = "parallel"
        self._muscriptor_variant = str(preset_params["muscriptor_variant"]) if self._perf_preset == "low_vram" else "auto"
        self._game_language: str = "auto"
        self._piano_pedal_mode: str = "bake"

        self._queued_files: List[Path] = []
        self._mode_cards: Dict[str, WorkflowModeCard] = {}
        self._midi_target_checks: Dict[str, QCheckBox] = {}
        self._session_outputs: List[WorkspaceOutputEntry] = []
        self._last_midi_path: Optional[Path] = None
        self._last_midi_ref_audio: Optional[Path] = None

        self._runner: Optional[SeparationRunner] = None
        self._thread: Optional[QThread] = None
        self._worker: Optional[QObject] = None
        self._is_running = False
        self._stage_error = ""
        self._stopping = False

        self._build_ui()
        self._copy_log_reset_timer = QTimer(self)
        self._copy_log_reset_timer.setSingleShot(True)
        self._copy_log_reset_timer.timeout.connect(lambda: self.btn_copy_log.setText("复制日志"))
        self.refresh_model_readiness(auto_pick_if_needed=True, animate_context=False)
        self.refresh_output_workspace()

    # ================= UI 构建 =================

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 10)
        root.setSpacing(8)

        # 未下载分离模型时的极简引导条
        self.empty_model_banner = QFrame()
        self.empty_model_banner.setObjectName("SectionCard")
        self.empty_model_banner.setStyleSheet(
            "QFrame#SectionCard { background-color: #F2ECE0; border: 1px dashed #7B633A; border-radius: 2px; }"
        )
        eb_layout = QHBoxLayout(self.empty_model_banner)
        eb_layout.setContentsMargins(14, 7, 14, 7)
        eb_layout.setSpacing(10)

        self.empty_model_banner_label = QLabel(
            "第一次用？点下面想做的事就能下载分轨组件；编曲台试听前也需要先下载 MIDI 音源。"
        )
        self.empty_model_banner_label.setWordWrap(True)
        self.empty_model_banner_label.setFont(resolve_serif_font(9.2))
        self.empty_model_banner_label.setStyleSheet(f"color: {PALETTE['ink_body']};")
        eb_layout.addWidget(self.empty_model_banner_label, stretch=1)

        btn_go_center = QPushButton("组件下载")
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
        splitter.setSizes([470, 650])
        splitter.setStretchFactor(0, 42)
        splitter.setStretchFactor(1, 58)

        root.addWidget(splitter, stretch=1)

    def _build_left_panel(self) -> VerticalScrollArea:
        scroll = VerticalScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setMinimumWidth(355)
        self.left_scroll = scroll

        container = QWidget()
        container.setObjectName("ScrollContent")
        col = QVBoxLayout(container)
        col.setContentsMargins(0, 0, 6, 2)
        col.setSpacing(8)

        # ---- 顶部简洁任务切换：拆音轨 vs 转 MIDI 乐谱 ----
        kind_wrap = QFrame()
        kind_wrap.setObjectName("SectionCard")
        kw_layout = QHBoxLayout(kind_wrap)
        kw_layout.setContentsMargins(10, 6, 10, 6)
        kw_layout.setSpacing(8)

        self.workflow_kind_selector = SlidingSegmentedControl(
            [
                ("separate", "拆音轨"),
                ("midi_only", "转 MIDI 乐谱"),
            ],
            initial_value="separate",
            compact=True,
        )
        self.workflow_kind_selector.selection_changed.connect(self._set_workflow_kind)
        kw_layout.addWidget(self.workflow_kind_selector, stretch=1)
        col.addWidget(kind_wrap)

        # ---- 步骤 1：选拆什么 / 扒什么 ----
        mode_card = QFrame()
        mode_card.setObjectName("SectionCard")
        mc_layout = QVBoxLayout(mode_card)
        mc_layout.setContentsMargins(12, 8, 12, 9)
        mc_layout.setSpacing(6)

        # A. 4 张清爽分轨卡（六轨快速单模型收编在进阶设置中）
        self.sep_modes_container = QWidget()
        sm_layout = QVBoxLayout(self.sep_modes_container)
        sm_layout.setContentsMargins(0, 0, 0, 0)
        sm_layout.setSpacing(5)
        sm_layout.addLayout(build_folio_header("1. 想单独听什么？", "选一项即可"))

        for mode_id in PRIMARY_SEPARATION_CARD_ORDER:
            card = WorkflowModeCard(WORKFLOW_MODES[mode_id])
            card.clicked.connect(self._on_mode_card_clicked)
            self._mode_cards[mode_id] = card
            sm_layout.addWidget(card)

        # Other 轨交响/全曲风细拆扩展条（正交叠在 6 轨 / 全音轨模式之上）
        self.other_refine_box = QFrame()
        self.other_refine_box.setObjectName("VramBanner")
        orb_lay = QVBoxLayout(self.other_refine_box)
        orb_lay.setContentsMargins(10, 7, 10, 7)
        orb_lay.setSpacing(3)

        orb_top = QHBoxLayout()
        orb_top.setSpacing(6)
        self.chk_refine_other = QCheckBox("再分出弦乐和管乐")
        self.chk_refine_other.setFont(resolve_serif_font(9.1, bold=True))
        self.chk_refine_other.toggled.connect(self._on_refine_other_toggled)
        orb_top.addWidget(self.chk_refine_other, stretch=1)

        self.other_refine_badge = SvgIconLabel("未下载")
        self.other_refine_badge.setObjectName("BadgeMuted")
        self.other_refine_badge.setFont(resolve_serif_font(8.1, bold=True))
        self.other_refine_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        orb_top.addWidget(self.other_refine_badge)
        orb_lay.addLayout(orb_top)

        orb_hint = QLabel("适合交响乐和电影配乐。普通乐队歌曲一般不用勾，能省些时间。")
        orb_hint.setObjectName("MutedHint")
        orb_hint.setFont(resolve_serif_font(8.3))
        orb_hint.setWordWrap(True)
        orb_lay.addWidget(orb_hint)

        self.other_refine_box.setVisible(False)
        sm_layout.addWidget(self.other_refine_box)
        mc_layout.addWidget(self.sep_modes_container)

        # B. 简洁直转 MIDI 面板
        self.direct_midi_container = QWidget()
        dm_layout = QVBoxLayout(self.direct_midi_container)
        dm_layout.setContentsMargins(0, 0, 0, 0)
        dm_layout.setSpacing(7)
        dm_layout.addLayout(build_folio_header("1. 选择扒谱方式", "整曲或单乐器"))

        self.direct_target_selector = SlidingSegmentedControl(
            [
                ("auto", "整曲"),
                ("piano", "钢琴"),
                ("drums", "鼓组"),
                ("vocals", "人声"),
                ("guitar", "吉他"),
                ("bass", "贝斯"),
                ("strings", "弦乐"),
                ("wind", "管乐"),
            ],
            initial_value="auto",
            compact=True,
        )
        self.direct_target_selector.selection_changed.connect(self._set_direct_midi_profile)
        dm_layout.addWidget(self.direct_target_selector)
        self.song_method_selector = SlidingSegmentedControl(
            [(key, MIDI_TARGET_PROFILES[key].title + ("（推荐）" if key == "auto" else "")) for key in SONG_PROFILES],
            initial_value="auto",
            compact=True,
        )
        self.song_method_selector.selection_changed.connect(self._set_direct_midi_profile)
        dm_layout.addWidget(self.song_method_selector)

        status_wrap = QWidget()
        status_flow = FlowLayout(status_wrap, margin=0, h_spacing=8, v_spacing=4)
        self.direct_profile_title = QLabel("")
        self.direct_profile_title.setFont(resolve_serif_font(9.6, bold=True))
        self.direct_profile_title.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        status_flow.addWidget(self.direct_profile_title)

        self.direct_profile_status = SvgIconLabel("检测中...")
        self.direct_profile_status.setObjectName("BadgeMuted")
        self.direct_profile_status.setFont(resolve_serif_font(8.6))
        self.direct_profile_status.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        status_flow.addWidget(self.direct_profile_status)
        dm_layout.addWidget(status_wrap)

        self.direct_profile_desc = QLabel("")
        self.direct_profile_desc.setObjectName("MutedHint")
        self.direct_profile_desc.setFont(resolve_serif_font(8.9))
        self.direct_profile_desc.setWordWrap(True)
        dm_layout.addWidget(self.direct_profile_desc)

        self.chk_direct_refine_other = QCheckBox("再分出弦乐和管乐（适合交响乐）")
        self.chk_direct_refine_other.setChecked(False)
        self.chk_direct_refine_other.setFont(resolve_serif_font(9.0))
        self.chk_direct_refine_other.toggled.connect(self._on_direct_refine_other_toggled)
        dm_layout.addWidget(self.chk_direct_refine_other)

        self.chk_direct_keep_stems = QCheckBox("同时保留分离出的音频分轨")
        self.chk_direct_keep_stems.setChecked(False)
        self.chk_direct_keep_stems.setFont(resolve_serif_font(9.0))
        dm_layout.addWidget(self.chk_direct_keep_stems)
        self.chk_follow_beats = QCheckBox("跟随原曲的快慢变化（适合现场演奏）")
        self.chk_follow_beats.setFont(resolve_serif_font(9.0))
        self.chk_follow_beats.setToolTip("适合变速演奏或开头有留白的录音。保留音符的原始秒数，拍点不足时使用恒速。")
        self.chk_follow_beats.toggled.connect(self._refresh_direct_midi_status)
        dm_layout.addWidget(self.chk_follow_beats)

        self.direct_midi_container.setVisible(False)
        mc_layout.addWidget(self.direct_midi_container)
        col.addWidget(mode_card)

        # ---- 步骤 2：常用导出 + 进阶参数抽屉（默认收起） ----
        opts_card = QFrame()
        opts_card.setObjectName("SectionCard")
        oc_layout = QVBoxLayout(opts_card)
        oc_layout.setContentsMargins(12, 8, 12, 9)
        oc_layout.setSpacing(6)

        oc_layout.addLayout(build_folio_header("2. 导出设置", "已按本机硬件自动调优"))

        # A. 音频格式（仅拆音轨模式显示）
        self.format_row_wrap = QWidget()
        fmt_flow = FlowLayout(self.format_row_wrap, margin=0, h_spacing=8, v_spacing=4)
        fmt_lbl = QLabel("音频格式")
        fmt_lbl.setObjectName("ParamLabel")
        fmt_lbl.setFont(resolve_serif_font(9.3, title=True, bold=True))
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

        # B. 拆音轨时可选同步导出 MIDI
        self.midi_link_section = QWidget()
        mls_layout = QVBoxLayout(self.midi_link_section)
        mls_layout.setContentsMargins(0, 0, 0, 0)
        mls_layout.setSpacing(4)

        self.chk_export_midi = QCheckBox("分离后同步转出 MIDI 乐谱")
        self.chk_export_midi.setFont(resolve_serif_font(9.3, bold=True))
        self.chk_export_midi.toggled.connect(self._on_export_midi_toggled)
        mls_layout.addWidget(self.chk_export_midi)

        self.midi_options_panel = CollapsiblePanel()
        mo_layout = QVBoxLayout(self.midi_options_panel)
        mo_layout.setContentsMargins(8, 3, 4, 4)
        mo_layout.setSpacing(5)

        targets_wrap = QWidget()
        targets_flow = FlowLayout(targets_wrap, margin=0, h_spacing=10, v_spacing=4)
        target_labels = {
            "vocals": "人声",
            "piano": "钢琴",
            "drums": "鼓组",
            "guitar": "吉他",
            "bass": "贝斯",
            "strings": "弓弦乐",
            "wind": "管乐",
            "other": "合成器/其他",
        }
        for tid in MIDI_STEM_EXPORT_ORDER:
            chk = QCheckBox(target_labels[tid])
            chk.setChecked(tid in ("vocals", "piano", "drums", "guitar", "bass"))
            chk.toggled.connect(self._on_midi_option_changed)
            self._midi_target_checks[tid] = chk
            targets_flow.addWidget(chk)
        mo_layout.addWidget(targets_wrap)

        self.chk_merge_midi = QCheckBox("合并输出多轨总谱 (*_Full_Score.mid)")
        self.chk_merge_midi.setChecked(True)
        mo_layout.addWidget(self.chk_merge_midi)

        self.midi_readiness_hint = SvgIconLabel("")
        self.midi_readiness_hint.setObjectName("LicenseNoticeMuted")
        self.midi_readiness_hint.setFont(resolve_serif_font(8.6))
        self.midi_readiness_hint.setWordWrap(True)
        mo_layout.addWidget(self.midi_readiness_hint)

        mls_layout.addWidget(self.midi_options_panel)
        oc_layout.addWidget(self.midi_link_section)

        self._palette = Palette()
        self.btn_palette = QPushButton()
        self.btn_palette.setObjectName("SecondaryButton")
        self.btn_palette.setIcon(svg_icon("chevron_right", PALETTE["ink_sub"], size=12))
        self.btn_palette.clicked.connect(self._choose_palette)
        oc_layout.addWidget(self.btn_palette)
        self._refresh_palette()

        # C. 统一收进「进阶设置」抽屉（默认收起，服务有技术背景的发烧友）
        self.btn_advanced_toggle = QPushButton("进阶设置（速度、分轨与踏板）")
        self.btn_advanced_toggle.setIcon(svg_icon("chevron_right", PALETTE["ink_sub"], size=12))
        self.btn_advanced_toggle.setIconSize(QSize(12, 12))
        self.btn_advanced_toggle.setObjectName("DrawerToggle")
        self.btn_advanced_toggle.setCheckable(True)
        self.btn_advanced_toggle.setChecked(False)
        self.btn_advanced_toggle.toggled.connect(self._on_advanced_toggled)
        oc_layout.addWidget(self.btn_advanced_toggle)

        self.advanced_drawer = CollapsiblePanel()
        adv_layout = QVBoxLayout(self.advanced_drawer)
        adv_layout.setContentsMargins(6, 5, 4, 4)
        adv_layout.setSpacing(6)

        # 1) 算力预设 + 实时显存预估
        preset_wrap = QWidget()
        preset_flow = FlowLayout(preset_wrap, margin=0, h_spacing=8, v_spacing=4)
        preset_lbl = QLabel("算力预设")
        preset_lbl.setObjectName("ParamLabel")
        preset_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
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
        adv_layout.addWidget(preset_wrap)

        vram_banner = QFrame()
        vram_banner.setObjectName("VramBanner")
        vb_layout = QHBoxLayout(vram_banner)
        vb_layout.setContentsMargins(9, 5, 9, 5)
        self.vram_estimate_label = QLabel("预计峰值显存计算中...")
        self.vram_estimate_label.setObjectName("VramOk")
        self.vram_estimate_label.setFont(resolve_serif_font(8.6, bold=True))
        self.vram_estimate_label.setWordWrap(True)
        vb_layout.addWidget(self.vram_estimate_label)
        adv_layout.addWidget(vram_banner)

        # 2) 精度 / 分段 / Overlap
        prec_wrap = QWidget()
        prec_flow = FlowLayout(prec_wrap, margin=0, h_spacing=8, v_spacing=4)
        prec_lbl = QLabel("推理精度")
        prec_lbl.setObjectName("ParamLabel")
        prec_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
        prec_flow.addWidget(prec_lbl)

        disabled_prec = []
        if not self.hw_info.supports_bf16:
            disabled_prec.append("BF16")
        if not self.hw_info.supports_fp16:
            disabled_prec.append("FP16")
        self.precision_selector = SlidingSegmentedControl(
            [("BF16", "BF16"), ("FP16", "FP16"), ("FP32", "FP32")],
            initial_value=self._precision,
            compact=True,
            disabled_values=disabled_prec,
        )
        self.precision_selector.selection_changed.connect(self._on_precision_changed)
        prec_flow.addWidget(self.precision_selector)
        adv_layout.addWidget(prec_wrap)

        seg_wrap = QWidget()
        seg_flow = FlowLayout(seg_wrap, margin=0, h_spacing=8, v_spacing=4)
        seg_lbl = QLabel("分轨分段")
        seg_lbl.setObjectName("ParamLabel")
        seg_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
        seg_flow.addWidget(seg_lbl)

        self.segment_selector = SlidingSegmentedControl(
            [(0, "原生大窗"), (1024, "1024"), (768, "768"), (512, "512 省显存")],
            initial_value=self._segment_size_override,
            compact=True,
        )
        self.segment_selector.selection_changed.connect(self._on_segment_changed)
        seg_flow.addWidget(self.segment_selector)
        adv_layout.addWidget(seg_wrap)

        ov_wrap = QWidget()
        ov_flow = FlowLayout(ov_wrap, margin=0, h_spacing=8, v_spacing=4)
        ov_lbl = QLabel("重叠精细")
        ov_lbl.setObjectName("ParamLabel")
        ov_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
        ov_flow.addWidget(ov_lbl)

        self.overlap_selector = SlidingSegmentedControl(
            [(2, "2 · 快"), (4, "4 · 均"), (8, "8 · 精")],
            initial_value=self._overlap,
            compact=True,
        )
        self.overlap_selector.selection_changed.connect(self._set_overlap)
        ov_flow.addWidget(self.overlap_selector)
        adv_layout.addWidget(ov_wrap)

        # 3) 六轨分离引擎方式（并行高纯 / 先去人声级联 / 单模型快速直出）
        six_wrap = QWidget()
        six_flow = FlowLayout(six_wrap, margin=0, h_spacing=8, v_spacing=4)
        six_lbl = QLabel("乐器分轨")
        six_lbl.setObjectName("ParamLabel")
        six_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
        six_flow.addWidget(six_lbl)

        self.six_stem_selector = SlidingSegmentedControl(
            [
                ("hybrid_parallel", "推荐"),
                ("hybrid_cascade", "先去人声"),
                ("direct", "快速"),
            ],
            initial_value=self._six_stem_engine,
            compact=True,
        )
        self.six_stem_selector.setToolTip(
            "推荐：人声和乐器都从原曲提取，适合大多数歌。\n"
            "先去人声：乐器里还能听到歌声时可以试试，但轻音也可能变弱。\n"
            "快速：一次分出六轨，更省时间，人声可能不如推荐方式干净。"
        )
        self.six_stem_selector.selection_changed.connect(self._on_six_stem_strategy_changed)
        six_flow.addWidget(self.six_stem_selector)
        adv_layout.addWidget(six_wrap)

        self.chk_merge_acc = QCheckBox("快速分轨时，另存一份合并后的伴奏")
        self.chk_merge_acc.setChecked(True)
        adv_layout.addWidget(self.chk_merge_acc)

        self.chk_keep_debug = QCheckBox("保留混合模式第 2 阶段残余人声文件（用于对比）")
        adv_layout.addWidget(self.chk_keep_debug)

        self.chk_skip_vocal = QCheckBox("主唱与和声模式：输入已是纯人声（跳过伴奏提取）")
        self.chk_skip_vocal.toggled.connect(self._on_skip_vocal_toggled)
        adv_layout.addWidget(self.chk_skip_vocal)

        self.chk_other_tta = QCheckBox("弦乐/管乐启用 TTA 测试时增强（声道翻转+反相平均，音质极限但耗时 ×2）")
        self.chk_other_tta.setChecked(False)
        adv_layout.addWidget(self.chk_other_tta)

        self.chk_symphonic_bass_merge = QCheckBox("交响/无电贝斯模式：将 Bass 与 Other 合并投影（避免低音弦乐分裂）")
        self.chk_symphonic_bass_merge.setChecked(False)
        adv_layout.addWidget(self.chk_symphonic_bass_merge)

        # 4) 扒谱引擎进阶参数
        mus_wrap = QWidget()
        mus_flow = FlowLayout(mus_wrap, margin=0, h_spacing=8, v_spacing=4)
        mus_lbl = QLabel("多乐器规模")
        mus_lbl.setObjectName("ParamLabel")
        mus_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
        mus_flow.addWidget(mus_lbl)

        self.muscriptor_selector = SlidingSegmentedControl(
            [("auto", "自动"), ("small", "Small"), ("medium", "Medium"), ("large", "Large")],
            initial_value=self._muscriptor_variant,
            compact=True,
        )
        self.muscriptor_selector.selection_changed.connect(self._on_muscriptor_variant_changed)
        mus_flow.addWidget(self.muscriptor_selector)
        adv_layout.addWidget(mus_wrap)

        lang_wrap = QWidget()
        lang_flow = FlowLayout(lang_wrap, margin=0, h_spacing=8, v_spacing=4)
        lang_lbl = QLabel("人声语种")
        lang_lbl.setObjectName("ParamLabel")
        lang_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
        lang_flow.addWidget(lang_lbl)

        self.game_lang_selector = SlidingSegmentedControl(
            [("auto", "自动"), ("zh", "中文"), ("yue", "粤语"), ("ja", "日语"), ("en", "英语")],
            initial_value="auto",
            compact=True,
        )
        self.game_lang_selector.selection_changed.connect(lambda v: setattr(self, "_game_language", str(v)))
        lang_flow.addWidget(self.game_lang_selector)
        adv_layout.addWidget(lang_wrap)

        pedal_wrap = QWidget()
        pedal_flow = FlowLayout(pedal_wrap, margin=0, h_spacing=8, v_spacing=4)
        pedal_lbl = QLabel("钢琴延音")
        pedal_lbl.setObjectName("ParamLabel")
        pedal_lbl.setFont(resolve_serif_font(9.0, title=True, bold=True))
        pedal_flow.addWidget(pedal_lbl)

        self.piano_pedal_selector = SlidingSegmentedControl(
            [("bake", "饱满时值"), ("preserve_cc64", "专业踏板 CC64")],
            initial_value="bake",
            compact=True,
        )
        self.piano_pedal_selector.setToolTip(
            "饱满时值（推荐）：将延音踏板融入音符长度，兼容所有软件；\n"
            "专业踏板 CC64：保留原始离键与独立 CC64 曲线，适合 Kontakt / Pianoteq。"
        )
        self.piano_pedal_selector.selection_changed.connect(lambda v: setattr(self, "_piano_pedal_mode", str(v)))
        pedal_flow.addWidget(self.piano_pedal_selector)
        adv_layout.addWidget(pedal_wrap)

        # 底层各轨引擎状态速查（仅放在进阶抽屉最底端，供专业用户核对）
        self.direct_sota_route_label = QLabel("")
        self.direct_sota_route_label.setObjectName("MutedHint")
        self.direct_sota_route_label.setFont(resolve_serif_font(8.4))
        self.direct_sota_route_label.setWordWrap(True)
        adv_layout.addWidget(self.direct_sota_route_label)

        oc_layout.addWidget(self.advanced_drawer)
        col.addWidget(opts_card)
        col.addStretch()

        scroll.setWidget(container)
        return scroll

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(350)
        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 0, 0, 0)
        col.setSpacing(9)

        # ---- A. 待处理曲目单 ----
        self.queue_card = FileDropSectionCard()
        self.queue_card.paths_dropped.connect(self._enqueue_paths)
        qc_layout = QVBoxLayout(self.queue_card)
        qc_layout.setContentsMargins(13, 9, 13, 10)
        qc_layout.setSpacing(7)

        self.queue_count_pill = QLabel("待处理 0 首")
        self.queue_count_pill.setObjectName("FaintHint")
        self.queue_count_pill.setFont(resolve_serif_font(8.8))
        qc_layout.addLayout(build_folio_header("待处理曲目", right_widget=self.queue_count_pill))

        q_top_wrap = QWidget()
        q_top_flow = FlowLayout(q_top_wrap, margin=0, h_spacing=6, v_spacing=5)

        self.btn_add_files = QPushButton("+ 添加音频")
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

        self.btn_clear_queue = QPushButton("清空")
        self.btn_clear_queue.setObjectName("SecondaryButton")
        self.btn_clear_queue.clicked.connect(self._clear_queue)
        q_top_flow.addWidget(self.btn_clear_queue)
        qc_layout.addWidget(q_top_wrap)

        self.queue_list = AudioDropListWidget()
        self.queue_list.setMinimumHeight(115)
        self.queue_list.paths_dropped.connect(self._enqueue_paths)
        qc_layout.addWidget(self.queue_list, stretch=1)
        col.addWidget(self.queue_card, stretch=3)

        # ---- B. 输出目录、主操作按钮与进度槽 ----
        run_card = QFrame()
        run_card.setObjectName("SectionCard")
        rc_layout = QVBoxLayout(run_card)
        rc_layout.setContentsMargins(13, 9, 13, 10)
        rc_layout.setSpacing(7)

        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        out_lbl = QLabel("输出目录")
        out_lbl.setObjectName("ParamLabel")
        out_lbl.setFont(resolve_serif_font(9.2, title=True, bold=True))
        out_row.addWidget(out_lbl)

        self.output_dir_edit = QLineEdit(str((self.base_dir / "output").resolve()))
        self.output_dir_edit.editingFinished.connect(self._on_output_dir_edited)
        out_row.addWidget(self.output_dir_edit, stretch=1)

        btn_pick_out = QPushButton("浏览")
        btn_pick_out.setObjectName("SecondaryButton")
        btn_pick_out.clicked.connect(self._browse_output_dir)
        out_row.addWidget(btn_pick_out)

        btn_open_out = QPushButton("打开目录")
        btn_open_out.setObjectName("SecondaryButton")
        btn_open_out.clicked.connect(self._open_output_dir)
        out_row.addWidget(btn_open_out)
        rc_layout.addLayout(out_row)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        cta_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.btn_start = EngravedInkButton("开始拆分音轨", hero=True)
        self.btn_start.clicked.connect(self._start_separation)
        cta_row.addWidget(self.btn_start, stretch=1)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setFixedHeight(44)
        self.btn_stop.setMinimumWidth(74)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_separation)
        cta_row.addWidget(self.btn_stop)
        rc_layout.addLayout(cta_row)

        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        self.status_label = RunStatusLabel("拖入音频文件后点击上方按钮即可开始")
        self.status_label.setObjectName("MutedHint")
        self.status_label.setFont(resolve_serif_font(9.0))
        status_row.addWidget(self.status_label, stretch=1)

        self.status_pct_label = QLabel("总进度  0%")
        self.status_pct_label.setObjectName("ParamLabel")
        status_row.addWidget(self.status_pct_label)
        rc_layout.addLayout(status_row)
        self.progress_bar = SmoothProgressBar()
        rc_layout.addWidget(self.progress_bar)
        self.run_details = RunDetails()
        rc_layout.addWidget(self.run_details)
        self.wait_panel = QWidget()
        wait_row = QHBoxLayout(self.wait_panel)
        wait_row.setContentsMargins(0, 0, 0, 0)
        self.wait_label = RunStatusLabel("")
        self.wait_label.setStyleSheet(f"color: {PALETTE['brass_note']};")
        wait_row.addWidget(self.wait_label, 1)
        self.wait_help = QPushButton("如何检查负载")
        self.wait_help.setObjectName("SecondaryButton")
        self.wait_help.setStyleSheet("padding: 3px 9px; font-size: 12px;")
        self.wait_help.clicked.connect(self._show_wait_help)
        wait_row.addWidget(self.wait_help)
        self.wait_panel.hide()
        rc_layout.addWidget(self.wait_panel)
        self.run_details.wait_changed.connect(self._on_wait_changed)

        col.addWidget(run_card)

        # ---- C. 成果工作区（默认展示，一键快捷预览） / 运行日志（可一键切换） ----
        shelf_card = QFrame()
        shelf_card.setObjectName("SectionCard")
        sc_layout = QVBoxLayout(shelf_card)
        sc_layout.setContentsMargins(13, 8, 13, 10)
        sc_layout.setSpacing(7)

        shelf_top = QHBoxLayout()
        shelf_top.setSpacing(8)
        self.right_bottom_tabs = SlidingSegmentedControl(
            [
                ("results", "成谱成果区"),
                ("logs", "运行日志"),
            ],
            initial_value="results",
            compact=True,
        )
        self.right_bottom_tabs.selection_changed.connect(self._on_bottom_tab_changed)
        shelf_top.addWidget(self.right_bottom_tabs)
        shelf_top.addStretch()

        self.btn_refresh_results = QPushButton("刷新")
        self.btn_refresh_results.setObjectName("SecondaryButton")
        self.btn_refresh_results.setStyleSheet("padding: 2px 9px; font-size: 11px;")
        self.btn_refresh_results.clicked.connect(self.refresh_output_workspace)
        shelf_top.addWidget(self.btn_refresh_results)

        self.btn_copy_log = QPushButton("复制日志")
        self.btn_copy_log.setObjectName("SecondaryButton")
        self.btn_copy_log.setStyleSheet("padding: 2px 9px; font-size: 11px;")
        self.btn_copy_log.clicked.connect(self._copy_logs)
        self.btn_copy_log.setVisible(False)
        shelf_top.addWidget(self.btn_copy_log)

        self.btn_clear_log = QPushButton("清空日志")
        self.btn_clear_log.setObjectName("SecondaryButton")
        self.btn_clear_log.setStyleSheet("padding: 2px 9px; font-size: 11px;")
        self.btn_clear_log.clicked.connect(lambda: self.log_console.clear())
        self.btn_clear_log.setVisible(False)
        shelf_top.addWidget(self.btn_clear_log)
        sc_layout.addLayout(shelf_top)

        # 完成后的温和快捷预览提示横幅（不弹窗打断，直接一键预览）
        self.quick_preview_banner = QFrame()
        self.quick_preview_banner.setObjectName("VramBanner")
        qp_lay = QHBoxLayout(self.quick_preview_banner)
        qp_lay.setContentsMargins(10, 6, 10, 6)
        qp_lay.setSpacing(8)

        self.quick_preview_label = SvgIconLabel("")
        self.quick_preview_label.setFont(resolve_serif_font(8.9, bold=True))
        self.quick_preview_label.setStyleSheet(f"color: {PALETTE['ink_deep']};")
        self.quick_preview_label.setWordWrap(True)
        qp_lay.addWidget(self.quick_preview_label, stretch=1)

        self.btn_quick_preview_now = EngravedInkButton("进入编曲台", hero=False)
        self.btn_quick_preview_now.setIcon(svg_icon("play", PALETTE["seal_ink_fg"], size=11))
        self.btn_quick_preview_now.setIconSize(QSize(11, 11))
        self.btn_quick_preview_now.setFixedHeight(28)
        self.btn_quick_preview_now.clicked.connect(self._open_last_midi_in_editor)
        qp_lay.addWidget(self.btn_quick_preview_now)

        btn_dismiss_qp = QPushButton("")
        btn_dismiss_qp.setIcon(svg_icon("cross", PALETTE["ink_sub"], size=11))
        btn_dismiss_qp.setIconSize(QSize(11, 11))
        btn_dismiss_qp.setToolTip("收起提示")
        btn_dismiss_qp.setObjectName("SecondaryButton")
        btn_dismiss_qp.setFixedSize(24, 24)
        btn_dismiss_qp.setStyleSheet("padding: 0;")
        btn_dismiss_qp.clicked.connect(lambda: self.quick_preview_banner.setVisible(False))
        qp_lay.addWidget(btn_dismiss_qp)
        self.quick_preview_banner.setVisible(False)
        sc_layout.addWidget(self.quick_preview_banner)

        self.bottom_stack = QStackedWidget()

        # 页 0：成果卡片滚动区
        self.results_scroll = VerticalScrollArea()
        self.results_scroll.setWidgetResizable(True)
        self.results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results_scroll.viewport().setAutoFillBackground(False)
        self._results_inner = QWidget()
        self._results_inner.setObjectName("ScrollContent")
        self._results_layout = QVBoxLayout(self._results_inner)
        self._results_layout.setContentsMargins(0, 0, 4, 2)
        self._results_layout.setSpacing(6)
        self.results_scroll.setWidget(self._results_inner)
        self.bottom_stack.addWidget(self.results_scroll)

        # 页 1：详细运行日志
        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(3000)
        self.bottom_stack.addWidget(self.log_console)

        sc_layout.addWidget(self.bottom_stack, stretch=1)
        col.addWidget(shelf_card, stretch=4)
        return panel

    # ================= 成果工作区渲染与刷新 =================

    def _on_bottom_tab_changed(self, tab_id: object) -> None:
        is_res = str(tab_id) == "results"
        self.bottom_stack.setCurrentIndex(0 if is_res else 1)
        self.btn_refresh_results.setVisible(is_res)
        self.btn_copy_log.setVisible(not is_res)
        self.btn_clear_log.setVisible(not is_res)

    def _copy_logs(self) -> None:
        """将当前运行日志全文复制到系统剪贴板，并在按钮上给出短暂反馈。"""
        if self.btn_copy_log.minimumWidth() == 0 and self.btn_copy_log.width() > 0:
            # 锁定原宽度，避免切换提示文案时引起右侧“清空日志”按钮左右跳动
            self.btn_copy_log.setMinimumWidth(self.btn_copy_log.width())
        text = self.log_console.toPlainText()
        if not text:
            self.btn_copy_log.setText("暂无日志")
            self._copy_log_reset_timer.start(1500)
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.btn_copy_log.setText("已复制")
        self._copy_log_reset_timer.start(1500)

    def _on_output_dir_edited(self) -> None:
        out_str = self.output_dir_edit.text().strip()
        if out_str:
            self.output_dir_changed.emit(out_str)
        self.refresh_output_workspace()

    def refresh_output_workspace(self) -> None:
        """合并本次会话新产出与输出目录最近生成的 MIDI 曲目，渲染快捷预览卡片。"""
        out_dir = Path(self.output_dir_edit.text().strip() or (self.base_dir / "output"))
        entries: List[WorkspaceOutputEntry] = []
        seen_folders = set()

        # 1. 本次会话刚完成的条目置顶
        for item in self._session_outputs:
            valid_midis = [(lbl, p) for lbl, p in item.midi_files if p.is_file()]
            if not valid_midis and not item.folder_path.is_dir():
                continue
            entries.append(item)
            seen_folders.add(str(item.folder_path.resolve()))

        # 2. 扫描输出目录中历史/已有 MIDI 成谱按曲目聚合
        scanned = scan_workspace_midis(out_dir, limit=40)
        grouped: Dict[str, List[Dict[str, object]]] = {}
        group_order: List[str] = []
        for rec in scanned:
            mp = Path(str(rec["path"]))
            folder = mp.parent.parent if mp.parent.name.lower() in ("midi", "midis", "scores") else mp.parent
            key = str(folder.resolve())
            if key in seen_folders:
                continue
            if key not in grouped:
                grouped[key] = []
                group_order.append(key)
            grouped[key].append(rec)

        for key in group_order[:12]:
            recs = grouped[key]
            folder = Path(key)
            midi_pairs = [(str(r["role"]), Path(str(r["path"]))) for r in recs]
            # 优先把“多轨总谱”放首位
            midi_pairs.sort(key=lambda pair: (0 if pair[0] == "多轨总谱" else 1, pair[0]))
            primary = midi_pairs[0][1] if midi_pairs else None
            ref_audio = find_matching_reference_audio(primary) if primary else None
            audio_count = 0
            try:
                audio_count = sum(
                    1 for f in folder.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
                )
            except OSError:
                pass
            entries.append(
                WorkspaceOutputEntry(
                    song_title=str(recs[0]["song"]),
                    folder_path=folder,
                    midi_files=midi_pairs,
                    primary_midi=primary,
                    reference_audio=ref_audio,
                    stem_audio_count=audio_count,
                    is_fresh=False,
                )
            )

        # 清空并重绘卡片
        while self._results_layout.count():
            child = self._results_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()

        if not entries:
            empty_lbl = QLabel("转换完成后的分轨与 MIDI 乐谱会自动出现在这里，点击「快捷预览」即可直接试听与修音。")
            empty_lbl.setObjectName("FaintHint")
            empty_lbl.setFont(resolve_serif_font(9.0))
            empty_lbl.setWordWrap(True)
            empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_lbl.setContentsMargins(16, 26, 16, 26)
            self._results_layout.addWidget(empty_lbl)
        else:
            for entry in entries:
                card = _OutputResultCard(entry)
                card.preview_requested.connect(self.request_open_midi_editor.emit)
                self._results_layout.addWidget(card)
        self._results_layout.addStretch()
        self.results_scroll.sync_content_width()

    # ================= 模型就绪检测、模式门控与进阶参数联动 =================

    def _effective_six_stem_mode_id(self) -> str:
        """将统一的“六轨全乐器分离”卡片映射为实际后端工作流模式（混合 vs 单模型直出）。"""
        if self._six_stem_engine == "direct":
            return "six_stem_direct"
        # 若用户仅下载了 SW-Fixed 而未下 Leap Xe，自动兼容使用单模型直出
        if not get_missing_models_for_mode("six_stem_direct", self.models_dir) and get_missing_models_for_mode(
            "six_stem_hybrid", self.models_dir
        ):
            return "six_stem_direct"
        return "six_stem_hybrid"

    def _card_id_for_mode(self, mode_id: Optional[str]) -> Optional[str]:
        if mode_id == "six_stem_direct":
            return "six_stem_hybrid"
        return mode_id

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
        whole_song = profile in SONG_PROFILES
        self.song_method_selector.setVisible(whole_song)
        if profile in SONG_PROFILES and profile != "auto":
            self.song_method_selector.set_current_value(profile, emit=False, animate=False)
        self._direct_midi_profile = str(self.song_method_selector.current_value() if whole_song else profile)
        self._update_cta_label()
        self._refresh_direct_midi_status()
        self._update_vram_estimate()
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(0, self.left_scroll.sync_content_width)

    def _restore_direct_profile(self, profile: str) -> None:
        """组件下载完毕后，恢复请求下载时的乐器和整曲处理方式。"""
        if profile in SONG_PROFILES:
            self.song_method_selector.set_current_value(profile, emit=False, animate=False)
            profile = "auto"
        self.direct_target_selector.set_current_value(profile, emit=True, animate=False)

    def _refresh_other_refine_controls(self) -> None:
        """根据当前选中模式与模型就绪度更新「Other 细拆为弦乐/管乐/合成器」开关区。"""
        supports_refine = self._selected_mode_id in OTHER_REFINE_SUPPORTED_MODES
        self.other_refine_box.setVisible(supports_refine)
        missing_ref = get_missing_models_for_other_refine(self.models_dir)
        if not missing_ref:
            self.other_refine_badge.set_leading_icon("check", PALETTE["ink_body"], size=11, gap=4)
            self.other_refine_badge.setText("已就绪")
            self.other_refine_badge.setObjectName("BadgeReady")
        else:
            self.other_refine_badge.set_leading_icon(None)
            self.other_refine_badge.setText(
                f"下载 {download_size(missing_ref)}"
            )
            self.other_refine_badge.setObjectName("BadgeMissing")
            if self.chk_refine_other.isChecked():
                self.chk_refine_other.blockSignals(True)
                self.chk_refine_other.setChecked(False)
                self.chk_refine_other.blockSignals(False)
            if self.chk_direct_refine_other.isChecked():
                self.chk_direct_refine_other.blockSignals(True)
                self.chk_direct_refine_other.setChecked(False)
                self.chk_direct_refine_other.blockSignals(False)
        repolish(self.other_refine_badge)

        refine_active = supports_refine and self.chk_refine_other.isChecked()
        for tid in ("strings", "wind"):
            chk = self._midi_target_checks.get(tid)
            if chk is not None:
                chk.setEnabled(refine_active)
                chk.setToolTip("" if refine_active else "开启上方「细拆其他轨」后可用")

    def _prompt_missing_other_refine_models(self, unlock_key: str) -> None:
        missing = get_missing_models_for_other_refine(self.models_dir)
        if not missing:
            return
        dlg = MissingModelsDialog(
            mode_spec=None,
            custom_title="弦乐与管乐细分",
            missing_models=missing,
            parent=self,
        )
        choice = dlg.exec()
        if choice == MissingModelsDialog.ACTION_DOWNLOAD:
            self.request_download_models.emit([m.model_id for m in missing], unlock_key)
        elif choice == MissingModelsDialog.ACTION_OPEN_CENTER:
            self.request_open_model_center.emit()

    def _on_refine_other_toggled(self, checked: bool) -> None:
        if checked:
            missing = get_missing_models_for_other_refine(self.models_dir)
            if missing:
                self.chk_refine_other.blockSignals(True)
                self.chk_refine_other.setChecked(False)
                self.chk_refine_other.blockSignals(False)
                self._prompt_missing_other_refine_models("other_refine:separate")
                return
            # 开启细拆时自动勾选弓弦乐、管乐与合成器/竖琴/定音鼓目标（残余铺底将由方案 A 自动静音不吵耳）
            for tid in ("strings", "wind", "other"):
                chk = self._midi_target_checks.get(tid)
                if chk is not None:
                    chk.setEnabled(True)
                    chk.blockSignals(True)
                    chk.setChecked(True)
                    chk.blockSignals(False)
        self._refresh_other_refine_controls()
        self._refresh_midi_readiness_hint()
        self._update_vram_estimate()

    def _on_direct_refine_other_toggled(self, checked: bool) -> None:
        if checked:
            missing = get_missing_models_for_other_refine(self.models_dir)
            if missing:
                self.chk_direct_refine_other.blockSignals(True)
                self.chk_direct_refine_other.setChecked(False)
                self.chk_direct_refine_other.blockSignals(False)
                self._prompt_missing_other_refine_models("other_refine:midi_direct")
                return
        self._refresh_direct_midi_status()
        self._update_vram_estimate()

    def _direct_missing(self):
        missing = get_missing_models_for_direct_midi(
            self._direct_midi_profile, self.models_dir,
            refine_other_stems=self._direct_midi_profile in STEM_SCORE_PROFILES and self.chk_direct_refine_other.isChecked(),
            muscriptor_variant=self._muscriptor_variant,
            recommended_muscriptor=f"muscriptor_{self.hw_info.recommended_muscriptor_variant}",
            vram_gb=self.hw_info.vram_gb,
        )
        if self.chk_follow_beats.isChecked() and not get_model_status("beat_this", self.models_dir).is_ready:
            missing.append(MODEL_SPECS["beat_this"])
        return missing

    def _palette_available(self) -> bool:
        if self._workflow_kind == "midi_only":
            return self._direct_midi_profile in SONG_PROFILES
        return self.chk_export_midi.isChecked()

    def _choose_palette(self):
        dialog = PaletteDialog(self._palette, self)
        if dialog.exec():
            self._palette = dialog.choice()
            self._refresh_palette()
        dialog.deleteLater()

    def _refresh_palette(self):
        self.btn_palette.setVisible(self._palette_available())
        self.btn_palette.setText(f"转谱配器    {self._palette.summary}")
        names = [GM_NAMES[v] if isinstance(v, int) else v for v in self._palette.selected]
        self.btn_palette.setToolTip("、".join(names) or "可按乐器大类辅助识别，或锁定具体音色")

    def _refresh_direct_midi_status(self) -> None:
        self._refresh_palette()
        prof = MIDI_TARGET_PROFILES[self._direct_midi_profile]
        is_auto = self._direct_midi_profile in STEM_SCORE_PROFILES
        self.chk_direct_refine_other.setVisible(is_auto)
        self.chk_direct_keep_stems.setVisible(is_auto)
        if self._direct_midi_profile == "auto" and self.chk_direct_refine_other.isChecked():
            self.direct_profile_title.setText("管弦乐分轨转谱")
            self.direct_profile_desc.setText("把弦乐、管乐和其余伴奏再分开记谱，方便逐段听配器。处理时间会更长。")
        else:
            self.direct_profile_title.setText(prof.title)
            self.direct_profile_desc.setText(prof.subtitle)
        self.direct_profile_desc.setToolTip(
            "采样率低于 40 kHz 的录音会跳过鼓组。" if self._direct_midi_profile == "dettato" else ""
        )

        # 进阶抽屉底部保留极客可读的引擎就绪摘要
        route_rows = get_stem_sota_routing_table(
            self.models_dir,
            muscriptor_variant=self._muscriptor_variant,
            vram_gb=self.hw_info.vram_gb,
            recommended_variant=self.hw_info.recommended_muscriptor_variant,
        )
        route_text = " · ".join(f"{stem}({model_name}:{'就绪' if ok else '未备'})" for stem, model_name, ok in route_rows)
        self.direct_sota_route_label.setText(
            "速写使用 Dettato 的音符、修复、分组与鼓组模型。"
            if self._direct_midi_profile == "dettato" else f"当前扒谱引擎状态：{route_text}"
        )

        missing = self._direct_missing()
        if not missing:
            self.direct_profile_status.set_leading_icon("check", PALETTE["ink_body"], size=11, gap=4)
            self.direct_profile_status.setText("已就绪")
            self.direct_profile_status.setObjectName("BadgeReady")
        else:
            self.direct_profile_status.set_leading_icon(None)
            self.direct_profile_status.setText(
                f"下载约 {download_size(missing)}"
            )
            self.direct_profile_status.setObjectName("BadgeMissing")
        repolish(self.direct_profile_status)

    def _selected_midi_targets(self) -> Tuple[str, ...]:
        selected = tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if self._midi_target_checks[tid].isChecked())
        return selected or ("vocals", "piano", "drums")

    def _effective_midi_targets_for_mode(self) -> Tuple[str, ...]:
        selected = set(self._selected_midi_targets())
        if self._selected_mode_id == "vocal_inst":
            filtered = selected & {"vocals", "other"}
            return tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if tid in filtered)
        if self._selected_mode_id == "lead_backing":
            allowed = {"vocals"} if self.chk_skip_vocal.isChecked() else {"vocals", "other"}
            filtered = selected & allowed
            return tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if tid in filtered)
        refine_active = self._selected_mode_id in OTHER_REFINE_SUPPORTED_MODES and self.chk_refine_other.isChecked()
        if not refine_active:
            selected -= {"strings", "wind"}
        return tuple(tid for tid in MIDI_STEM_EXPORT_ORDER if tid in selected)

    def _on_export_midi_toggled(self, checked: bool) -> None:
        self._refresh_palette()
        self.midi_options_panel.set_expanded(checked, animate=self.isVisible())
        self._refresh_midi_readiness_hint()
        self._update_cta_label()
        self._update_vram_estimate()
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(230, self.left_scroll.sync_content_width)

    def _on_midi_option_changed(self, _checked: bool = False) -> None:
        self._refresh_midi_readiness_hint()
        self._update_vram_estimate()

    def _refresh_midi_readiness_hint(self) -> None:
        targets = self._effective_midi_targets_for_mode()
        if not targets:
            self.midi_readiness_hint.set_leading_icon(None)
            self.midi_readiness_hint.setText("提示：当前模式只输出人声或伴奏，请勾选「人声」/「其他伴奏」，或切至六轨分离。")
            self.midi_readiness_hint.setObjectName("LicenseNotice")
            repolish(self.midi_readiness_hint)
            return
        missing = get_missing_models_for_midi_targets(
            targets,
            self.models_dir,
            muscriptor_variant=self._muscriptor_variant,
            recommended_muscriptor=f"muscriptor_{self.hw_info.recommended_muscriptor_variant}",
            vram_gb=self.hw_info.vram_gb,
        )
        if not missing:
            self.midi_readiness_hint.set_leading_icon("check", PALETTE["ink_sub"], size=11, gap=4)
            self.midi_readiness_hint.setText("已准备好为选中的乐器记谱")
            self.midi_readiness_hint.setObjectName("LicenseNoticeMuted")
        else:
            self.midi_readiness_hint.set_leading_icon(None)
            self.midi_readiness_hint.setText(f"还需下载约 {download_size(missing)}，点开始后可一键下载")
            self.midi_readiness_hint.setObjectName("LicenseNotice")
        repolish(self.midi_readiness_hint)

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.btn_advanced_toggle.setIcon(
            svg_icon("chevron_down" if checked else "chevron_right", PALETTE["ink_sub"], size=12)
        )
        self.advanced_drawer.set_expanded(checked, animate=self.isVisible())
        if hasattr(self, "left_scroll"):
            QTimer.singleShot(0, self.left_scroll.sync_content_width)
            QTimer.singleShot(230, self.left_scroll.sync_content_width)

    def _on_six_stem_strategy_changed(self, val: object) -> None:
        self._six_stem_engine = str(val)
        if self._six_stem_engine == "hybrid_cascade":
            self._hybrid_strategy = "cascade"
        else:
            self._hybrid_strategy = "parallel"
        if self._selected_mode_id in ("six_stem_hybrid", "six_stem_direct"):
            self._selected_mode_id = self._effective_six_stem_mode_id()
        self.refresh_model_readiness(auto_pick_if_needed=False)

    def _on_preset_selected(self, preset: object) -> None:
        self._perf_preset = str(preset)
        vals = resolve_preset_parameters(self._perf_preset, self.hw_info)
        self._precision = str(vals["precision"])
        self._segment_size_override = int(vals["segment_size"])
        self._overlap = int(vals["overlap"])
        self.precision_selector.set_current_value(self._precision, emit=False, animate=True)
        self.segment_selector.set_current_value(self._segment_size_override, emit=False, animate=True)
        self.overlap_selector.set_current_value(self._overlap, emit=False, animate=True)
        variant = str(vals["muscriptor_variant"])
        self.muscriptor_selector.set_current_value(variant, emit=False, animate=True)
        self._on_muscriptor_variant_changed(variant)

    def _on_precision_changed(self, prec: object) -> None:
        self._precision = str(prec)
        self._update_vram_estimate()

    def _on_segment_changed(self, seg: object) -> None:
        self._segment_size_override = int(seg)
        self._update_vram_estimate()

    def _on_muscriptor_variant_changed(self, variant: object) -> None:
        self._muscriptor_variant = str(variant)
        self.variant_changed.emit(self._muscriptor_variant)
        self._refresh_midi_readiness_hint()
        self._refresh_direct_midi_status()
        self._update_vram_estimate()

    def _set_output_format(self, fmt: object) -> None:
        self._output_format = str(fmt)

    def _set_overlap(self, overlap: object) -> None:
        self._overlap = int(overlap)
        self._update_vram_estimate()

    def _update_cta_label(self) -> None:
        if self._is_running:
            return
        if self._workflow_kind == "midi_only":
            self.btn_start.setText({"dettato": "生成速写 MIDI", "fusion": "开始联合转谱"}.get(
                self._direct_midi_profile, "开始转写 MIDI 乐谱"))
        elif self.chk_export_midi.isChecked():
            self.btn_start.setText("开始拆分并转 MIDI")
        else:
            self.btn_start.setText("开始拆分音轨")

    def _update_vram_estimate(self) -> None:
        refine_flag = (
            self.chk_refine_other.isChecked()
            if self._workflow_kind == "separate"
            else (
                self.chk_direct_refine_other.isChecked()
                and self._direct_midi_profile in STEM_SCORE_PROFILES
            )
        )
        est = estimate_peak_vram(
            self.hw_info,
            workflow_kind=self._workflow_kind,
            mode_id=self._selected_mode_id,
            skip_vocal_extract=self.chk_skip_vocal.isChecked(),
            refine_other_stems=refine_flag,
            overlap=self._overlap,
            precision=self._precision,
            segment_size_override=self._segment_size_override,
            enable_midi=self.chk_export_midi.isChecked(),
            midi_targets=self._effective_midi_targets_for_mode(),
            direct_midi_profile=self._direct_midi_profile,
            direct_skip_separation=False,
            muscriptor_variant=self._muscriptor_variant,
            models_dir=self.models_dir,
        )
        self.vram_estimate_label.setText(est.label_text)
        obj_name = {"ok": "VramOk", "tight": "VramTight", "exceed": "VramExceed", "cpu": "VramOk"}.get(
            est.risk_level, "VramOk"
        )
        self.vram_estimate_label.setObjectName(obj_name)
        repolish(self.vram_estimate_label)

    def refresh_model_readiness(
        self,
        auto_pick_if_needed: bool = False,
        *,
        animate_context: Optional[bool] = None,
    ) -> None:
        """重新校验本地模型，更新 4 张主模式卡就绪态并在必要时自动选中可用模式。"""
        del animate_context
        skip_vocal = self.chk_skip_vocal.isChecked()
        ready_modes: List[str] = []

        for mid in ("vocal_inst", "six_stem_hybrid", "six_stem_direct", "lead_backing", "full_flagship"):
            missing = get_missing_models_for_mode(
                mid,
                self.models_dir,
                skip_vocal_extract=(skip_vocal if mid == "lead_backing" else False),
            )
            if not missing:
                ready_modes.append(mid)

        if self._selected_mode_id in ("six_stem_direct", "six_stem_hybrid"):
            self._selected_mode_id = self._effective_six_stem_mode_id()
        if self._selected_mode_id is not None and self._selected_mode_id not in ready_modes:
            self._selected_mode_id = None

        if self._selected_mode_id is None and auto_pick_if_needed and ready_modes:
            for preferred in ("six_stem_hybrid", "vocal_inst", "six_stem_direct", "lead_backing", "full_flagship"):
                if preferred in ready_modes:
                    self._selected_mode_id = preferred
                    break

        selected_card_id = self._card_id_for_mode(self._selected_mode_id)
        for card_id in PRIMARY_SEPARATION_CARD_ORDER:
            effective_mid = self._effective_six_stem_mode_id() if card_id == "six_stem_hybrid" else card_id
            missing = get_missing_models_for_mode(
                effective_mid,
                self.models_dir,
                skip_vocal_extract=(skip_vocal if effective_mid == "lead_backing" else False),
            )
            if card_id == "six_stem_hybrid":
                card = self._mode_cards[card_id]
                fast = effective_mid == "six_stem_direct"
                card.badge_label.setText("6 轨 · 快速" if fast else WORKFLOW_MODES[card_id].badge)
                card.subtitle_label.setText(
                    "一次分出人声、钢琴、吉他、贝斯、鼓和其他伴奏。更快，人声可能混入少量乐器声。"
                    if fast else WORKFLOW_MODES[card_id].subtitle
                )
            self._mode_cards[card_id].update_state(
                selected=(card_id == selected_card_id),
                missing_models=missing,
            )

        missing_sep = len(ready_modes) == 0 and self._workflow_kind == "separate"
        missing_sf = not discover_soundfonts(self.models_dir)
        if missing_sep and missing_sf:
            self.empty_model_banner_label.setText(
                "第一次用？点下面想做的事就能下载分轨组件；编曲台试听前也需要先下载 MIDI 音源。"
            )
        elif missing_sep:
            self.empty_model_banner_label.setText(
                "第一次用？点下面想做的事，就能下载需要的组件。钢琴独奏可以直接选「转 MIDI 乐谱 → 钢琴」。"
            )
        elif missing_sf:
            self.empty_model_banner_label.setText(
                "尚未下载 MIDI 试听音源，进入编曲台试听乐谱前需要先下载音源。"
            )
        self.empty_model_banner.setVisible(missing_sep or missing_sf)
        self._refresh_other_refine_controls()
        self._refresh_midi_readiness_hint()
        self._refresh_direct_midi_status()
        self._update_vram_estimate()

    def select_download_task(self, task: str) -> None:
        """从组件页回到用户选择的用途，不自动处理录音。"""
        if task in SONG_PROFILES:
            self.try_select_unlocked_mode("midi_direct:" + task)
        else:
            self.workflow_kind_selector.set_current_value("separate", emit=True, animate=False)
            self.try_select_unlocked_mode(task)
        self.left_scroll.verticalScrollBar().setValue(0)

    def try_select_unlocked_mode(self, mode_id: str) -> None:
        """在下载完成后自动校验并高亮选中目标模式。"""
        if mode_id == "other_refine:separate":
            self.refresh_model_readiness(auto_pick_if_needed=False)
            if not get_missing_models_for_other_refine(self.models_dir):
                self.workflow_kind_selector.set_current_value("separate", emit=True, animate=False)
                self.chk_refine_other.setChecked(True)
                self.append_log("[工作台] 弓弦乐与管乐细拆引擎已就绪，已自动开启「细拆其他轨」。")
            return
        if mode_id == "other_refine:midi_direct":
            self.refresh_model_readiness(auto_pick_if_needed=False)
            if not get_missing_models_for_other_refine(self.models_dir):
                self.workflow_kind_selector.set_current_value("midi_only", emit=True, animate=False)
                self._restore_direct_profile("auto")
                self.chk_direct_refine_other.setChecked(True)
                self.append_log("[工作台] 弓弦乐与管乐细拆引擎已就绪，已自动开启 8 轨深度扒谱。")
            return
        if mode_id.startswith("midi_direct:"):
            profile = mode_id.split(":", 1)[1]
            self.workflow_kind_selector.set_current_value("midi_only", emit=True, animate=False)
            self._restore_direct_profile(profile)
            self.refresh_model_readiness(auto_pick_if_needed=False)
            return

        self.refresh_model_readiness(auto_pick_if_needed=False)
        if mode_id not in WORKFLOW_MODES:
            return
        skip_vocal = self.chk_skip_vocal.isChecked() and mode_id == "lead_backing"
        if not get_missing_models_for_mode(mode_id, self.models_dir, skip_vocal_extract=skip_vocal):
            self._selected_mode_id = mode_id
            self.refresh_model_readiness(auto_pick_if_needed=False)
            self.append_log(f"[工作台] 引擎已就绪，已切换到「{WORKFLOW_MODES[mode_id].title}」。")

    def _on_mode_card_clicked(self, mode_id: str) -> None:
        if self._is_running:
            QMessageBox.information(self, "任务运行中", "请先等待当前任务完成或停止后再切换模式。")
            return

        effective_mid = self._effective_six_stem_mode_id() if mode_id in ("six_stem_hybrid", "six_stem_direct") else mode_id
        skip_vocal = self.chk_skip_vocal.isChecked() and effective_mid == "lead_backing"
        missing = get_missing_models_for_mode(
            effective_mid,
            self.models_dir,
            skip_vocal_extract=skip_vocal,
        )

        if not missing:
            self._selected_mode_id = effective_mid
            self.refresh_model_readiness(auto_pick_if_needed=False)
            return

        can_pure_vocal_fallback = (
            effective_mid == "lead_backing"
            and get_model_status("karaoke_anvuew", self.models_dir).is_ready
        )
        dlg = MissingModelsDialog(
            mode_spec=WORKFLOW_MODES[effective_mid],
            missing_models=missing,
            can_use_pure_vocal_fallback=can_pure_vocal_fallback,
            parent=self,
        )
        choice = dlg.exec()
        if choice == MissingModelsDialog.ACTION_DOWNLOAD:
            self.request_download_models.emit([m.model_id for m in missing], effective_mid)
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

    # ================= 队列管理 =================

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

    def _on_track_completed(self, track_result: object) -> None:
        src_file = getattr(track_result, "input_file", track_result)
        target = Path(str(src_file)).resolve()
        matched_row = next(
            (idx for idx, p in enumerate(self._queued_files) if p.resolve() == target),
            -1,
        )
        if matched_row >= 0:
            self.queue_list.trigger_row_slide_out(matched_row)
            self._queued_files.pop(matched_row)
            self._render_queue()
            self.append_log(f"[完成] 《{target.name}》处理完成，已自动移出曲目单")

        if hasattr(track_result, "generated_files"):
            latest_midi_entry = self._record_batch_outputs([track_result], clear_previous_fresh=False)
            if latest_midi_entry is not None:
                self._show_quick_preview_banner(latest_midi_entry)

    def _render_queue(self) -> None:
        self.queue_list.clear()
        note_icon = svg_icon("note", PALETTE["brass_note"], size=13)
        for path in self._queued_files:
            size_mb = path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0
            folder_name = path.parent.name or str(path.parent)
            item = QListWidgetItem(note_icon, f"{path.name}   ·   {folder_name}   ({size_mb:.1f} MB)")
            item.setToolTip(str(path))
            self.queue_list.addItem(item)
        self.queue_count_pill.setText(f"待处理 {len(self._queued_files)} 首")

    def _browse_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择输出目录", self.output_dir_edit.text().strip())
        if chosen:
            self.output_dir_edit.setText(chosen)
            self.output_dir_changed.emit(chosen)
            self.refresh_output_workspace()

    def _open_output_dir(self) -> None:
        out_path = Path(self.output_dir_edit.text().strip() or (self.base_dir / "output"))
        out_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_path)))

    def _open_last_midi_in_editor(self) -> None:
        if self._last_midi_path and self._last_midi_path.is_file():
            self.request_open_midi_editor.emit(
                str(self._last_midi_path),
                str(self._last_midi_ref_audio or ""),
            )
            return
        self.request_open_midi_editor.emit("", "")

    # ================= 执行控制 =================

    def is_running(self) -> bool:
        return self._is_running

    def _set_running_state(self, running: bool) -> None:
        self._stopping = False
        if running and not self._is_running:
            self._stage_error = ""
            self.run_details.begin()
        elif not running:
            self.run_details.finish()
        self._is_running = running
        self.btn_start.setEnabled(not running)
        self.btn_palette.setEnabled(not running)
        run_text = "正在转写 MIDI 乐谱…" if self._workflow_kind == "midi_only" else "正在拆分音轨…"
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
            QMessageBox.information(self, "曲目单为空", "请先将要处理的音频文件拖入右侧曲目区，或点击「+ 添加音频」。")
            return

        out_dir = Path(self.output_dir_edit.text().strip() or (self.base_dir / "output"))
        self.output_dir_changed.emit(str(out_dir))

        if self._workflow_kind == "midi_only":
            direct_refine = self._direct_midi_profile in STEM_SCORE_PROFILES and self.chk_direct_refine_other.isChecked()
            missing_midi = self._direct_missing()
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
                palette=self._palette if self._palette_available() else Palette(),
                target_profile=self._direct_midi_profile,
                input_files=tuple(self._queued_files),
                output_dir=out_dir,
                precision=self._precision,
                muscriptor_variant=self._muscriptor_variant,
                game_language=self._game_language,
                piano_pedal_mode=self._piano_pedal_mode,
                keep_separated_stems=self._direct_midi_profile in STEM_SCORE_PROFILES and self.chk_direct_keep_stems.isChecked(),
                follow_beats=self.chk_follow_beats.isChecked(),
                overlap=self._overlap,
                segment_size_override=self._segment_size_override,
                use_autocast=(self._precision in ("BF16", "FP16")) and self.hw_info.cuda_available,
                refine_other_stems=direct_refine,
                other_refine_tta=self.chk_other_tta.isChecked(),
                symphonic_merge_bass=self.chk_symphonic_bass_merge.isChecked(),
            )
            self._launch_worker(_DirectMidiWorker, direct_cfg, "正在加载扒谱引擎...")
            return

        if not self._selected_mode_id:
            QMessageBox.warning(
                self,
                "尚未选择可用模式",
                "请先点选左侧已就绪的分离方式；如果提示缺少引擎，点击卡片即可一键下载。",
            )
            return

        skip_vocal = self.chk_skip_vocal.isChecked() and self._selected_mode_id == "lead_backing"
        refine_other = (
            self.chk_refine_other.isChecked() and self._selected_mode_id in OTHER_REFINE_SUPPORTED_MODES
        )
        missing = get_missing_models_for_mode(
            self._selected_mode_id,
            self.models_dir,
            skip_vocal_extract=skip_vocal,
            refine_other_stems=refine_other,
        )
        if missing:
            self.refresh_model_readiness(auto_pick_if_needed=False)
            self._on_mode_card_clicked(self._selected_mode_id)
            return

        enable_midi = self.chk_export_midi.isChecked()
        midi_targets = self._effective_midi_targets_for_mode()
        if enable_midi:
            effective_targets = midi_targets
            if not effective_targets:
                QMessageBox.information(
                    self,
                    "未匹配到可转谱轨道",
                    "当前分离模式仅产出人声或伴奏，请勾选「人声」/「其他伴奏」，或切换为六轨全乐器分离。",
                )
                return
            missing_midi = get_missing_models_for_midi_targets(
                effective_targets,
                self.models_dir,
                muscriptor_variant=self._muscriptor_variant,
                recommended_muscriptor=f"muscriptor_{self.hw_info.recommended_muscriptor_variant}",
                vram_gb=self.hw_info.vram_gb,
            )
            if missing_midi:
                dlg = MissingModelsDialog(
                    mode_spec=WORKFLOW_MODES[self._selected_mode_id],
                    custom_title=f"{WORKFLOW_MODES[self._selected_mode_id].title} + 转 MIDI",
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
            palette=self._palette if enable_midi else Palette(),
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
            refine_other_stems=refine_other,
            other_refine_tta=self.chk_other_tta.isChecked(),
            symphonic_merge_bass=self.chk_symphonic_bass_merge.isChecked(),
        )
        self._launch_worker(_SeparationWorker, config, "正在准备推理环境...")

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
        self.status_pct_label.setText("总进度  0%")
        self.status_label.setText(initial_status)
        self.quick_preview_banner.setVisible(False)
        if any(old.is_fresh for old in self._session_outputs):
            for old in self._session_outputs:
                old.is_fresh = False
            self.refresh_output_workspace()
        self._set_running_state(True)
        self._thread.start()

    def _stop_separation(self) -> None:
        if self._runner is not None and self._is_running:
            self._stopping = True
            self.append_log("[停止] 正在中止当前任务，未完成曲目保留在曲单中...")
            self.status_label.setText("正在停止当前任务...")
            self.run_details.set_step(None)
            self.run_details.stop_watching()
            self.btn_stop.setEnabled(False)
            self._runner.cancel()

    def _on_progress_changed(self, prog: BatchProgress) -> None:
        if self._stopping or not self._is_running:
            return
        if self.run_details.set_stage(prog):
            self._stage_error = ""
        self.progress_bar.setAnimatedPercent(prog.overall_percent)
        self.status_pct_label.setText(f"总进度  {round(prog.overall_percent)}%")
        self.status_label.setText(
            f"[{prog.track_index}/{prog.total_tracks}] {prog.stage_title} · {prog.track_name}"
        )

    def _show_quick_preview_banner(self, entry: WorkspaceOutputEntry) -> None:
        """更新快捷预览横幅，提示刚产出 MIDI 的曲目。"""
        if entry.primary_midi is None:
            return
        self._last_midi_path = entry.primary_midi
        self._last_midi_ref_audio = entry.reference_audio
        self.quick_preview_label.set_leading_icon("check", PALETTE["brass_note"], size=12, gap=5)
        self.quick_preview_label.setText(
            f"《{entry.song_title}》已转出 MIDI 乐谱，可立即试听与快速修音"
        )
        if not self.quick_preview_banner.isVisible():
            self.quick_preview_banner.setVisible(True)
            fade_in_widget(self.quick_preview_banner, duration=200)

    def _on_wait_changed(self, waiting: bool) -> None:
        self.wait_panel.setVisible(waiting)
        if not waiting:
            return
        if self._stage_error:
            message = f"日志报错 · {self._stage_error}"
            self.wait_help.setText("查看错误")
        else:
            step = self.run_details.step
            scope = "本轮" if step and not step.done else "总"
            message = f"{scope}进度仍为 0%，已有 {WAIT_SECONDS // 60} 分钟未推进"
            self.wait_help.setText("如何检查负载")
        self.wait_label.setText(message)
        self.log_console.appendPlainText(f"[进度提醒] {message}。任务未自动停止。")

    def _show_wait_help(self) -> None:
        if self._stage_error:
            self.right_bottom_tabs.set_current_value("logs", emit=True, animate=True)
            detail = error_advice(self._stage_error) or "可在「运行日志」查看上下文并复制日志。"
            text = f"{self._stage_error}\n\n{detail}\n任务仍在运行，模型可能正在重试。"
        else:
            text = load_guide(self.hw_info.cuda_available)
        box = QMessageBox(self)
        box.setWindowTitle("查看运行情况")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.button(QMessageBox.StandardButton.Ok).setText("知道了")
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _record_batch_outputs(
        self,
        results: list,
        *,
        clear_previous_fresh: bool = True,
    ) -> Optional[WorkspaceOutputEntry]:
        """将刚完成的作业结果整理为成果卡片并置顶显示。"""
        if clear_previous_fresh:
            # 取消旧条目的“刚完成”高亮
            for old in self._session_outputs:
                old.is_fresh = False

        latest_with_midi: Optional[WorkspaceOutputEntry] = None
        for item in results or []:
            gen = [Path(p) for p in (getattr(item, "generated_files", ()) or ()) if Path(p).is_file()]
            if not gen:
                continue
            midis = [p for p in gen if p.suffix.lower() in (".mid", ".midi")]
            audios = [p for p in gen if p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS]
            midi_pairs = [(_friendly_midi_role_label(p), p) for p in midis]
            midi_pairs.sort(key=lambda pair: (0 if pair[0] == "多轨总谱" else 1, pair[0]))

            primary_midi = midi_pairs[0][1] if midi_pairs else None
            src_in = getattr(item, "input_file", None)
            ref_audio = Path(src_in) if src_in and Path(src_in).is_file() else (
                find_matching_reference_audio(primary_midi) if primary_midi else None
            )
            out_folder = Path(
                getattr(item, "track_output_dir", None)
                or getattr(item, "output_dir", None)
                or gen[0].parent
            )
            song_title = Path(src_in).stem if src_in else out_folder.name

            entry = WorkspaceOutputEntry(
                song_title=song_title,
                folder_path=out_folder,
                midi_files=midi_pairs,
                primary_midi=primary_midi,
                reference_audio=ref_audio,
                stem_audio_count=len(audios),
                is_fresh=True,
            )
            self._session_outputs = [
                e for e in self._session_outputs if e.folder_path.resolve() != out_folder.resolve()
            ]
            self._session_outputs.insert(0, entry)
            if primary_midi is not None:
                latest_with_midi = entry

        self._session_outputs = self._session_outputs[:15]
        self.refresh_output_workspace()
        return latest_with_midi

    def _on_batch_finished(self, ok: bool, summary: str, results: list) -> None:
        self._set_running_state(False)
        if ok:
            if self._worker and self._worker.config.palette.mode != "auto":
                choice = self._worker.config.palette
                if not choice.allow_others and not any(
                    p.suffix.lower() in (".mid", ".midi") for r in results for p in r.generated_files
                ):
                    summary = "没有符合配器的 MIDI 音符。请检查乐器选择，或允许其他乐器出现。"
            self.progress_bar.setAnimatedPercent(100)
            self.status_pct_label.setText("总进度  100%")
            self.status_label.setText(summary)
            fade_in_widget(self.status_label, duration=200)

            latest_midi_entry = self._record_batch_outputs(results)
            self.right_bottom_tabs.set_current_value("results", emit=True, animate=True)
            if latest_midi_entry is not None and latest_midi_entry.primary_midi is not None:
                self._show_quick_preview_banner(latest_midi_entry)
            else:
                self.quick_preview_banner.setVisible(False)
                QMessageBox.information(self, "处理完成", summary)
        else:
            if "中止" in summary:
                self.status_label.setText("已停止，未完成曲目保留在曲单中")
                self.append_log(f"[系统] {summary}")
            else:
                self.status_label.setText("执行遇到错误，已切至运行日志查看详情")
                self.append_log(f"[错误] {summary}")
                self.right_bottom_tabs.set_current_value("logs", emit=True, animate=True)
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
        if self._is_running and not self._stopping:
            step = parse_step_progress(text)
            previous = self.run_details.step
            if text.lstrip().startswith("启动模型：") or "关闭混合精度重试" in text:
                self._stage_error = ""
                self.run_details.restart_watch()
            elif step or (previous and previous.done == previous.total):
                if step and step.done and (not previous or step.done != previous.done):
                    self._stage_error = ""
                self.run_details.set_step(step)
            error = model_error_line(text)
            if error and error != self._stage_error:
                self._stage_error = error
                if self.run_details.waiting:
                    self._on_wait_changed(True)
        self.log_console.appendPlainText(text)
        sb = self.log_console.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def shutdown(self) -> None:
        if self._runner is not None:
            self._runner.cancel()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
