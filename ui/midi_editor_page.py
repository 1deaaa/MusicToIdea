"""MIDI 校谱试听台页面：懒加载 GPU 加速 QWebEngineView、原生文件拖放拦截与 QWebChannel 桥接。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QObject, QUrl, Qt, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent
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

from core.downloader import import_custom_soundfont_file
from core.midi_association import MIDI_EXTENSIONS, register_midi_app
from core.midi_editor_service import (
    MidiEditorHttpServer,
    MidiEditorSessionState,
)
from core.model_catalog import MODEL_SPECS, discover_soundfonts
from core.pipeline import SUPPORTED_AUDIO_EXTENSIONS
from ui.ai_guide import PracticeBar
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import MissingModelsDialog, _accept_url_drag_event, _extract_dropped_local_paths

_MIDI_EXTS = set(MIDI_EXTENSIONS)
_SF_EXTS = {".sf3", ".sf2", ".dls"}
_DEFAULT_RECOMMENDED_SF_ID = "sgm_yamaha_grand_sf2"


class _MidiBridgeObject(QObject):
    """暴露给前端 JS（QWebChannel）的原生桌面桥接对象。"""

    open_midi_requested = Signal()
    save_as_requested = Signal()
    default_midi_requested = Signal()
    open_audio_requested = Signal()
    reveal_file_requested = Signal()
    open_soundfont_downloader_requested = Signal()
    quick_download_soundfont_requested = Signal()
    soundfont_required_requested = Signal()
    maximize_toggled = Signal(bool)
    dirty_state_changed = Signal(bool)
    bpm_changed = Signal(float)

    @Slot()
    def requestOpenMidiDialog(self) -> None:  # noqa: N802
        self.open_midi_requested.emit()

    @Slot()
    def requestDefaultMidiApp(self) -> None:  # noqa: N802
        self.default_midi_requested.emit()

    @Slot()
    def requestSaveAsDialog(self) -> None:  # noqa: N802
        self.save_as_requested.emit()

    @Slot()
    def requestOpenAudioDialog(self) -> None:  # noqa: N802
        self.open_audio_requested.emit()

    @Slot()
    def requestRevealCurrentFile(self) -> None:  # noqa: N802
        self.reveal_file_requested.emit()

    @Slot()
    def requestOpenSoundFontDownloader(self) -> None:  # noqa: N802
        self.open_soundfont_downloader_requested.emit()

    @Slot()
    def requestQuickDownloadSoundFont(self) -> None:  # noqa: N802
        self.quick_download_soundfont_requested.emit()

    @Slot()
    def requestSoundFontRequired(self) -> None:  # noqa: N802
        self.soundfont_required_requested.emit()

    @Slot(bool)
    def requestToggleMaximize(self, active: bool) -> None:  # noqa: N802
        self.maximize_toggled.emit(bool(active))

    @Slot(bool)
    def setDirtyState(self, dirty: bool) -> None:  # noqa: N802
        self.dirty_state_changed.emit(bool(dirty))

    @Slot(float)
    def setBpm(self, bpm: float) -> None:  # noqa: N802
        self.bpm_changed.emit(float(bpm))


class MidiEditorPage(QWidget):
    """懒加载 GPU 加速 MIDI 预览与快速编辑工作台（不拖慢软件启动，零白屏闪烁）。"""

    request_download_soundfont = Signal(str)  # 跳转到音源下载馆定位指定音源
    request_quick_download_soundfont = Signal(str)  # 直接在后台一键下载专业音源，不打断当前页面
    request_download_soundfont_queue = Signal(list)  # 跳转至组件下载并启动推荐音源下载队列
    maximize_requested = Signal(bool)  # True=带左侧乐器栏铺满整个主窗口，False=还原
    soundfonts_changed = Signal()
    bpm_changed = Signal(float)
    log_message = Signal(str)

    def __init__(
        self,
        *,
        base_dir: Path,
        models_dir: Path,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.base_dir = Path(base_dir).resolve()
        self.models_dir = Path(models_dir).resolve()
        self.web_root = (self.base_dir / "ui" / "midi_editor_web").resolve()

        self.session = MidiEditorSessionState(models_dir=self.models_dir, web_root=self.web_root)
        self.session.set_on_saved_callback(self._on_midi_saved_by_server)
        self._server: Optional[MidiEditorHttpServer] = None

        self._web_view = None
        self._web_channel = None
        self._bridge = _MidiBridgeObject(self)
        self._web_ready = False
        self._is_dirty = False
        self._pending_reload = False
        self._soundfont_prompted = False
        self._missing_sf_dialog: Optional[MissingModelsDialog] = None
        self._last_dir = self.base_dir / "output"

        self._bridge.open_midi_requested.connect(self._on_open_midi_dialog)
        self._bridge.default_midi_requested.connect(self._set_default_midi_app)
        self._bridge.save_as_requested.connect(self._on_save_as_dialog)
        self._bridge.open_audio_requested.connect(self._on_open_audio_dialog)
        self._bridge.reveal_file_requested.connect(self._on_reveal_current_file)
        self._bridge.open_soundfont_downloader_requested.connect(self._on_request_download_sf)
        self._bridge.quick_download_soundfont_requested.connect(self._on_request_quick_download_sf)
        self._bridge.soundfont_required_requested.connect(lambda: self.prompt_missing_soundfont(force=True))
        self._bridge.maximize_toggled.connect(self.maximize_requested.emit)
        self._bridge.dirty_state_changed.connect(self._on_dirty_changed)
        self._bridge.bpm_changed.connect(self.bpm_changed.emit)

        self.setAcceptDrops(True)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        # 未激活时的极轻象牙纸占位页，切入该页签才按需创建 Chromium GPU 实例
        self._placeholder = QLabel("正在准备 GPU 加速编曲台…")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setFont(resolve_serif_font(11.0))
        self._placeholder.setStyleSheet(
            f"background-color: {PALETTE['paper_sheet']}; color: {PALETTE['ink_sub']};"
        )
        self.practice = PracticeBar()
        self._layout.addWidget(self.practice)

        # 未下载专业音源时的极简引导条（与分轨扒谱首页缺件条保持统一视觉）
        self.missing_sf_banner = QFrame()
        self.missing_sf_banner.setObjectName("SectionCard")
        self.missing_sf_banner.setStyleSheet(
            "QFrame#SectionCard { background-color: #F2ECE0; border-bottom: 1px dashed #7B633A; border-radius: 0px; }"
        )
        sf_bar = QHBoxLayout(self.missing_sf_banner)
        sf_bar.setContentsMargins(16, 7, 16, 7)
        sf_bar.setSpacing(10)
        sf_lbl = QLabel(
            "尚未下载 MIDI 试听音源。编曲台已移除系统默认音源，请先下载专业音源后再试听乐谱（也可直接拖入本地 .sf2 / .sf3）。"
        )
        sf_lbl.setWordWrap(True)
        sf_lbl.setFont(resolve_serif_font(9.2))
        sf_lbl.setStyleSheet(f"color: {PALETTE['ink_body']};")
        sf_bar.addWidget(sf_lbl, stretch=1)
        btn_dl_sf = QPushButton("立即下载音源")
        btn_dl_sf.setObjectName("PrimaryCTA")
        btn_dl_sf.clicked.connect(lambda: self.prompt_missing_soundfont(force=True))
        sf_bar.addWidget(btn_dl_sf)
        btn_sf_center = QPushButton("组件下载")
        btn_sf_center.setObjectName("SecondaryButton")
        btn_sf_center.clicked.connect(self._on_request_download_sf)
        sf_bar.addWidget(btn_sf_center)
        self._layout.addWidget(self.missing_sf_banner)
        self.refresh_soundfont_banner()

        self._layout.addWidget(self._placeholder, 1)

    def has_unsaved_changes(self) -> bool:
        """返回当前校谱台是否存在尚未保存的 MIDI 修改。"""
        return self._is_dirty

    def ensure_initialized(self) -> bool:
        """懒加载本地微 HTTP 服务与 GPU 加速 QWebEngineView。"""
        if self._web_view is not None:
            return True

        # 在纯无头 offscreen 测试中避免拉起真实 Chromium GPU 子进程阻塞
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            self._placeholder.setText("MIDI 编曲台（无头测试占位视图 · 后端服务就绪）")
            return False

        try:
            from PySide6.QtWebChannel import QWebChannel
            from PySide6.QtWebEngineCore import QWebEngineSettings
            from PySide6.QtWebEngineWidgets import QWebEngineView
        except Exception as exc:
            self._placeholder.setText(f"未检测到 QtWebEngineWidgets 组件，无法载入编曲台：{exc}")
            return False

        if self._server is None:
            self._server = MidiEditorHttpServer(self.session)
            entry_url = self._server.start()
        else:
            entry_url = self._server.entry_url

        owner_page = self

        class _MidiWebEngineView(QWebEngineView):
            """拦截 Windows 原生拖放文件（获取磁盘绝对路径），破解浏览器安全沙箱限制。"""

            def __init__(self, parent: Optional[QWidget] = None) -> None:
                super().__init__(parent)
                self.setAcceptDrops(True)

            def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
                if _accept_url_drag_event(event):
                    return
                super().dragEnterEvent(event)

            def dragMoveEvent(self, event) -> None:  # noqa: N802
                if _accept_url_drag_event(event):
                    return
                super().dragMoveEvent(event)

            def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
                if _accept_url_drag_event(event):
                    paths = _extract_dropped_local_paths(event)
                    if paths:
                        owner_page.handle_dropped_paths(paths)
                    return
                super().dropEvent(event)

        view = _MidiWebEngineView(self)
        page = view.page()
        # 预设与主画布完全一致的象牙谱纸底色，彻底消灭冷启动白屏闪烁
        page.setBackgroundColor(QColor(PALETTE["paper_sheet"]))

        settings = page.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.ScrollAnimatorEnabled, True)

        channel = QWebChannel(page)
        channel.registerObject("midiBridge", self._bridge)
        page.setWebChannel(channel)

        view.loadFinished.connect(self._on_web_load_finished)
        view.setUrl(QUrl(entry_url))

        self._placeholder.hide()
        self._layout.addWidget(view, 1)
        self._web_view = view
        self._web_channel = channel
        return True

    def _on_web_load_finished(self, ok: bool) -> None:
        self._web_ready = bool(ok)
        if ok and self._pending_reload:
            self._pending_reload = False
            self._eval_js("window.__scoreStemEditor && window.__scoreStemEditor.reloadBootstrap();")

    def _eval_js(self, script: str) -> None:
        if self._web_view is not None and self._web_ready:
            self._web_view.page().runJavaScript(script)

    def sync_maximized_visual(self, active: bool) -> None:
        """通知前端同步最大化/还原按钮文字状态。"""
        if self._web_ready:
            flag = "true" if active else "false"
            self._eval_js(f"window.__scoreStemEditor && window.__scoreStemEditor.setMaximizedVisual({flag});")

    def open_midi_file(
        self,
        midi_path: str | Path,
        *,
        reference_audio: Optional[str | Path] = None,
    ) -> bool:
        """在后端载入指定 MIDI 文件（并自动匹配或使用传入的原声对照音频），通知前端热刷新。"""
        if not self._confirm_discard_if_dirty():
            return False
        try:
            payload = self.session.open_midi(midi_path, reference_audio=reference_audio)
            self._last_dir = Path(midi_path).resolve().parent
            self._is_dirty = False
            doc_bpm = float((payload.get("document") or {}).get("tempo_grid", {}).get("bpm") or 120.0)
            self.bpm_changed.emit(doc_bpm)
            audio_desc = f"（已自动绑定原声 {payload['audio']['name']}）" if payload.get("audio") else ""
            self.log_message.emit(f"[编曲台] 已载入 {Path(midi_path).name}{audio_desc}")
        except Exception as exc:
            QMessageBox.warning(self, "无法打开 MIDI 文件", f"解析 MIDI 失败：\n{exc}")
            return False

        self.ensure_initialized()
        if self._web_ready:
            self._eval_js("window.__scoreStemEditor && window.__scoreStemEditor.reloadBootstrap();")
        else:
            self._pending_reload = True
        return True

    def link_reference_audio(self, audio_path: str | Path) -> bool:
        """为当前 MIDI 关联参考原声轨（用于 0 漂移 A/B 对比与波形背景渲染）。"""
        try:
            self.session.set_reference_audio(audio_path)
            self.log_message.emit(f"[编曲台] 已关联参考原声：{Path(audio_path).name}")
        except Exception as exc:
            QMessageBox.warning(self, "无法关联音频", f"加载参考音频失败：\n{exc}")
            return False

        self.ensure_initialized()
        if self._web_ready:
            self._eval_js("window.__scoreStemEditor && window.__scoreStemEditor.reloadBootstrap();")
        else:
            self._pending_reload = True
        return True

    def set_output_dir(self, output_dir: str | Path) -> None:
        """同步工作台当前输出目录并刷新校谱台「最近成谱」下拉列表。"""
        self.session.set_output_dir(output_dir)
        self.notify_workspace_midis_updated()

    def notify_workspace_midis_updated(self) -> None:
        """工作台新产出 MIDI 后通知前端刷新「最近成谱」快速切换列表。"""
        if self._web_ready:
            self._eval_js("window.__scoreStemEditor && window.__scoreStemEditor.refreshWorkspaceMidis();")

    def refresh_soundfont_banner(self) -> bool:
        """同步顶部缺音源引导条状态，返回当前是否已有可用音源。"""
        has_sf = bool(discover_soundfonts(self.models_dir))
        self.missing_sf_banner.setVisible(not has_sf)
        return has_sf

    def prompt_missing_soundfont(self, *, force: bool = False) -> bool:
        """当本地未下载任何 MIDI 音源时，弹出与分轨缺件同款的 MissingModelsDialog 引导下载。"""
        if self.refresh_soundfont_banner():
            return False
        if not force and self._soundfont_prompted:
            return False
        if self._missing_sf_dialog is not None and self._missing_sf_dialog.isVisible():
            self._missing_sf_dialog.raise_()
            self._missing_sf_dialog.activateWindow()
            return True

        self._soundfont_prompted = True
        spec = MODEL_SPECS[_DEFAULT_RECOMMENDED_SF_ID]
        dlg = MissingModelsDialog(
            mode_spec=None,
            missing_models=[spec],
            custom_title="MIDI 试听音源",
            parent=self,
        )
        self._missing_sf_dialog = dlg

        def _on_finished(result: int) -> None:
            if self._missing_sf_dialog is dlg:
                self._missing_sf_dialog = None
            if result == MissingModelsDialog.ACTION_DOWNLOAD:
                self.request_download_soundfont_queue.emit([spec.model_id])
            elif result == MissingModelsDialog.ACTION_OPEN_CENTER:
                self.request_download_soundfont.emit(spec.model_id)

        dlg.finished.connect(_on_finished)
        dlg.open()
        return True

    def notify_soundfonts_updated(self) -> None:
        """在模型与下载馆下载/导入 SoundFont 后调用，让前端即时加载新音色库。"""
        self.refresh_soundfont_banner()
        if self._web_ready:
            self._eval_js("window.__scoreStemEditor && window.__scoreStemEditor.refreshSoundFonts();")

    def stop_playback(self) -> None:
        """静默暂停校谱台试听（例如窗口关闭或切出时）。"""
        if self._web_ready:
            self._eval_js("window.__scoreStemEditor && window.__scoreStemEditor.stopPlayback();")

    def handle_dropped_paths(self, paths: List[Path]) -> None:
        """智能分派拖入校谱台的本地文件：.mid 打开、音频绑定为原声对照、.sf3/.sf2 导入音源。"""
        midi_file: Optional[Path] = None
        audio_file: Optional[Path] = None
        sf_files: List[Path] = []

        for p in paths:
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in _MIDI_EXTS and midi_file is None:
                midi_file = p
            elif ext in SUPPORTED_AUDIO_EXTENSIONS and audio_file is None:
                audio_file = p
            elif ext in _SF_EXTS:
                sf_files.append(p)

        for sf_path in sf_files:
            try:
                dest = import_custom_soundfont_file(sf_path, self.models_dir)
                self.log_message.emit(f"[编曲台] 已导入自定义专业音源：{dest.name}")
                self.soundfonts_changed.emit()
                self.notify_soundfonts_updated()
            except Exception as exc:
                QMessageBox.warning(self, "音源导入失败", f"{sf_path.name}：{exc}")

        if midi_file is not None:
            self.open_midi_file(midi_file, reference_audio=audio_file)
        elif audio_file is not None:
            self.link_reference_audio(audio_file)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if _accept_url_drag_event(event):
            paths = _extract_dropped_local_paths(event)
            if paths:
                self.handle_dropped_paths(paths)
            return
        super().dropEvent(event)

    def _confirm_discard_if_dirty(self) -> bool:
        if not self._is_dirty:
            return True
        reply = QMessageBox.question(
            self,
            "存在未保存的编曲修改",
            "当前 MIDI 乐谱有尚未保存的改动，确定放弃并载入新文件吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _on_dirty_changed(self, dirty: bool) -> None:
        self._is_dirty = bool(dirty)

    def _on_midi_saved_by_server(self, saved_path: Path) -> None:
        self._is_dirty = False
        self._last_dir = saved_path.parent
        self.log_message.emit(f"[编曲台] 已保存 MIDI 乐谱：{saved_path}")

    def _on_open_midi_dialog(self) -> None:
        start_dir = str(self._last_dir if self._last_dir.is_dir() else self.base_dir)
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择要预览与编辑的 MIDI 乐谱",
            start_dir,
            "MIDI 乐谱 (*.mid *.midi);;所有文件 (*.*)",
        )
        if chosen:
            self.open_midi_file(Path(chosen))

    def _set_default_midi_app(self) -> None:
        if os.name != "nt":
            return
        try:
            uri = register_midi_app(self.base_dir)
            if not QDesktopServices.openUrl(QUrl(uri)):
                raise OSError("请在 Windows 设置的“默认应用”中搜索 Music2Idea。")
            self.log_message.emit("请在系统设置中为 .mid 和 .midi 选择 Music2Idea。")
        except OSError as exc:
            QMessageBox.warning(self, "无法打开默认应用设置", str(exc))

    def _on_save_as_dialog(self) -> None:
        cur = self.session.get_current_midi_path()
        default_name = (
            str(cur.with_name(f"{cur.stem}_edited.mid"))
            if cur is not None
            else str((self._last_dir if self._last_dir.is_dir() else self.base_dir) / "score_edited.mid")
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "另存为标准 SMF Type-1 MIDI 乐谱",
            default_name,
            "MIDI 乐谱 (*.mid);;所有文件 (*.*)",
        )
        if not chosen:
            return
        dest = Path(chosen)
        if dest.suffix.lower() not in _MIDI_EXTS:
            dest = dest.with_suffix(".mid")
        js_arg = json.dumps(str(dest))
        self._eval_js(f"window.__scoreStemEditor && window.__scoreStemEditor.saveDocument({js_arg});")

    def _on_open_audio_dialog(self) -> None:
        cur_mid = self.session.get_current_midi_path()
        start_dir = str(cur_mid.parent if cur_mid is not None else (self._last_dir if self._last_dir.is_dir() else self.base_dir))
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择用于 A/B 同步对比的原曲或分轨参考音频",
            start_dir,
            "音频文件 (*.wav *.flac *.mp3 *.ogg *.m4a *.opus *.aac);;所有文件 (*.*)",
        )
        if chosen:
            self.link_reference_audio(Path(chosen))

    def _on_reveal_current_file(self) -> None:
        cur = self.session.get_current_midi_path()
        if cur is None or not cur.exists():
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(cur.parent)))

    def _on_request_download_sf(self) -> None:
        self.request_download_soundfont.emit(_DEFAULT_RECOMMENDED_SF_ID)

    def _on_request_quick_download_sf(self) -> None:
        self.request_quick_download_soundfont.emit(_DEFAULT_RECOMMENDED_SF_ID)

    def shutdown(self) -> None:
        """主窗口退出前停止试听并关闭本地微 HTTP 服务。"""
        self.stop_playback()
        if self._server is not None:
            self._server.stop()
            self._server = None
