"""PySide6 6.8.2 GUI 启动入口模块。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def ensure_runtime_paths() -> None:
    """确保工作区根目录位于 sys.path 且便携运行路径正确配置。"""
    base_str = str(BASE_DIR)
    if base_str not in sys.path:
        sys.path.insert(0, base_str)
    os.chdir(base_str)


def signal_launcher_ready() -> None:
    """通知 C# 启动器主界面已完成首帧展示，便于 Splash 启动卡平滑淡出。"""
    event_name = os.environ.get("M2I_READY_EVENT", "").strip()
    if not event_name or sys.platform != "win32":
        return
    try:
        import ctypes

        EVENT_MODIFY_STATE = 0x0002
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenEventW(EVENT_MODIFY_STATE, False, event_name)
        if handle:
            try:
                kernel32.SetEvent(handle)
            finally:
                kernel32.CloseHandle(handle)
    except Exception:
        pass


def validate_model_configs(models_dir: Path) -> None:
    """启动时仅检查随程序分发的必需配置，模型权重可在界面按需下载。"""
    from core.model_catalog import MODEL_ORDER, MODEL_SPECS

    missing_yamls = [
        spec.yaml_filename
        for spec in (MODEL_SPECS[mid] for mid in MODEL_ORDER)
        if spec.requires_yaml and not (models_dir / spec.yaml_filename).is_file()
    ]
    if missing_yamls:
        raise FileNotFoundError(
            "缺少以下必要模型配置文件，请检查压缩包是否完整解压：\n• "
            + "\n• ".join(missing_yamls)
        )


def main() -> int:
    """初始化配置、加载 PySide6 主题并启动 Music2Idea 主界面。"""
    from core.midi_association import midi_argument

    midi = midi_argument(sys.argv[1:])
    ensure_runtime_paths()

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QColor, QGuiApplication, QPalette
    from PySide6.QtWidgets import QApplication

    from core.model_catalog import auto_register_models
    from core.pipeline import configure_ffmpeg_env, detect_hardware_info
    from ui.main_window import MainWindow
    from ui.theme import APP_STYLESHEET, PALETTE, configure_sheet_music_fonts, resolve_serif_font
    from ui.widgets import build_svg_app_icon, resolve_app_logo_path

    validate_model_configs(MODELS_DIR)
    configure_ffmpeg_env(BASE_DIR)
    auto_register_models(MODELS_DIR)

    # 在非无头桌面模式下为 QtWebEngine 开启 GPU 硬件光栅化与 WebAudio 零阻力自动播放
    if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
        existing_flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "").strip()
        gpu_flags = (
            "--ignore-gpu-blocklist "
            "--enable-gpu-rasterization "
            "--enable-zero-copy "
            "--autoplay-policy=no-user-gesture-required"
        )
        if not existing_flags:
            os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = gpu_flags

    # 在创建 QApplication 前配置高 DPI 缩放策略，保证 125%/150% Windows 缩放下字体锐利
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # Windows 任务栏独立 AppUserModelID，确保任务栏显示自定义 SVG 图标而非默认 pythonw 图标
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Music2Idea.Desktop")
        except Exception:
            pass

    app = QApplication(sys.argv[:1] if midi else sys.argv)
    app.setApplicationName("Music2Idea")
    app_icon = build_svg_app_icon(resolve_app_logo_path(BASE_DIR))
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    # 配置古典乐谱纸全局调色板与衬线字体回退链，避免原生控件回退为黑体或暗色
    configure_sheet_music_fonts()
    app.setFont(resolve_serif_font(9.8))

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(PALETTE["bg_root"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(PALETTE["bg_input"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PALETTE["bg_panel"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(PALETTE["text_primary"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(PALETTE["text_primary"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(PALETTE["bg_card"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(PALETTE["text_primary"]))
    app.setPalette(palette)
    app.setStyleSheet(APP_STYLESHEET)

    hw_info = detect_hardware_info()
    window = MainWindow(
        base_dir=BASE_DIR,
        models_dir=MODELS_DIR,
        hw_info=hw_info,
    )
    window.show()
    QTimer.singleShot(0, signal_launcher_ready)
    if midi is not None:
        QTimer.singleShot(0, lambda: window.open_midi_in_editor(str(midi), ""))
    else:
        QTimer.singleShot(450, window.offer_ai_guide)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
