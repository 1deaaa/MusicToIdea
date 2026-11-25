"""pythonw.exe 无控制台启动入口：负责环境自检、异常弹窗提示与拉起 PySide6 主界面。"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def _show_fatal_error(title: str, message: str) -> None:
    """在 pythonw 无控制台环境下优先使用原生弹窗或 Qt 弹窗反馈启动错误。"""
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, title, message)
        return
    except Exception:
        pass

    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    except Exception:
        sys.stderr.write(f"{title}\n{message}\n")


def run() -> int:
    """启动图形界面并捕获任何未处理的初始化异常。"""
    base_str = str(BASE_DIR)
    if base_str not in sys.path:
        sys.path.insert(0, base_str)
    os.chdir(base_str)

    try:
        import gui

        return gui.main()
    except Exception as exc:
        detail = traceback.format_exc()
        _show_fatal_error(
            "ScoreStem Studio 启动失败",
            f"程序启动时发生错误：{exc}\n\n"
            "请确认您是通过根目录的“一键启动GUI.bat”运行，且依赖环境完整。\n"
            f"详细堆栈：\n{detail[-1200:]}",
        )
        return 1


if __name__ == "__main__":
    sys.exit(run())
