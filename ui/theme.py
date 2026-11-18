"""专业音频控制台风格（中性深炭灰 + 暖琥珀金属 + VU 仪表色）QSS 与设计令牌。"""

from __future__ import annotations

PALETTE = {
    "bg_root": "#161618",
    "bg_panel": "#1E1E21",
    "bg_card": "#252528",
    "bg_card_hover": "#2D2D31",
    "bg_card_selected": "#2D251A",
    "bg_input": "#111113",
    "border_subtle": "#323237",
    "border_strong": "#46464D",
    "accent_primary": "#E59424",
    "accent_hover": "#F2A53B",
    "accent_pressed": "#C87D17",
    "accent_soft": "#3A2D1A",
    "success": "#34C77B",
    "warning": "#DF9F28",
    "danger": "#D95050",
    "text_primary": "#ECECEF",
    "text_secondary": "#A1A1AA",
    "text_muted": "#71717A",
}


APP_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #161618;
    color: #ECECEF;
    font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", sans-serif;
    font-size: 13px;
}

QWidget {
    color: #ECECEF;
    font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", sans-serif;
}

QLabel {
    background-color: transparent;
}

/* 顶部机架控制条 */
QFrame#TopHeader {
    background-color: #1B1B1E;
    border-bottom: 1px solid #2E2E33;
}

QLabel#AppTitle {
    font-size: 16px;
    font-weight: 700;
    color: #F4F4F6;
    letter-spacing: 0.4px;
}

QLabel#AppSubtitle {
    font-size: 11px;
    color: #888891;
}

/* LED 硬件/就绪状态徽章 */
QLabel#BadgeReady, QLabel#HardwareOkPill {
    background-color: rgba(52, 199, 123, 0.12);
    color: #48D68D;
    border: 1px solid rgba(52, 199, 123, 0.34);
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#BadgeMissing, QLabel#HardwareCpuPill {
    background-color: rgba(223, 159, 40, 0.13);
    color: #F0B44A;
    border: 1px solid rgba(223, 159, 40, 0.34);
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#BadgeInfo {
    background-color: rgba(229, 148, 36, 0.12);
    color: #F0AD4E;
    border: 1px solid rgba(229, 148, 36, 0.30);
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 10.5px;
    font-weight: 600;
}

QLabel#BadgeMuted {
    background-color: #26262A;
    color: #A1A1AA;
    border: 1px solid #35353B;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
}

/* 机架模块容器卡片 */
QFrame#SectionCard {
    background-color: #1E1E21;
    border: 1px solid #2D2D32;
    border-radius: 10px;
}

QLabel#SectionTitle {
    font-size: 13px;
    font-weight: 700;
    color: #F4F4F6;
}

QLabel#MutedHint {
    font-size: 12px;
    color: #9A9AA3;
}

QLabel#ModeTitle {
    font-size: 13px;
    font-weight: 700;
    color: #F2F2F5;
}

QLabel#ModeSubtitle {
    font-size: 11px;
    color: #9E9EA7;
}

/* 流程图节点 */
QFrame#FlowBanner {
    background-color: #151517;
    border: 1px solid #2B2B30;
    border-radius: 8px;
}

QLabel#FlowNode {
    background-color: #252529;
    color: #D4D4D8;
    border: 1px solid #38383E;
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#FlowNodeAccent {
    background-color: rgba(229, 148, 36, 0.14);
    color: #F4B356;
    border: 1px solid rgba(229, 148, 36, 0.42);
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#FlowArrow {
    color: #71717A;
    font-size: 12px;
    font-weight: 700;
}

/* 按钮体系（物理台面硬件触感） */
QPushButton#SecondaryButton {
    background-color: #27272B;
    color: #E4E4E7;
    border: 1px solid #3A3A40;
    border-radius: 7px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
}

QPushButton#SecondaryButton:hover {
    background-color: #303036;
    border-color: #4D4D55;
}

QPushButton#SecondaryButton:pressed {
    background-color: #212125;
}

QPushButton#SecondaryButton:disabled {
    background-color: #1B1B1E;
    color: #52525B;
    border-color: #28282C;
}

QPushButton#PrimaryCTA {
    background-color: #E59424;
    color: #14110C;
    border: 1px solid #F2AC4A;
    border-radius: 7px;
    padding: 9px 20px;
    font-size: 13px;
    font-weight: 700;
}

QPushButton#PrimaryCTA:hover {
    background-color: #F0A338;
    border-color: #F7BE6B;
}

QPushButton#PrimaryCTA:pressed {
    background-color: #C97E18;
}

QPushButton#PrimaryCTA:disabled {
    background-color: #27272B;
    color: #5C5C64;
    border-color: #313136;
}

QPushButton#DangerButton {
    background-color: rgba(217, 80, 80, 0.16);
    color: #F38B8B;
    border: 1px solid rgba(217, 80, 80, 0.45);
    border-radius: 7px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 700;
}

QPushButton#DangerButton:hover {
    background-color: rgba(217, 80, 80, 0.28);
    color: #FFFFFF;
}

QPushButton#DangerButton:disabled {
    background-color: #1B1B1E;
    color: #52525B;
    border-color: #28282C;
}

/* 输入框与复选框 */
QLineEdit {
    background-color: #121214;
    color: #ECECEF;
    border: 1px solid #323237;
    border-radius: 7px;
    padding: 7px 11px;
    font-size: 12px;
}

QLineEdit:focus {
    border-color: #E59424;
}

QCheckBox {
    spacing: 8px;
    color: #D4D4D8;
    font-size: 12px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #4A4A52;
    background-color: #121214;
}

QCheckBox::indicator:checked {
    background-color: #E59424;
    border-color: #F2A53B;
}

/* 列表控件（高亮虚线与悬停动效由子类 paintEvent 绘制，免 repolish 冲突） */
QListWidget {
    background-color: #121214;
    border: 1px solid #2F2F34;
    border-radius: 8px;
    padding: 5px;
    outline: none;
}

QListWidget::item {
    background-color: #202024;
    border: 1px solid #2D2D32;
    border-radius: 6px;
    padding: 7px 10px;
    margin: 2px 2px;
    color: #ECECEF;
}

QListWidget::item:hover {
    background-color: #27272C;
    border-color: #3E3E45;
}

QListWidget::item:selected {
    background-color: #2D261C;
    border-color: #E59424;
    color: #FFF7EB;
}

/* 控制台日志 */
QPlainTextEdit#LogConsole {
    background-color: #101012;
    color: #B8B8C2;
    border: 1px solid #2A2A2E;
    border-radius: 8px;
    padding: 8px;
    font-family: "Cascadia Mono", "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 11.5px;
    selection-background-color: #6B4716;
}

/* VU 进度槽 */
QProgressBar {
    background-color: #121214;
    border: 1px solid #2E2E34;
    border-radius: 5px;
    height: 9px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    border-radius: 4px;
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #C87D17, stop: 0.6 #E59424, stop: 1 #F5B552
    );
}

/* 滚动区域与分栏滑条 */
QScrollArea, QScrollArea > QWidget > QWidget, QWidget#ScrollContent {
    border: none;
    background-color: transparent;
}

QSplitter::handle {
    background-color: #252529;
    border-radius: 2px;
}

QSplitter::handle:hover {
    background-color: #E59424;
}

QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 2px 0;
}

QScrollBar::handle:vertical {
    background: #35353B;
    border-radius: 3px;
    min-height: 28px;
}

QScrollBar::handle:vertical:hover {
    background: #52525B;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

/* 模型下载中心卡片与网盘提示区 */
QFrame#ModelCard {
    background-color: #1E1E21;
    border: 1px solid #2E2E33;
    border-radius: 10px;
}
"""
