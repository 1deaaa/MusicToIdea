"""古典乐谱纸风格（Urtext Parchment & Ink）QSS、字体栈与设计令牌。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_CHECKBOX_CHECK_SVG = (_ASSETS_DIR / "checkbox_check.svg").as_posix()
_CHECKBOX_CHECK_DISABLED_SVG = (_ASSETS_DIR / "checkbox_check_disabled.svg").as_posix()

# 纯正 Urtext 出版级乐谱纸与单一墨色阶梯（完全摒弃塑料红/绿与科技蓝）
PALETTE = {
    "paper_desk": "#E6DECC",
    "paper_sheet": "#F6F1E5",
    "paper_folio": "#FBF8F0",
    "paper_hover": "#F2EBDC",
    "paper_selected": "#EBE2CD",
    "paper_recess": "#EAE2D0",
    "ink_deep": "#171512",
    "ink_body": "#322E27",
    "ink_sub": "#5E5649",
    "ink_faint": "#8E8472",
    "stave_line": "#D7CDBA",
    "barline": "#B5AA94",
    "barline_heavy": "#6B6252",
    "seal_ink_bg": "#221F1A",
    "seal_ink_fg": "#F8F4EA",
    "brass_note": "#7B633A",
    # 兼容既有 PALETTE 键名映射
    "bg_root": "#F6F1E5",
    "bg_panel": "#FBF8F0",
    "bg_card": "#FBF8F0",
    "bg_card_hover": "#F2EBDC",
    "bg_card_selected": "#EBE2CD",
    "bg_input": "#EAE2D0",
    "border_subtle": "#B5AA94",
    "border_strong": "#6B6252",
    "accent_primary": "#221F1A",
    "accent_hover": "#342F28",
    "accent_pressed": "#171512",
    "accent_soft": "#EBE2CD",
    "success": "#322E27",
    "warning": "#7B633A",
    "danger": "#5D4927",
    "text_primary": "#171512",
    "text_secondary": "#5E5649",
    "text_muted": "#8E8472",
}

SERIF_TITLE_FAMILIES = ["Georgia", "STZhongsong", "Noto Serif SC", "STSong", "SimSun"]
SERIF_BODY_FAMILIES = ["Georgia", "Noto Serif SC", "STSong", "STZhongsong", "SimSun"]
MONO_FAMILIES = ["Cascadia Mono", "Consolas", "Courier New"]


def resolve_serif_font(point_size: float = 10.0, *, title: bool = False, bold: bool = False) -> QFont:
    """构造优先匹配 Georgia + 华文中宋/Noto Serif SC 的古典衬线字体，避免中文回退到黑体。"""
    families = SERIF_TITLE_FAMILIES if title else SERIF_BODY_FAMILIES
    installed = set(QFontDatabase.families())
    chosen = "Georgia"
    for cand in families:
        if cand in installed:
            chosen = cand
            break
    font = QFont(chosen)
    font.setFamilies(families)
    font.setPointSizeF(point_size)
    if bold:
        font.setWeight(QFont.Weight.Bold)
    return font


def configure_sheet_music_fonts() -> None:
    """在系统字体替换表中注册 Georgia -> 中文字体衬线回退链，确保混排锐利。"""
    fallbacks = ["STZhongsong", "Noto Serif SC", "STSong", "FangSong", "SimSun"]
    QFont.insertSubstitutions("Georgia", fallbacks)
    QFont.insertSubstitutions("Noto Serif SC", ["STZhongsong", "STSong", "SimSun"])


APP_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #F6F1E5;
    color: #171512;
    font-family: "Georgia", "Noto Serif SC", "STSong", "SimSun", serif;
    font-size: 13px;
}

QWidget {
    color: #171512;
    font-family: "Georgia", "Noto Serif SC", "STSong", "SimSun", serif;
}

QLabel {
    background-color: transparent;
}

/* 顶部总谱扉页抬头（五线谱暗纹与双底边由 paintEvent 绘制） */
QFrame#TopHeader {
    background-color: #F9F5EA;
    border: none;
}

QLabel#AppTitle {
    font-family: "Georgia", "STZhongsong", "Noto Serif SC", "STSong", serif;
    font-size: 17px;
    font-weight: 700;
    color: #171512;
    letter-spacing: 0.5px;
}

/* 单色墨印与淡黄铜虚线状态印章（绝无亮红/亮绿） */
QLabel#BadgeReady, QLabel#HardwareOkPill {
    background-color: #FBF8F0;
    color: #322E27;
    border: 1px solid #B5AA94;
    border-radius: 2px;
    padding: 3px 10px;
    font-size: 11.5px;
    font-weight: 600;
}

QLabel#BadgeMissing, QLabel#HardwareCpuPill {
    background-color: rgba(123, 99, 58, 0.08);
    color: #7B633A;
    border: 1px dashed rgba(123, 99, 58, 0.45);
    border-radius: 2px;
    padding: 3px 10px;
    font-size: 11.5px;
    font-weight: 600;
}

QLabel[headerPill="true"] {
    padding: 2px 8px;
    font-size: 11px;
}

QLabel[headerPill="true"][clickable="true"]:hover {
    background-color: #F2EBDC;
    border-color: #6B6252;
}

QLabel#BadgeInfo {
    background-color: #EAE2D0;
    color: #171512;
    border: 1px solid #322E27;
    border-radius: 2px;
    padding: 1px 7px;
    font-size: 11.5px;
    font-weight: 600;
}

QLabel#BadgeMuted {
    background-color: #FBF8F0;
    color: #5E5649;
    border: 1px solid #D7CDBA;
    border-radius: 2px;
    padding: 1px 8px;
    font-size: 11.5px;
}

QLabel#BadgeNonCommercial {
    background-color: rgba(123, 99, 58, 0.13);
    color: #664D24;
    border: 1px solid rgba(123, 99, 58, 0.58);
    border-radius: 2px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 700;
}

QLabel#LicenseNotice {
    color: #664D24;
    font-size: 11.5px;
}

QLabel#LicenseNoticeMuted {
    color: #5E5649;
    font-size: 11.5px;
}

QFrame#NoticeCard {
    background-color: #F2EBDC;
    border: 1px solid #B5AA94;
    border-left: 4px solid #7B633A;
    border-radius: 2px;
}

QFrame#VramBanner {
    background-color: #EFE9DA;
    border: 1px solid #B5AA94;
    border-radius: 2px;
}

QLabel#VramOk {
    color: #322E27;
    font-size: 11.5px;
    font-weight: 600;
}

QLabel#VramTight {
    color: #7B633A;
    font-size: 11.5px;
    font-weight: 600;
}

QLabel#VramExceed {
    color: #5D4927;
    font-size: 11.5px;
    font-weight: 700;
}

QPushButton#DrawerToggle {
    background-color: #EFE9DA;
    color: #322E27;
    border: 1px solid #C8BFA9;
    border-radius: 2px;
    padding: 5px 10px;
    text-align: left;
    font-family: "Georgia", "Noto Serif SC", "STSong", serif;
    font-size: 12px;
    font-weight: 600;
}

QPushButton#DrawerToggle:hover {
    background-color: #EBE2CD;
    border-color: #6B6252;
    color: #171512;
}

/* 印刷分谱章节框 */
QFrame#SectionCard {
    background-color: #FBF8F0;
    border: 1px solid #B5AA94;
    border-radius: 2px;
}

QFrame#FolioDivider {
    background-color: #D7CDBA;
    max-height: 1px;
    min-height: 1px;
    border: none;
}

QLabel#SectionTitle {
    font-family: "Georgia", "STZhongsong", "Noto Serif SC", "STSong", serif;
    font-size: 15px;
    font-weight: 700;
    color: #171512;
    letter-spacing: 0.4px;
}

QLabel#MutedHint {
    font-family: "Georgia", "Noto Serif SC", "STSong", serif;
    font-size: 12px;
    color: #5E5649;
}

QLabel#FaintHint {
    font-family: "Georgia", "Noto Serif SC", "STSong", serif;
    font-size: 12px;
    color: #8E8472;
}

QLabel#ParamLabel {
    font-family: "Georgia", "STZhongsong", "Noto Serif SC", "STSong", serif;
    font-size: 13px;
    font-weight: 700;
    color: #171512;
}

QLabel#ModeTitle {
    font-family: "Georgia", "STZhongsong", "Noto Serif SC", "STSong", serif;
    font-size: 14px;
    font-weight: 700;
    color: #171512;
    letter-spacing: 0.2px;
}

QLabel#ModeSubtitle {
    font-family: "Georgia", "Noto Serif SC", "STSong", serif;
    font-size: 12px;
    color: #5E5649;
}

/* 五线谱流程条节点 */
QFrame#FlowBanner {
    background-color: #EAE2D0;
    border: 1px solid #D7CDBA;
    border-radius: 2px;
}

QLabel#FlowNode {
    background-color: #FBF8F0;
    color: #322E27;
    border: 1px solid #B5AA94;
    border-radius: 2px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 600;
}

QLabel#FlowNodeAccent {
    background-color: #221F1A;
    color: #F8F4EA;
    border: 1px solid #171512;
    border-radius: 2px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 600;
}

QLabel#FlowArrow {
    font-family: "Georgia", serif;
    color: #8E8472;
    font-size: 13px;
}

/* 古典乐谱纸张按钮 */
QPushButton#SecondaryButton, QPushButton#DangerButton {
    background-color: #FBF8F0;
    color: #171512;
    border: 1px solid #B5AA94;
    border-radius: 2px;
    padding: 6px 12px;
    font-family: "Georgia", "Noto Serif SC", "STSong", serif;
    font-size: 12.5px;
    font-weight: 600;
}

QPushButton#SecondaryButton:hover, QPushButton#DangerButton:hover {
    background-color: #F2EBDC;
    border-color: #6B6252;
}

QPushButton#SecondaryButton:pressed, QPushButton#DangerButton:pressed {
    background-color: #EBE2CD;
    padding-top: 7px;
    padding-bottom: 5px;
}

QPushButton#SecondaryButton:disabled, QPushButton#DangerButton:disabled {
    background-color: #F2ECE0;
    color: #A09582;
    border-color: #D7CDBA;
}

/* 备用 QPushButton#PrimaryCTA（若在未升级控件中使用时保持统一墨印风格） */
QPushButton#PrimaryCTA {
    background-color: #221F1A;
    color: #F8F4EA;
    border: 1px solid #0E0D0B;
    border-radius: 2px;
    padding: 8px 18px;
    font-family: "Georgia", "STZhongsong", "Noto Serif SC", "STSong", serif;
    font-size: 13.5px;
    font-weight: 700;
}

QPushButton#PrimaryCTA:hover {
    background-color: #342F28;
}

QPushButton#PrimaryCTA:disabled {
    background-color: #D6CEBE;
    border-color: #C2B8A4;
    color: #847B6A;
}

/* 输入框与复选框 */
QLineEdit {
    background-color: #EAE2D0;
    color: #322E27;
    border: 1px solid #B5AA94;
    border-radius: 2px;
    padding: 6px 10px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11.5px;
    selection-background-color: #322E27;
    selection-color: #F8F4EA;
}

QLineEdit:focus {
    border-color: #171512;
    background-color: #F2EBDC;
}

QCheckBox {
    spacing: 8px;
    color: #322E27;
    font-size: 12.5px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 2.5px;
    border: 1px solid #6B6252;
    background-color: #FBF8F0;
}

QCheckBox::indicator:hover {
    border-color: #171512;
    background-color: #F2EBDC;
}

QCheckBox::indicator:checked {
    background-color: #1E1B17;
    border-color: #1E1B17;
    image: url("__CHECKBOX_CHECK_SVG__");
}

QCheckBox::indicator:checked:hover {
    background-color: #342F28;
    border-color: #342F28;
    image: url("__CHECKBOX_CHECK_SVG__");
}

QCheckBox::indicator:disabled {
    background-color: #EAE2D0;
    border-color: #C4B9A3;
}

QCheckBox::indicator:checked:disabled {
    background-color: #D6CEBE;
    border-color: #B5AA94;
    image: url("__CHECKBOX_CHECK_DISABLED_SVG__");
}

/* 五线谱空白手稿曲单容器（五线谱横纹由子类 paintEvent 自绘） */
QListWidget {
    background-color: #FAF6EB;
    border: 1px solid #B5AA94;
    border-radius: 2px;
    padding: 6px;
    outline: none;
}

QListWidget::item {
    background-color: rgba(251, 248, 240, 0.96);
    border: 1px solid #D7CDBA;
    border-left: 3px solid #322E27;
    border-radius: 2px;
    padding: 7px 11px;
    margin: 2px 1px;
    color: #171512;
    font-size: 12.5px;
}

QListWidget::item:hover {
    background-color: #F2EBDC;
    border-color: #B5AA94;
}

QListWidget::item:selected {
    background-color: #EBE2CD;
    border-color: #6B6252;
    border-left: 4px solid #171512;
    color: #171512;
}

/* 制谱手记单色控制台日志 */
QPlainTextEdit#LogConsole {
    background-color: #EAE2D0;
    color: #322E27;
    border: 1px solid #D7CDBA;
    border-radius: 2px;
    padding: 8px 10px;
    font-family: "Cascadia Mono", "Consolas", "Noto Serif SC", monospace;
    font-size: 11px;
    selection-background-color: #322E27;
    selection-color: #F8F4EA;
}

/* 墨线进度槽 */
QProgressBar {
    background-color: #EAE2D0;
    border: 1px solid #B5AA94;
    border-radius: 1px;
    height: 7px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    border-radius: 1px;
    background-color: #171512;
}

/* 滚动区域与分栏滑条 */
QScrollArea, QScrollArea > QWidget > QWidget, QWidget#ScrollContent {
    border: none;
    background-color: transparent;
}

QSplitter::handle {
    background-color: #D7CDBA;
    border-radius: 1px;
}

QSplitter::handle:hover {
    background-color: #6B6252;
}

QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 2px 0;
}

QScrollBar::handle:vertical {
    background: #C9BFA9;
    border-radius: 2px;
    min-height: 28px;
}

QScrollBar::handle:vertical:hover {
    background: #8E8472;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

/* 消息弹窗样式与纸墨统一 */
QMessageBox {
    background-color: #F6F1E5;
    color: #171512;
}

QMessageBox QPushButton {
    background-color: #FBF8F0;
    color: #171512;
    border: 1px solid #B5AA94;
    border-radius: 2px;
    padding: 5px 16px;
    min-width: 72px;
    font-weight: 600;
}

QMessageBox QPushButton:hover {
    background-color: #F2EBDC;
    border-color: #6B6252;
}

/* 顶部极简齿轮设置按钮与下拉菜单 */
QPushButton#HeaderGearButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0px;
}

QPushButton#HeaderGearButton:hover {
    background-color: #EFE7D5;
    border-color: #C4B9A3;
}

QPushButton#HeaderGearButton:pressed, QPushButton#HeaderGearButton::menu-indicator {
    image: none;
    width: 0px;
}

QMenu {
    background-color: #FAF6EB;
    color: #171512;
    border: 1px solid #B5AA94;
    border-radius: 4px;
    padding: 4px;
}

QMenu::item {
    padding: 6px 24px 6px 26px;
    border-radius: 3px;
    font-size: 12px;
}

QMenu::item:selected {
    background-color: #EFE7D5;
    color: #171512;
}

QMenu::separator {
    height: 1px;
    background-color: #DDD4C1;
    margin: 4px 8px;
}

QMenu::indicator {
    width: 13px;
    height: 13px;
    margin-left: 6px;
    border: 1px solid #8E8472;
    border-radius: 2px;
    background-color: #FBF8F0;
}

QMenu::indicator:checked {
    background-color: #1E1B17;
    border-color: #1E1B17;
    image: url("__CHECKBOX_CHECK_SVG__");
}
""".replace("__CHECKBOX_CHECK_SVG__", _CHECKBOX_CHECK_SVG).replace(
    "__CHECKBOX_CHECK_DISABLED_SVG__", _CHECKBOX_CHECK_DISABLED_SVG
)
