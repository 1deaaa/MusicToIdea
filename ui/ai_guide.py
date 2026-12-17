"""从打开项目到第一次圈选、提问和试听的入门练习。"""

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout, QWidget,
)

from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid
from ui.theme import resolve_serif_font


SKILL_QUESTION = (
    "请查看这个项目的 skills 目录，逐项阅读其中的 SKILL.md。按用途分类，详细介绍 Music2Idea 的全部专有技能，"
    "每项举一个我可以直接问你的例子，并说明哪些需要打开乐谱、选择音符或准备原声。先介绍，不改乐谱。"
)


def practice_score(root: Path) -> Path:
    """保留用户已保存的练习，每次新建独立副本。"""
    folder = root / "projects" / "初次合奏" / "midi"
    folder.mkdir(parents=True, exist_ok=True)
    number = 1
    path = folder / "午后四小节.mid"
    while path.exists():
        number += 1
        path = folder / f"午后四小节 {number}.mid"
    notes = []
    for bar, pitches in enumerate(((48, 60, 64, 67), (45, 60, 64, 69),
                                   (41, 60, 65, 69), (43, 59, 62, 67))):
        for pitch, velocity in zip(pitches, (72, 58, 62, 81)):
            notes.append(CanonicalNote(pitch, bar*2.5, bar*2.5+2.35, velocity))
    export_canonical_tracks_to_midi([CanonicalTrack("钢琴", 0, notes=notes)], path,
                                    tempo_grid=MasterTempoGrid(bpm=96))
    return path


def _button(text, action, primary=False):
    button = QPushButton(text)
    button.setObjectName("PrimaryCTA" if primary else "SecondaryButton")
    button.setAutoDefault(False)
    button.clicked.connect(action)
    return button


def _label(text, size=10.5, bold=False):
    label = QLabel(text)
    label.setFont(resolve_serif_font(size, bold=bold))
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class GuideDialog(QDialog):
    """引导用户定位根目录，再选择练习或当前工程。"""

    start = Signal(bool)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = root
        self.setWindowTitle("Music2Idea  ·  入门引导")
        self.setMinimumWidth(544)
        self.setStyleSheet("QFrame#Folder {background:#F0E9D9;border:1px solid #D7CDBA;border-radius:5px;}"
                           "QLineEdit {background:transparent;border:none;color:#423923;padding:2px;}")
        body = QVBoxLayout(self)
        body.setContentsMargins(26, 22, 26, 20)
        body.setSpacing(12)
        self.steps = _label("", 10, True)
        self.steps.setStyleSheet("color:#7B633A")
        body.addWidget(self.steps)
        self.title = _label("", 17, True)
        body.addWidget(self.title)
        self.intro = _label("")
        body.addWidget(self.intro)
        self.folder = QFrame()
        self.folder.setObjectName("Folder")
        line = QHBoxLayout(self.folder)
        self.path = QLineEdit(str(root))
        self.path.setReadOnly(True)
        self.path.setToolTip(str(root))
        self.path.setAccessibleName("音乐助手要打开的项目文件夹")
        line.addWidget(self.path, 1)
        self.copy = _button("复制路径", self.copy_path)
        line.addWidget(self.copy)
        line.addWidget(_button("打开目录", self.open_folder))
        body.addWidget(self.folder)
        self.help = _label("")
        body.addWidget(self.help)
        self.notice = _label("", 9.5)
        self.notice.setStyleSheet("color:#66583F")
        body.addWidget(self.notice)
        body.addStretch()
        actions = QHBoxLayout()
        self.skip = _button("暂时跳过", self.reject)
        self.back = _button("上一步", lambda: self.page(0))
        self.current = _button("用自己的乐谱", lambda: self.start.emit(False))
        self.next = _button("下一步", self.advance, True)
        actions.addWidget(self.skip)
        actions.addWidget(self.back)
        actions.addStretch()
        actions.addWidget(self.current)
        actions.addWidget(self.next)
        body.addLayout(actions)
        self.page(0)
        self.resize(604, 392)

    def copy_path(self):
        QApplication.clipboard().setText(str(self.root))
        self.copy.setText("已复制")

    def open_folder(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root))):
            self.notice.setText("未能打开目录。请复制上面的路径，粘贴到文件资源管理器的地址栏。")

    def advance(self):
        if self.step == 0:
            self.page(1)
        else:
            self.start.emit(True)

    def page(self, step):
        self.step = step
        self.steps.setText(("第 1 步  /  共 3 步    ·    让助手打开项目",
                            "第 2 步  /  共 3 步    ·    在编曲台选一份谱")[step])
        self.folder.setVisible(step == 0)
        self.current.setVisible(step == 1)
        self.back.setVisible(step == 1)
        self.copy.setText("复制路径")
        if step == 0:
            self.title.setText("和自己的 AI 一起听懂一段音乐")
            self.intro.setText("打开能读本地文件、运行工具的 AI 助手，例如 Work buddy、DeepSeek Harness、Codex、Claude Code、Antigravity。在助手里选“打开文件夹”或“添加项目”，选择下面这个文件夹。")
            self.help.setText("选中放着 Music2Idea.exe 的文件夹就对了。保持两个窗口都开着，稍后直接在助手里提问，无需上传乐谱。")
            self.notice.setText("普通网页聊天通常读不到编曲台。助手可能将读到的内容发往其服务商，第一次建议用练习谱。随时可以从顶部“入门引导”回来。")
            self.next.setText("下一步 · 选乐谱")
        else:
            self.title.setText("先试四小节钢琴和弦")
            self.intro.setText("点击“打开练习谱”，编曲台会载入一份有 16 个音符的钢琴小样。无需下载分轨模型，也不用先准备自己的歌。")
            self.help.setText("打开后可以先点“试听”听一遍。下一步会告诉你怎样向 AI 助手了解它能做什么。")
            self.notice.setText("已有 MIDI？选“用自己的乐谱”，可继续当前作品或在编曲台点“打开”。只有音频时，先在“分轨扒谱”里转成 MIDI。")
            self.next.setText("打开练习谱")


class PracticeBar(QFrame):
    """无需选区即可复制技能导览提问，不读取或发送当前乐谱。"""

    reopen = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PracticeBar")
        self.setStyleSheet("QFrame#PracticeBar{background:#F1EADB;border-bottom:1px solid #B5AA94;}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 8, 16, 10)
        layout.setSpacing(5)
        actions = QHBoxLayout()
        actions.addWidget(_label("第 3 步  /  共 3 步    ·    想知道 AI 能帮你做什么？", 11, True), 1)
        actions.addWidget(_button("连接说明", self.reopen.emit))
        actions.addWidget(_button("结束引导", self.hide))
        layout.addLayout(actions)
        self.tip = _label("打开刚才连接的 AI 助手，把下面这句话发给它。无需选中音符。", 9.5)
        self.tip.setStyleSheet("color:#705930")
        layout.addWidget(self.tip)
        box = QFrame()
        box.setObjectName("QuestionExample")
        box.setStyleSheet("QFrame#QuestionExample {background:#FBF8F0; border-left:3px solid #957445;}")
        row = QHBoxLayout(box)
        row.setContentsMargins(10, 6, 8, 6)
        self.question = _label(SKILL_QUESTION, 9.5)
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.question, 1)
        self.copy = _button("复制提问", self.copy_question, True)
        row.addWidget(self.copy)
        layout.addWidget(box)
        self.hide()

    def copy_question(self):
        QApplication.clipboard().setText(SKILL_QUESTION)
        self.copy.setText("已复制")
        self.tip.setText("切回 AI 助手，在对话框里粘贴并发送。")

    def showEvent(self, event):
        super().showEvent(event)
        self.copy.setText("复制提问")
        self.tip.setText("打开刚才连接的 AI 助手，把下面这句话发给它。无需选中音符。")
