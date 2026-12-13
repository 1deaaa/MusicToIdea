"""从打开项目到第一次圈选、提问和试听的入门练习。"""

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout, QWidget,
)

from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid
from ui.theme import resolve_serif_font


QUESTIONS = (
    ("看懂这段", "请先读项目里的 AGENTS.md，再看编曲台当前选区。先告诉我曲名、选了多少个音、在哪几小节。用大白话解释这段听起来是什么感觉，指出一个值得听的地方。只讲解，别改谱。"),
    ("换种伴奏", "我想让选中的和弦更有流动感。保留原来的和弦和低音，给我一版分解和弦、一版低音保持。送到预览窗让我比较，先别改原谱。"),
    ("检查错音", "帮我检查选中这段里有没有特别突兀的音。对比前后乐句，说说理由和不确定的地方。先告诉我听哪里，不要直接删除。"),
    ("调整轻重", "我觉得选中这段有点硬。保留节奏和音高，把和弦中间的音弹轻一点。给我一个能和原谱对比的试听版本。"),
    ("继续改草稿", "请读我正在看的预览方案，保留我手动改过的音高。让后半句力度渐弱，另做一版给我听，别覆盖之前的版本。"),
    ("看不到选区", "请先读当前项目的 AGENTS.md，使用项目自带的 m2i context 查看实时编曲台。告诉我当前乐谱名和选中音符数。如果读不到，请帮我排查连接，别猜谱子或修改文件。"),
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
        self.setWindowTitle("Music2Idea  ·  AI 入门")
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
            self.intro.setText("打开能读本地文件、运行工具的 AI 助手，例如 Codex、Claude Code 或 Antigravity。在助手里选“打开文件夹”或“添加项目”，选择下面这个文件夹。")
            self.help.setText("选到能看到 Music2Idea.exe 和 AGENTS.md 的这一层就对了。保持两个窗口都开着，稍后直接在助手里提问，无需上传乐谱。")
            self.notice.setText("普通网页聊天通常读不到编曲台。助手可能将读到的内容发往其服务商，第一次建议用练习谱。随时可以从顶部“AI 入门”回来。")
            self.next.setText("下一步 · 选乐谱")
        else:
            self.title.setText("先试四小节钢琴和弦")
            self.intro.setText("点击“打开练习谱”，编曲台会载入一份有 16 个音符的钢琴小样。无需下载分轨模型，也不用先准备自己的歌。")
            self.help.setText("先点“试听”听一遍，再点“选中整轨”或从空白处拖动框选。切回 AI 助手，问一句“我刚圈的这段，能讲给不懂乐理的人听吗？”")
            self.notice.setText("已有 MIDI？选“用自己的乐谱”，可继续当前作品或在编曲台点“打开”。只有音频时，先在“分轨扒谱”里转成 MIDI。")
            self.next.setText("打开练习谱")


class PracticeBar(QFrame):
    """练习期间显示真实选区数量，只复制问句，不向外部助手发送任何内容。"""

    reopen = Signal()
    select_track = Signal()

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.setObjectName("PracticeBar")
        self.setStyleSheet("QFrame#PracticeBar{background:#F1EADB;border-bottom:1px solid #B5AA94;}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 7, 14, 8)
        layout.setSpacing(4)
        actions = QHBoxLayout()
        self.status = _label("", 10, True)
        actions.addWidget(self.status, 1)
        self.select = _button("选中整轨", self.select_track.emit)
        actions.addWidget(self.select)
        self.choice = QComboBox()
        self.choice.setAccessibleName("想让 AI 帮什么忙")
        self.choice.addItems([title for title,_ in QUESTIONS])
        actions.addWidget(self.choice)
        self.copy = _button("复制问句", self.copy_question, True)
        actions.addWidget(self.copy)
        actions.addWidget(_button("连接说明", self.reopen.emit))
        actions.addWidget(_button("结束引导", self.hide))
        layout.addLayout(actions)
        self.question = _label("")
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.question)
        self.tip = _label("", 9.5)
        self.tip.setStyleSheet("color:#705930")
        layout.addWidget(self.tip)
        self.choice.currentIndexChanged.connect(self.update_question)
        self.update_question()
        self.timer = QTimer(self)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self.refresh)
        self.hide()

    def update_question(self):
        self.question.setText(QUESTIONS[self.choice.currentIndex()][1])
        self._hint_state = None
        self.copy.setText("复制问句")
        self.refresh()

    def copy_question(self):
        QApplication.clipboard().setText(self.question.text())
        self.copy.setText("已复制问句")
        self.tip.setText("切回助手，粘贴后发送。核对曲名和音符数，答对后可从下拉菜单选“换种伴奏”。")

    def refresh(self):
        context = self.session.get_ui_context()
        count = len(context["selected_note_ids"])
        topic = self.choice.currentText()
        active = any(p.get("active") and not p.get("reference") for p in context["previews"])
        self.select.setVisible(not count and topic not in ("继续改草稿","看不到选区") and bool(context["file_path"]))
        state = (count,active,topic,context["file_path"])
        if self._hint_state != state:
            self._hint_state = state
            if active:
                self.tip.setText("点预览窗里的方案名切换试听，选“合奏”听配合。满意再采纳，想继续调整可选“继续改草稿”。")
            elif topic == "看不到选区":
                self.tip.setText("请确认助手打开了含 AGENTS.md 的文件夹，允许读取本地项目并运行工具。多个编曲台同时打开时先核对曲名。")
            elif count:
                self.tip.setText("说清楚「哪一段 + 想要的感觉 + 哪些别动 + 先听还是直接改」。可以直接说自己的话，不用复制音符。")
            else:
                self.tip.setText("第一次先试“看懂这段”。用鼠标圈选音符，助手就能读取选区。想换个问题，点上方下拉菜单。")
        if topic == "继续改草稿":
            text = "切回 AI 助手，让它接着改当前草稿" if active else "先请助手把一个方案送到预览窗"
        elif topic == "看不到选区":
            text = "保持编曲台打开，在助手里发送下面的问句"
        elif count:
            text = f"已选 {count} 个音 · 切回 AI 助手，试着这样问"
        elif context["file_path"]:
            text = "第 3 步 · 从空白处拖动框选，或选中整轨"
        else:
            text = "第 3 步 · 点下方“打开”载入 MIDI，或使用当前乐谱"
        if self.status.text() != text:
            self.status.setText(text)
            self.copy.setText("复制问句")

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)
