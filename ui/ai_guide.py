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
    ("看懂这段", "我不太懂乐理。能用简单的话讲讲我圈的这段吗？再听一遍时，我可以留意哪里？"),
    ("换种伴奏", "我想让这段伴奏流动起来。和弦别变，试试把音分开弹，再给我一版低音拖长的。先让我听听，别改原谱。"),
    ("检查错音", "我圈的地方听起来有点怪。能跟前后几小节比一比，告诉我哪几个音值得再听听吗？先别改。"),
    ("调整轻重", "这段听起来有点硬。能把和弦中间的音弹轻些吗？音高和节奏别动，先给我试听。"),
    ("继续改草稿", "我喜欢正在预览的这一版。保留我改过的音高，把后半句弹得越来越轻，另做一版给我听。"),
    ("看不到选区", "你能看到我在 Music2Idea 里圈的音符吗？告诉我乐谱名和选了几个音。如果看不到，帮我检查一下连接。"),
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
        self.select = _button("选中整轨", self.select_track.emit, True)
        actions.addWidget(self.select)
        self.choice = QComboBox()
        self.choice.setAccessibleName("想让 AI 帮什么忙")
        self.choice.addItems([title for title, _ in QUESTIONS])
        actions.addWidget(self.choice)
        actions.addWidget(_button("连接说明", self.reopen.emit))
        actions.addWidget(_button("结束引导", self.hide))
        layout.addLayout(actions)

        self.example = QFrame()
        self.example.setObjectName("QuestionExample")
        self.example.setStyleSheet("QFrame#QuestionExample {background:#FBF8F0; border-left:3px solid #957445;}")
        row = QHBoxLayout(self.example)
        row.setContentsMargins(10, 4, 6, 4)
        row.setSpacing(12)
        label = _label("你可以这样问", 10, True)
        label.setWordWrap(False)
        label.setStyleSheet("color:#705930")
        row.addWidget(label)
        self.question = _label("")
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.question, 1)
        self.copy = _button("复制这句话", self.copy_question)
        row.addWidget(self.copy)
        layout.addWidget(self.example)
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
        self.refresh()

    def copy_question(self):
        QApplication.clipboard().setText(self.question.text())
        self.copy.setText("已复制")
        self.tip.setText("切回你的 AI 助手，在对话框里粘贴并发送。也可以把这句话改成自己的说法。")

    def refresh(self):
        context = self.session.get_ui_context()
        count = len(context["selected_note_ids"])
        topic = self.choice.currentText()
        active = any(p.get("active") and not p.get("reference") for p in context["previews"])
        state = (count, active, topic, context["file_path"])
        if self._hint_state == state:
            return
        self._hint_state = state
        self.copy.setText("复制这句话")
        self.choice.setVisible(bool(count or active or topic == "看不到选区"))
        ready = bool(count)
        if topic == "看不到选区":
            ready = True
            text = "切回 AI 助手，问问它能否看到编曲台"
            tip = "保持编曲台打开，确认助手打开的是 Music2Idea 所在的文件夹。"
        elif topic == "继续改草稿" and (active or count):
            ready = active
            text = "切回 AI 助手，告诉它你还想改哪里" if active else "先让 AI 做一版伴奏"
            tip = "保留预览窗，直接说想留下什么、想换掉什么。" if active else "从上方菜单选择“换种伴奏”，等预览窗出现后再试。"
        elif count:
            text = f"已选 {count} 个音 · 切回你的 AI 助手聊聊这段"
            tip = "直接用自己的话问就好，不用复制音符。想听不同的弹法，试试上面的“换种伴奏”。"
        elif context["file_path"]:
            text = "第 3 步 · 先选一段你想问的音乐"
            tip = "在下面的钢琴窗里，从空白处拖出方框，圈住几个音。想听整段练习，就点“选中整轨”。"
        else:
            text = "第 3 步 · 打开一份乐谱"
            tip = "点下方“打开”选择 MIDI 文件，再从空白处拖动，圈住你想问的音符。"
        if active and topic != "看不到选区":
            tip = "点方案名切换试听，选“合奏”听配合。满意再采纳，想继续调整可选“继续改草稿”。"
        self.select.setVisible(not ready and not count and bool(context["file_path"]) and not active)
        self.example.setVisible(ready)
        self.status.setText(text)
        self.tip.setText(tip)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)
