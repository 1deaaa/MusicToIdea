"""转谱配器选择器。对话框只编辑副本，应用后才改变整批任务的选择。"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from core.midi.instrumentation import DRUMS, FAMILIES, GM_NAMES, Palette
from ui.theme import PALETTE, resolve_serif_font
from ui.widgets import SlidingSegmentedControl


def _label(text, *, title=False, warning=False):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
    label.setFont(resolve_serif_font(13 if title else 9.5, bold=title))
    color = "brass_note" if warning else "ink_deep" if title else "ink_sub"
    label.setStyleSheet(f"color: {PALETTE[color]}")
    return label


def _button(title, action, primary=False):
    button = QPushButton(title)
    button.setObjectName("PrimaryCTA" if primary else "SecondaryButton")
    button.setAutoDefault(False)
    button.clicked.connect(action)
    return button


class PaletteDialog(QDialog):
    def __init__(self, current, parent=None):
        super().__init__(parent)
        self.setWindowTitle("转谱配器")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(_label("转谱配器", title=True), 1)
        scope = _label("应用于本批次所有歌曲")
        scope.setWordWrap(False)
        header.addWidget(scope)
        outer.addLayout(header)
        self.modes = SlidingSegmentedControl(
            [("auto", "自动识别"), ("family", "选择乐器大类"), ("exact", "锁定具体乐器")],
            initial_value=current.mode,
        )
        outer.addWidget(self.modes)
        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        auto = QWidget()
        guide = QVBoxLayout(auto)
        guide.setContentsMargins(8, 0, 8, 0)
        guide.addStretch()
        for heading, detail in (
            ("自动识别", "让模型自行判断整首歌的配器。第一次转谱或不熟悉这首歌时，保留此项即可。"),
            ("能听出几类乐器？", "选择乐器大类，让模型优先考虑熟悉的音色，其他乐器仍可保留。"),
            ("已经确认全部配器？", "锁定具体乐器，限定总谱和分轨 MIDI 中可以出现的音色。"),
        ):
            guide.addWidget(_label(heading, title=True))
            guide.addWidget(_label(detail))
            guide.addStretch()
        self.pages.addWidget(auto)

        family = QWidget()
        body = QVBoxLayout(family)
        body.setContentsMargins(0, 4, 0, 4)
        body.addWidget(_label("勾选你能听出的乐器大类。鼠标悬停可查看包含的音色。"))
        body.addSpacing(10)
        grid = QGridLayout()
        grid.setContentsMargins(12, 0, 12, 0)
        for row in range(4):
            grid.setRowStretch(row, 1)
        self.families = {}
        for index, (name, ids) in enumerate(FAMILIES.items()):
            box = QCheckBox(name)
            box.setToolTip("、".join(GM_NAMES[p] for p in ids))
            box.setChecked(name in current.selected)
            box.toggled.connect(self._refresh)
            self.families[name] = box
            grid.addWidget(box, index // 3, index % 3)
        panel = QWidget()
        panel.setLayout(grid)
        panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        body.addWidget(panel, 1)
        rule = QWidget()
        rule.setFixedHeight(1)
        rule.setStyleSheet(f"background:{PALETTE['stave_line']}")
        body.addWidget(rule)
        body.addSpacing(10)
        self.allow = QCheckBox("允许其他乐器出现")
        self.allow.setChecked(current.mode != "family" or current.allow_others)
        self.allow.toggled.connect(self._refresh)
        body.addWidget(self.allow)
        self.help = _label("")
        self.help.setContentsMargins(25, 0, 0, 0)
        body.addWidget(self.help)
        self.pages.addWidget(family)

        exact = QWidget()
        body = QVBoxLayout(exact)
        body.setContentsMargins(0, 4, 0, 0)
        body.addWidget(_label("仅在非常确定乐队全部配器时使用。只输出勾选的音色，交响乐等复杂作品漏选乐器可能导致音符缺失。", warning=True))
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("在全部音色中搜索名称或 GM 编号（0–127）")
        body.addWidget(self.search)
        columns = QHBoxLayout()
        self.groups = QListWidget()
        self.groups.setFixedWidth(158)
        self.groups.setStyleSheet("""
            QListWidget {background:#EBE2CD; border:none; padding:3px;}
            QListWidget::item {padding:5px 9px; margin:0; border:none; background:transparent;}
            QListWidget::item:hover {background:#F6F1E5;}
            QListWidget::item:selected {background:#322E27; color:#FBF8F0;}
        """)
        self.groups.addItems(["全部音色", "已选乐器", *FAMILIES])
        self.groups.setCurrentRow(0)
        columns.addWidget(self.groups)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        sheet = QWidget()
        line = QVBoxLayout(sheet)
        line.setContentsMargins(8, 4, 8, 4)
        self.programs = {}
        for p, name in enumerate(GM_NAMES):
            code = "鼓组" if p == DRUMS else f"{p:03d}"
            box = QCheckBox(f"{code}    {name}")
            box.setMinimumHeight(28)
            box.setChecked(p in current.selected)
            box.toggled.connect(self._refresh)
            line.addWidget(box)
            self.programs[p] = box
        self.empty = _label("没有匹配的音色")
        line.addWidget(self.empty)
        line.addStretch()
        self.scroll.setWidget(sheet)
        columns.addWidget(self.scroll, 1)
        body.addLayout(columns, 1)
        self.pages.addWidget(exact)
        self.groups.currentRowChanged.connect(self._browse)
        self.search.textChanged.connect(self._filter)
        footer = QHBoxLayout()
        self.count = _label("")
        footer.addWidget(self.count, 1)
        self.clear = _button("清空", self._clear)
        footer.addWidget(self.clear)
        footer.addWidget(_button("取消", self.reject))
        self.apply = _button("应用配器", self.accept, True)
        footer.addWidget(self.apply)
        outer.addLayout(footer)
        self.modes.selection_changed.connect(self._refresh)
        self._refresh()
        self.setMinimumWidth(468)
        self.resize(610, min(508, self.screen().availableGeometry().height() - 60))

    def _browse(self):
        self.search.clear()
        self._filter()

    def _filter(self):
        query = self.search.text().strip()
        row = self.groups.currentRow()
        group = FAMILIES.get(self.groups.currentItem().text())
        matches = 0
        for p, box in self.programs.items():
            if query.isdecimal():
                show = p != DRUMS and query.zfill(3) == f"{p:03d}"
            elif query:
                show = query.casefold() in GM_NAMES[p].casefold()
            elif row == 1:
                show = box.isChecked()
            else:
                show = group is None or p in group
            box.setVisible(show)
            matches += show
        self.empty.setText("还没有选择乐器" if row == 1 and not query else "没有匹配的音色")
        self.empty.setVisible(not matches)
        self.scroll.verticalScrollBar().setValue(0)

    def _boxes(self):
        return self.families if self.modes.current_value() == "family" else self.programs

    def _clear(self):
        for box in self._boxes().values():
            box.blockSignals(True)
            box.setChecked(False)
            box.blockSignals(False)
        self._refresh()

    def _refresh(self):
        mode = self.modes.current_value()
        self.pages.setCurrentIndex(("auto", "family", "exact").index(mode))
        self.help.setText("优先考虑已选大类，保留模型识别出的其他乐器。" if self.allow.isChecked()
                          else "只保留已选大类。漏选可能导致音符缺失。")
        if mode == "exact" and self.groups.currentRow() == 1:
            self._filter()
        count = sum(box.isChecked() for box in self._boxes().values())
        self.apply.setEnabled(mode == "auto" or count > 0)
        self.clear.setVisible(mode != "auto")
        self.clear.setEnabled(count > 0)
        self.count.setText("不限制乐器" if mode == "auto" else f"已选 {count} " + ("类" if mode == "family" else "种乐器"))

    def choice(self):
        mode = self.modes.current_value()
        if mode == "auto":
            return Palette()
        selected = tuple(k for k, box in self._boxes().items() if box.isChecked())
        return Palette(mode, selected, mode == "family" and self.allow.isChecked())
