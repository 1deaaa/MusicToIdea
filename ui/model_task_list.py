"""按音乐用途展示组件，技术型号留在全部模型页。"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.model_catalog import MIDI_TARGET_PROFILES, SONG_PROFILES
from core.model_tasks import available_task, download_size
from ui.theme import resolve_serif_font
from ui.widgets import build_folio_header

_SECTIONS = (
    (
        "转成 MIDI",
        "整曲转谱，按需要选择",
        (
            ("auto", "分轨转谱", "想分清谁在弹什么？先拆开歌声和乐器，再逐轨记谱。还可以保留分轨音频。"),
            (
                "dettato",
                "整曲速写",
                "省去分轨时间，直接听原曲。有些尾音拆开后会变弱，连着伴奏听有机会记得更全。只出多轨 MIDI，有时会把音符分给别的乐器。",
            ),
            ("fusion", "联合转谱", MIDI_TARGET_PROFILES["fusion"].subtitle),
        ),
    ),
    (
        "分离音频",
        "按想单独听的声音选择",
        (
            ("vocal_inst", "人声与伴奏", "提取清唱，或留一份伴奏用来练唱。"),
            ("six_stem_hybrid", "乐器分轨", "把人声、钢琴、吉他、贝斯、鼓和其他伴奏分开听。"),
            ("lead_backing", "主唱与和声", "把主唱和背后的和声分开，逐句听和声是怎么唱的。"),
            ("full_flagship", "人声和乐器全拆", "同时需要主唱、和声和各件乐器时再选，处理时间更长。"),
        ),
    ),
    (
        "按需增强",
        "以后用到时再加",
        (
            ("other_refine", "弦乐与管乐细分", "搭配乐器分轨或分轨转谱，把弦乐和管乐从其他伴奏里分出来。"),
            ("beat_this", "节拍识别", "让小节线对准原曲。遇到渐快、渐慢的录音，还能在转谱时选择跟拍。"),
            ("soundfont", "MIDI 试听音色", "在编曲台用更丰富的乐器音色试听乐谱，也可使用自己已有的音源。"),
        ),
    ),
)


_WORKSPACE_TASKS = {*SONG_PROFILES, "vocal_inst", "six_stem_hybrid", "lead_backing", "full_flagship"}


class TaskList(QWidget):
    requested = Signal(str)
    upgrade_requested = Signal(str)

    def __init__(self):
        super().__init__()
        self.buttons = {}
        self.notices = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        for title, caption, tasks in _SECTIONS:
            layout.addLayout(build_folio_header(title, caption))
            group = QFrame()
            group.setObjectName("SectionCard")
            rows = QVBoxLayout(group)
            rows.setContentsMargins(14, 8, 14, 8)
            rows.setSpacing(7)
            for i, (key, name, description) in enumerate(tasks):
                if i:
                    rule = QFrame()
                    rule.setFixedHeight(1)
                    rule.setStyleSheet("background: #D8CCB6;")
                    rows.addWidget(rule)
                row = QHBoxLayout()
                row.setSpacing(12)
                copy = QVBoxLayout()
                copy.setSpacing(3)
                heading = QLabel(name)
                heading.setFont(resolve_serif_font(11, title=True, bold=True))
                copy.addWidget(heading)
                detail = QLabel(description)
                detail.setObjectName("MutedHint")
                detail.setFont(resolve_serif_font(9.3))
                detail.setWordWrap(True)
                copy.addWidget(detail)
                notice = QLabel("部分组件仅限非商用")
                notice.setObjectName("BadgeNonCommercial")
                copy.addWidget(notice, alignment=Qt.AlignmentFlag.AlignLeft)
                self.notices[key] = notice
                row.addLayout(copy, 1)
                button = QPushButton()
                button.setObjectName("SecondaryButton")
                button.setAccessibleName(name)
                button.setMinimumWidth(145)
                button.clicked.connect(lambda checked=False, task=key: self.requested.emit(task))
                self.buttons[key] = button
                row.addWidget(button)
                rows.addLayout(row)
                if key == "auto":
                    rows.addWidget(self._build_upgrades())
            layout.addWidget(group)

    def _build_upgrades(self):
        self.upgrade_box = QWidget()
        layout = QVBoxLayout(self.upgrade_box)
        layout.setContentsMargins(0, 4, 0, 0)
        hint = QLabel("你的显卡还能用更大的版本。按需升级，原来的版本会保留。")
        hint.setObjectName("MutedHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.upgrade_buttons = {}
        self.upgrade_rows = {}
        for group, text in (
            ("muscriptor_group", "乐器转谱 · 伴奏复杂时，可能听清更多吉他和贝斯的音符。"),
            ("game_group", "歌声转谱 · 转音较多时，可能记下更多旋律细节。"),
        ):
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            label = QLabel(text)
            label.setWordWrap(True)
            label.setFont(resolve_serif_font(9.3))
            line.addWidget(label, 1)
            button = QPushButton()
            button.setObjectName("SecondaryButton")
            button.setMinimumWidth(145)
            button.clicked.connect(
                lambda checked=False, btn=button: self.upgrade_requested.emit(btn.property("model_id"))
            )
            line.addWidget(button)
            layout.addWidget(row)
            self.upgrade_buttons[group] = button
            self.upgrade_rows[group] = row
        self.upgrade_box.hide()
        return self.upgrade_box

    def refresh(self, plans, partial, busy, upgrades, warnings, downloading_ids=()):
        del busy  # 改为按具体模型判断是否正在下载，支持多模型并发下载
        active = set(downloading_ids)
        self.upgrade_box.setVisible(bool(upgrades))
        for group, button in self.upgrade_buttons.items():
            spec = upgrades.get(group)
            self.upgrade_rows[group].setVisible(spec is not None)
            if spec is None:
                continue
            button.setProperty("model_id", spec.model_id)
            if spec.model_id in active:
                button.setText("下载中")
                button.setAccessibleName(f"正在下载 {spec.short_name}")
                button.setToolTip(f"{spec.short_name}\n正在下载中，可同时下载其他组件。")
                button.setEnabled(False)
            else:
                action = "继续升级" if partial.get(spec.model_id) else "升级"
                button.setText(f"{action} · {download_size([spec], partial)}")
                button.setAccessibleName(f"{action} {spec.short_name}")
                button.setToolTip(f"{spec.short_name}\n下载后自动选用，显存紧张时仍可用原版。")
                button.setEnabled(True)

        for key, button in self.buttons.items():
            task = available_task(key, plans)
            missing = plans[task]
            blocked = any(m.model_format == "builtin_pt" for m in missing)
            ready = not missing
            in_flight = [m for m in missing if m.model_id in active]
            remaining = [m for m in missing if m.model_id not in active]
            resume = any(partial.get(m.model_id) for m in remaining)
            action = "继续下载" if resume else "下载"
            if task != key:
                text = "快速版 · 去使用"
                enabled = True
                tooltip = "已能快速拆出六轨。想让人声更干净，可以再下载「人声与伴奏」。"
            elif ready:
                text = "已就绪 · 去使用" if key in _WORKSPACE_TASKS else "已就绪"
                enabled = key in _WORKSPACE_TASKS
                tooltip = "现有组件已能完成这个任务。"
            elif blocked:
                text = "需修复内置组件"
                enabled = False
                tooltip = "请在全部模型中检查内置组件。"
            elif in_flight and not remaining:
                text = "下载中" if len(in_flight) == 1 else f"下载中 ({len(in_flight)} 项)"
                enabled = False
                tooltip = "正在下载以下组件：\n" + "\n".join(m.short_name for m in in_flight)
            elif in_flight and remaining:
                text = f"下载其余 · {download_size(remaining, partial)}"
                enabled = True
                tooltip = (
                    "以下组件已在下载中：\n"
                    + "\n".join(m.short_name for m in in_flight)
                    + "\n\n点击可同时补齐其余组件（下载量为估算值）：\n"
                    + "\n".join(m.short_name for m in remaining)
                )
            else:
                text = f"{action} · {download_size(missing, partial)}"
                enabled = True
                tooltip = "只补齐以下组件，下载量为估算值。\n" + "\n".join(m.short_name for m in missing)
            button.setText(text)
            button.setEnabled(enabled)
            button.setToolTip(tooltip)
            label, detail = warnings[task]
            self.notices[key].setText(label)
            self.notices[key].setVisible(bool(label))
            self.notices[key].setToolTip(detail)
