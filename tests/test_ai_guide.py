"""新手引导与本地练习谱的回归测试。"""

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from ui.widgets import SlidingSegmentedControl

from core.midi.exporter import read_midi_score
from core.pipeline import HardwareInfo
from ui.ai_guide import practice_score
from ui.main_window import MainWindow


class NavigationTests(unittest.TestCase):
    def test_interrupted_slide_settles_on_selected_tab(self):
        app = QApplication.instance() or QApplication([])
        tabs = SlidingSegmentedControl([(0, "分轨扒谱"), (1, "编曲台"), (2, "组件下载")])
        self.addCleanup(tabs.close)
        tabs.show()
        app.processEvents()
        for i in (1, 2, 0):
            tabs.set_current_value(i)
            tabs._step(45, 0)
            self.assertTrue(tabs._animating)
            if i == 1:
                tabs.hide()
                tabs.show()
            elif i == 2:
                app.sendEvent(tabs, QEvent(QEvent.Type.ActivationChange))
            else:
                tabs.resize(tabs.width() + 40, tabs.height())
            self.assertFalse(tabs._animating)
            target = tabs._segment_rects()[i]
            self.assertEqual((tabs._pill_x, tabs._pill_w), (target.x(), target.width()))


class GuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        models = self.root / "models"
        models.mkdir()
        hw = HardwareInfo(cuda_available=False, gpu_name="", vram_gb=0, cpu_count=8,
                          recommend_autocast=False, recommend_low_vram=True, summary_text="测试")
        self.win = MainWindow(base_dir=self.root, models_dir=models, hw_info=hw)
        self.addCleanup(self.win.close)
        self.win.show()

    def test_skip_and_manual_return(self):
        self.win.offer_ai_guide()
        guide = self.win.guide
        self.assertTrue(guide.isVisible())
        guide.next.click()
        self.assertEqual(guide.step, 1)
        guide.back.click()
        self.assertEqual(guide.step, 0)
        guide.skip.click()
        self.assertTrue(self.win.guide_seen.exists())
        self.win.offer_ai_guide()
        self.assertFalse(guide.isVisible())
        self.win.guide_button.click()
        self.assertTrue(guide.isVisible())
        guide.next.click()
        guide.current.click()
        self.assertFalse(self.win.midi_editor_page.practice.isHidden())
        self.assertFalse((self.root / "projects").exists())

    def test_exercise_and_selection(self):
        self.win.offer_ai_guide()
        guide = self.win.guide
        guide.next.click()
        guide.next.click()
        editor = self.win.midi_editor_page
        path = editor.session.get_current_midi_path()
        tracks, grid, *_ = read_midi_score(path)
        self.assertEqual(len(tracks[0].notes), 16)
        self.assertAlmostEqual(grid.bpm, 96, places=2)
        bar = editor.practice
        self.assertTrue(bar.example.isHidden())
        self.assertFalse(bar.select.isHidden())
        editor.session.update_ui_context({"selected_note_ids":["1","2","3","4"]})
        bar.refresh()
        self.assertIn("4 个音", bar.status.text())
        self.assertFalse(bar.example.isHidden())
        self.assertTrue(bar.select.isHidden())
        for i in range(bar.choice.count()):
            bar.choice.setCurrentIndex(i)
            self.assertNotIn("AGENTS.md", bar.question.text())
            self.assertNotIn("m2i", bar.question.text())
        bar.choice.setCurrentText("换种伴奏")
        self.assertIn("别改原谱", bar.question.text())
        editor.session.update_ui_context({"previews":[{"active":True,"reference":False}]})
        bar.refresh()
        self.assertIn("合奏",bar.tip.text())
        bar.hide()
        self.assertFalse(bar.timer.isActive())

    def test_never_overwrite_or_interrupt_file_open(self):
        path = practice_score(self.root)
        self.win.open_midi_in_editor(str(path), "")
        self.win.offer_ai_guide()
        self.assertIsNone(self.win.guide)
        path.write_bytes(b"edited")
        self.assertNotEqual(path, practice_score(self.root))
        self.assertEqual(path.read_bytes(),b"edited")
