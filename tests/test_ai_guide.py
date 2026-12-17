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
        self.assertEqual(len(tracks), 6)
        self.assertEqual(sum(len(t.notes) for t in tracks), 7543)
        self.assertAlmostEqual(grid.bpm, 157.89, places=1)
        bar = editor.practice
        self.assertFalse(bar.question.isHidden())
        self.assertIn("skills", bar.question.text())
        self.assertIn("全部专有技能", bar.question.text())
        self.assertIn("不改乐谱", bar.question.text())
        bar.hide()
        bar.show()
        self.assertEqual(bar.copy.text(), "复制提问")

    def test_never_overwrite_or_interrupt_file_open(self):
        path = practice_score(self.root)
        self.win.open_midi_in_editor(str(path), "")
        self.win.offer_ai_guide()
        self.assertIsNone(self.win.guide)
        path.write_bytes(b"edited")
        self.assertNotEqual(path, practice_score(self.root))
        self.assertEqual(path.read_bytes(),b"edited")

    def test_missing_soundfont_banners_and_dialog(self):
        from unittest import mock

        self.assertFalse(self.win.workspace_page.empty_model_banner.isHidden())
        self.assertIn("音源", self.win.workspace_page.empty_model_banner_label.text())
        editor = self.win.midi_editor_page
        self.assertFalse(editor.missing_sf_banner.isHidden())
        queued = []
        editor.request_download_soundfont_queue.connect(queued.append)
        with mock.patch.object(self.win, "_on_request_download_models") as mock_dl:
            self.assertTrue(editor.prompt_missing_soundfont(force=False))
            self.assertIsNotNone(editor._missing_sf_dialog)
            # 同会话非强制触发去重
            self.assertFalse(editor.prompt_missing_soundfont(force=False))
            editor._missing_sf_dialog.done(editor._missing_sf_dialog.ACTION_DOWNLOAD)
            self.app.processEvents()
            mock_dl.assert_called_once_with(["sgm_yamaha_grand_sf2"], "")
        self.assertEqual(queued, [["sgm_yamaha_grand_sf2"]])

        # 放入有效 RIFF/sfbk 头部音源后，引导条自动隐藏且不再弹窗
        sf_dir = self.root / "models" / "soundfonts"
        sf_dir.mkdir(parents=True, exist_ok=True)
        (sf_dir / "demo.sf2").write_bytes(b"RIFF" + (4096).to_bytes(4, "little") + b"sfbk" + b"\x00" * 5000)
        self.assertTrue(editor.refresh_soundfont_banner())
        self.assertTrue(editor.missing_sf_banner.isHidden())
        self.assertFalse(editor.prompt_missing_soundfont(force=True))
