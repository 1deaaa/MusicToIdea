"""批次计时、子进度解析及工作台生命周期回归。"""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox

from core.pipeline import BatchProgress, HardwareInfo, model_error_line
from ui.run_progress import StepProgress, WAIT_SECONDS, elapsed_text, load_guide, parse_step_progress
from ui.workspace_page import WorkspacePage


LINE = "      18%|█▊        | 14/79 [00:06<00:27,  2.33it/s]"


class RunProgressTests(unittest.TestCase):
    def test_model_output(self):
        self.assertEqual(parse_step_progress(LINE), StepProgress(14, 79, "00:27"))
        self.assertEqual(parse_step_progress("\r  0%|          | 0/79 [00:00<?, ?it/s]"),
                         StepProgress(0, 79, ""))
        self.assertEqual(parse_step_progress("分离:  50%|\x1b[32m#####\x1b[0m| 3/6 [1:03:22<1:04:12, 120s/it]"),
                         StepProgress(3, 6, "1:04:12"))
        self.assertEqual(parse_step_progress("100%|████| 79/79 [00:33<00:00, 2.4it/s]").eta, "")
        self.assertEqual(StepProgress(999, 1000, "").percent, 99)
        for bad in ("[1/2] 已完成 50%", "18%| | 14/0 [00:06<00:27]",
                    "18%| | 15/14 [00:06<00:27]", "歌词 18%| | 1/2 [00:06<00:27]"):
            self.assertIsNone(parse_step_progress(bad))

    def test_long_run(self):
        self.assertEqual(elapsed_text(3599.99), "59:59")
        self.assertEqual(elapsed_text(90061), "25:01:01")

    def test_zero_wait_and_error_recovery(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch("ui.run_progress.time.monotonic", return_value=0) as clock:
            root = Path(tmp)
            hw = HardwareInfo(True, "GeForce GTX 1660 SUPER", 6, 8, True, False, "GPU")
            page = WorkspacePage(root, root / "models", hw)
            page._runner = Mock()
            details = page.run_details
            stage = BatchProgress(0, 1, 1, 1, 4, "练习", "运行模型")
            page._set_running_state(True)
            page._on_progress_changed(stage)
            clock.return_value = WAIT_SECONDS-1
            page._on_progress_changed(stage)
            details._tick()
            self.assertTrue(page.wait_panel.isHidden())
            clock.return_value += 1
            details._tick()
            details._tick()
            self.assertFalse(page.wait_panel.isHidden())
            self.assertIn("如何检查", page.wait_help.text())
            self.assertEqual(page.log_console.toPlainText().count("[进度提醒]"), 1)
            page._runner.cancel.assert_not_called()
            page.append_log("RuntimeError: CUDA out of memory")
            self.assertIn("CUDA out of memory", page.wait_label.toolTip())
            self.assertEqual(page.wait_help.text(), "查看错误")
            page.append_log(LINE)
            self.assertTrue(page.wait_panel.isHidden())
            clock.return_value += WAIT_SECONDS-1
            page.append_log("19%|██| 15/79 [02:33<03:31, 2s/it]")
            clock.return_value += 10
            details._tick()
            self.assertTrue(page.wait_panel.isHidden())
            next_stage = BatchProgress(25, 1, 1, 2, 4, "练习", "转写")
            page._on_progress_changed(next_stage)
            clock.return_value += WAIT_SECONDS
            details._tick()
            self.assertTrue(page.wait_panel.isHidden())
            page.append_log("0%|    | 0/79 [00:00<?, ?it/s]")
            clock.return_value += WAIT_SECONDS
            page._on_progress_changed(next_stage)
            details._tick()
            self.assertIn("本轮", page.wait_label.toolTip())
            self.assertNotIn("CUDA", page.wait_label.toolTip())
            page._stop_separation()
            clock.return_value += WAIT_SECONDS
            details._tick()
            self.assertTrue(page.wait_panel.isHidden())
            page._cleanup_worker()
            page.close()
            app.processEvents()

    def test_error_and_load_guidance(self):
        self.assertFalse(model_error_line("FutureWarning: CUDA is available"))
        self.assertIn("no kernel image", model_error_line("RuntimeError: CUDA error: no kernel image is available"))
        self.assertIn("Ctrl + Shift + Esc", load_guide(True))
        self.assertIn("Compute", load_guide(True))
        self.assertIn("显卡空闲", load_guide(False))

    def test_batch_stage_cancel_and_restart(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(QMessageBox, "critical"), \
                patch.object(QMessageBox, "information"):
            root = Path(tmp)
            page = WorkspacePage(root, root / "models", HardwareInfo(False, "CPU", None, 4, False, False, "CPU"))
            details = page.run_details
            stage = BatchProgress(20, 1, 3, 2, 5, "长曲名" * 60, "拆分鼓组")
            page._runner = Mock()
            with patch("ui.run_progress.time.monotonic", return_value=10) as clock:
                page._set_running_state(True)
                page._on_progress_changed(stage)
                page.append_log(LINE)
                self.assertIn(LINE, page.log_console.toPlainText())
                self.assertEqual(details.step.percent, 18)
                self.assertIn("20%", page.status_pct_label.text())
                page._on_progress_changed(stage)
                self.assertIsNone(details.step)
                page.append_log(LINE)
                page._stop_separation()
                page.append_log(LINE)
                self.assertIsNone(details.step)
                clock.return_value = 138.7
                page._on_batch_finished(False, "已中止", [])
                self.assertEqual(details.elapsed, "02:08")
                clock.return_value = 500
                page._cleanup_worker()
                self.assertEqual(details.elapsed, "02:08")
                for ok in (False, True):
                    page._set_running_state(True)
                    self.assertEqual(details.elapsed, "00:00")
                    page.append_log(LINE)
                    clock.return_value += 5
                    page._on_batch_finished(ok, "结束", [])
                    self.assertIsNone(details.step)
                    self.assertEqual(details.elapsed, "00:05")
            page.close()
            app.processEvents()
