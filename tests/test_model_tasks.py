"""覆盖按用途补齐组件、返回工作台和整曲转谱方式。"""

import threading
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from core import model_catalog as catalog
from core.downloader import DownloadCancelledError, DownloadProgress
from core.model_tasks import download_size
from core.pipeline import HardwareInfo
from ui.main_window import MainWindow
from ui.model_manager_page import _ActiveDownload, _ModelDownloadWorker
from ui.widgets import MissingModelsDialog


class ModelTaskTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        hw = HardwareInfo(
            True,
            "Test",
            16,
            8,
            True,
            False,
            "Test",
            recommended_muscriptor_variant="large",
            recommended_preset="max_perf",
        )
        self.win = MainWindow(base_dir=root, models_dir=root / "models", hw_info=hw)
        self.addCleanup(self.win.close)
        self.mp = self.win.model_page
        self.wp = self.win.workspace_page

    def install(self, *ids):
        original = catalog.get_model_status

        def status(model_id, models_dir):
            st = original(model_id, models_dir)
            return replace(st, ckpt_valid=True, ckpt_exists=True, yaml_exists=True) if model_id in ids else st

        self.enterContext(mock.patch.object(catalog, "get_model_status", status))
        self.mp.refresh_all_statuses()

    def test_download_only_selected_task(self):
        self.assertEqual(self.mp.category_selector.current_value(), "tasks")
        with mock.patch.object(self.mp, "start_download_queue") as start:
            self.mp.tasks.buttons["dettato"].click()
            start.assert_called_once_with(list(catalog.DETTATO_STAGES))
        self.wp.select_download_task("auto")
        self.assertEqual(self.wp._direct_missing(), self.mp._plans["auto"])
        ids = [m.model_id for m in self.mp._plans["auto"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len({"leap_xe", "subroformer_base"}.intersection(ids)), 1)

    def test_fusion_reuses_both_download_plans_and_restores_selection(self):
        self.wp.select_download_task("fusion")
        self.assertEqual(self.wp._direct_midi_profile, "fusion")
        self.assertEqual(self.wp.btn_start.text(), "开始联合转谱")
        self.assertFalse(self.wp.chk_direct_keep_stems.isHidden())
        self.assertFalse(self.wp.chk_direct_refine_other.isHidden())
        self.assertFalse(self.wp.chk_symphonic_bass_merge.isChecked())
        ids = [s.model_id for s in self.wp._direct_missing()]
        expected = {s.model_id for key in ("auto", "dettato") for s in self.mp._plans[key]}
        self.assertEqual(set(ids), expected)
        self.assertEqual(len(ids), len(expected))
        self.assertEqual(self.wp._direct_missing(), self.mp._plans["fusion"])
        self.wp._restore_direct_profile("piano")
        self.wp.direct_target_selector.set_current_value("auto", emit=True)
        self.assertEqual(self.wp._direct_midi_profile, "fusion")
        self.wp.song_method_selector.set_current_value("auto", emit=True, animate=False)
        self.assertEqual(self.wp._direct_midi_profile, "auto")

    def test_return_to_song(self):
        self.install(*catalog.DETTATO_STAGES)
        self.mp.tasks.buttons["dettato"].click()
        self.assertEqual(self.wp._direct_midi_profile, "dettato")
        self.assertFalse(self.wp.is_running())
        self.assertEqual(self.wp._direct_missing(), [])
        self.wp._restore_direct_profile("piano")
        self.assertTrue(self.wp.song_method_selector.isHidden())
        self.wp.direct_target_selector.set_current_value("auto", emit=True)
        self.assertEqual(self.wp._direct_midi_profile, "dettato")
        self.wp.chk_follow_beats.setChecked(True)
        self.assertEqual([m.model_id for m in self.wp._direct_missing()], ["beat_this"])

    def test_quick_six_stem(self):
        self.install("sw_fixed")
        self.wp.select_download_task("dettato")
        btn = self.mp.tasks.buttons["six_stem_hybrid"]
        self.assertIn("快速", btn.text())
        btn.click()
        self.assertEqual(self.wp._selected_mode_id, "six_stem_direct")
        self.assertEqual(self.wp.workflow_kind_selector.current_value(), "separate")
        self.assertFalse(self.mp.tasks.notices["six_stem_hybrid"].isHidden())

    def test_reset_vocal(self):
        self.install("leap_xe", "subroformer_base")
        self.mp._on_set_default_variant("leap_xe", "subroformer_base")
        self.assertEqual(catalog.load_preferred_variants(self.mp.models_dir)["leap_xe"], "subroformer_base")
        self.mp._on_set_default_variant("leap_xe", "")
        self.assertNotIn("leap_xe", catalog.load_preferred_variants(self.mp.models_dir))

    def test_details_and_resume(self):
        spec = catalog.MODEL_SPECS["sw_fixed"]
        self.assertEqual(download_size([spec], {"sw_fixed": spec.size_bytes - 1024**2}), "1 MB")
        dialog = MissingModelsDialog(mode_spec=None, missing_models=[spec])
        self.addCleanup(dialog.close)
        toggle = next(btn for btn in dialog.findChildren(QPushButton) if "查看下载明细" in btn.text())
        toggle.click()
        self.assertIn("收起", toggle.text())
        toggle.click()
        self.assertIn("查看", toggle.text())

    def _wait_until(self, predicate, timeout_s=3.0):
        import time

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_queue_pause(self):
        # 并发下载场景：多个模型同时进行时，顶栏显示汇总与“暂停全部”，
        # 与进行中任务部分重叠的任务按钮变为“下载其余”并保持可点击，完全重合的按钮禁用为“下载中”。
        from PySide6.QtCore import QThread

        tasks = {}
        for mid in catalog.DETTATO_STAGES:
            ev = threading.Event()
            th = QThread(self.mp)
            wk = _ModelDownloadWorker(mid, self.mp.models_dir, "auto", ev)
            tasks[mid] = _ActiveDownload(mid, wk, th, ev)
        self.mp._active_tasks = tasks
        self.mp._was_busy = True
        mid = catalog.DETTATO_STAGES[1]
        self.mp.refresh_all_statuses()
        self.mp._on_progress_changed(DownloadProgress(mid, "test", 5, 10, 1024**2, 1, "", "下载中"))
        self.assertFalse(self.mp.queue_panel.isHidden())
        self.assertIn("4 个模型", self.mp.queue_label.text())
        self.assertFalse(self.mp.tasks.buttons["dettato"].isEnabled())
        self.assertIn("下载中", self.mp.tasks.buttons["dettato"].text())
        self.assertTrue(self.mp.tasks.buttons["auto"].isEnabled())
        self.assertIn("下载其余", self.mp.tasks.buttons["auto"].text())
        self.assertTrue(self.mp.tasks.buttons["soundfont"].isEnabled())
        self.assertEqual(self.mp.queue_pause.text(), "暂停全部")
        self.mp.queue_pause.click()
        self.assertTrue(all(t.cancel_event.is_set() for t in tasks.values()))
        self.assertFalse(self.mp.queue_pause.isEnabled())
        self.mp._active_tasks = {}
        self.mp._was_busy = False

    def test_concurrent_downloads_and_single_pause(self):
        ui_thread = threading.get_ident()
        completion_threads = []
        original = self.mp._sync_activity_state

        def record_activity():
            if not self.mp.is_downloading():
                completion_threads.append(threading.get_ident())
            original()

        self.enterContext(mock.patch.object(self.mp, "_sync_activity_state", side_effect=record_activity))
        started = {}
        release = {}
        for mid in ("sw_fixed", "beat_this"):
            started[mid] = threading.Event()
            release[mid] = threading.Event()

        def fake_download(model_id, models_dir, route_mode, progress_cb, log_cb, cancel_event):
            started[model_id].set()
            progress_cb(DownloadProgress(model_id, f"{model_id}.ckpt", 5, 10, 2 * 1024**2, 1, "测试源", "正在下载..."))
            while not release[model_id].is_set():
                if cancel_event.is_set():
                    raise DownloadCancelledError("已暂停")
                cancel_event.wait(0.02)
            return Path(models_dir) / f"{model_id}.ckpt"

        self.enterContext(mock.patch("ui.model_manager_page.download_model", side_effect=fake_download))
        self.enterContext(mock.patch.object(QMessageBox, "information"))
        self.enterContext(mock.patch.object(QMessageBox, "warning"))

        # 先启动 sw_fixed，验证其他模型按钮未被禁用
        self.mp.start_download_queue(["sw_fixed"])
        self.assertTrue(self._wait_until(lambda: started["sw_fixed"].is_set()))
        self.assertTrue(self.mp._cards["beat_this"].action_btn.isEnabled())
        self.assertTrue(self.mp.tasks.buttons["beat_this"].isEnabled())

        # 在 sw_fixed 下载中同时启动 beat_this，验证真正并发运行
        self.mp.start_download_queue(["beat_this"])
        self.assertTrue(self._wait_until(lambda: started["beat_this"].is_set()))
        self.assertEqual(self.mp.active_download_ids(), {"sw_fixed", "beat_this"})
        self.assertIn("同时下载 2 个模型", self.mp.queue_label.text())

        # 仅暂停 sw_fixed，beat_this 必须继续保持运行不受影响
        self.mp.cancel_download("sw_fixed")
        self.assertTrue(self._wait_until(lambda: "sw_fixed" not in self.mp._active_tasks))
        self.assertIn("beat_this", self.mp._active_tasks)
        self.assertFalse(self.mp._active_tasks["beat_this"].cancel_event.is_set())
        self.assertTrue(self.mp._cards["sw_fixed"].action_btn.isEnabled())

        # 放行 beat_this 完成
        release["beat_this"].set()
        self.assertTrue(self._wait_until(lambda: not self.mp.is_downloading()))
        self.assertEqual(completion_threads, [ui_thread])
        self.assertTrue(self.mp.queue_panel.isHidden())

    def test_multi_variant_card_allows_concurrent_sizes(self):
        card = self.mp._group_cards["muscriptor_group"]
        card.select_variant("muscriptor_small")
        self.mp.refresh_all_statuses()
        card.refresh_from_statuses(
            statuses=card._last_statuses,
            part_bytes_map=card._last_part_bytes,
            downloading_ids={"muscriptor_small"},
            default_variant_id=None,
        )
        card.apply_progress(
            DownloadProgress("muscriptor_small", "small.safetensors", 3, 10, 1024**2, 2, "测试源", "正在下载...")
        )
        # 切换到同卡片内的 medium 版本，不能被强制弹回 small，且 medium 下载按钮必须可用
        card.select_variant("muscriptor_medium")
        self.assertEqual(card.active_model_id(), "muscriptor_medium")
        self.assertTrue(card.action_btn.isEnabled())
        self.assertIn("下载中", card.installed_variants_pill.text())
        self.assertFalse(card.installed_variants_pill.isHidden())

    def install_small_pack(self):
        base = [
            m.model_id for m in self.mp._plans["auto"] if not m.model_id.startswith(("game_", "muscriptor_"))
        ]
        self.install(*base, "game_small", "muscriptor_small")

    def test_optional_upgrade_and_auto_selection(self):
        self.install_small_pack()
        tasks = self.mp.tasks
        self.assertFalse(tasks.upgrade_box.isHidden())
        self.assertIn("去使用", tasks.buttons["auto"].text())
        with mock.patch.object(self.mp, "start_download_queue") as start:
            tasks.upgrade_buttons["muscriptor_group"].click()
            start.assert_called_once_with(["muscriptor_large"])
            start.reset_mock()
            tasks.upgrade_buttons["game_group"].click()
            start.assert_called_once_with(["game_large"])
        self.install("muscriptor_large", "game_large")
        self.assertTrue(tasks.upgrade_box.isHidden())
        self.assertEqual(
            catalog.get_best_available_muscriptor_model(
                self.mp.models_dir, recommended_variant="large"
            ).spec.model_id,
            "muscriptor_large",
        )
        self.assertEqual(
            catalog.get_best_available_game_model(self.mp.models_dir, vram_gb=16).spec.model_id, "game_large"
        )
        self.assertEqual(
            catalog.get_best_available_game_model(
                self.mp.models_dir, vram_gb=16, free_vram_gb=3
            ).spec.model_id,
            "game_small",
        )

    def test_no_upgrade_for_manual_choices_or_incomplete_pack(self):
        self.install("muscriptor_small", "game_small")
        self.assertTrue(self.mp.tasks.upgrade_box.isHidden())
        self.install_small_pack()
        self.mp.set_variant("small")
        self.assertEqual(set(self.mp._upgrades), {"game_group"})
        self.mp._on_set_default_variant("game_group", "game_small")
        self.assertTrue(self.mp.tasks.upgrade_box.isHidden())
        self.mp.set_variant("auto")
        self.mp._on_set_default_variant("muscriptor_group", "muscriptor_small")
        self.assertTrue(self.mp.tasks.upgrade_box.isHidden())

    def test_upgrade_for_different_cards(self):
        self.install_small_pack()
        for gb, expected in [
            (None, set()),
            (4, set()),
            (6, {"muscriptor_medium", "game_medium"}),
            (8, {"muscriptor_medium", "game_large"}),
        ]:
            with self.subTest(gb=gb):
                self.mp._vram_gb = gb
                self.mp._recommended_variant = catalog.recommend_muscriptor_variant(gb or 0, "FP16")
                self.mp.refresh_all_statuses()
                self.assertEqual({m.model_id for m in self.mp._upgrades.values()}, expected)

    def test_adaptive_card_grid_columns_and_models_dir_hint(self):
        self.win.show()
        self.win.stack.setCurrentIndex(self.win.TAB_MODELS)
        self.mp.category_selector.set_current_value("all", emit=True, animate=False)

        # 窄窗口（低于两张 640px 卡片所需宽度）时应回退单列
        self.win.resize(1160, 820)
        self.app.processEvents()
        self.mp.cards_scroll.sync_content_width()
        self.app.processEvents()
        c_left = self.mp._group_cards["leap_xe"]
        c_right = self.mp._group_cards["sw_fixed"]
        self.assertEqual(c_left.x(), 0)
        self.assertEqual(c_right.x(), 0)
        self.assertGreater(c_right.y(), c_left.y())

        # 宽屏窗口（满足两张 640px 卡片宽度）时应最多排两列且同行等高，单卡分区占满整行
        self.win.resize(1460, 900)
        self.app.processEvents()
        self.mp.cards_scroll.sync_content_width()
        self.app.processEvents()
        self.assertEqual(c_left.y(), c_right.y())
        self.assertGreater(c_right.x(), c_left.x())
        self.assertEqual(c_left.height(), c_right.height())
        sf_card = self.mp._group_cards["soundfont_group"]
        self.assertEqual(sf_card.width(), self.mp.soundfont_section.width())

        # 非内置模型卡片不再显示指定子目录路径，统一提示放入 models/ 目录
        self.assertIn("models/", self.mp._group_cards["dettato_evidence"].meta_label.text())
        self.assertNotIn("models/midi/", self.mp._group_cards["dettato_evidence"].meta_label.text())
        self.assertNotIn("models/subroformer/", c_left.meta_label.text())

    def test_weight_licenses_follow_selected_separator(self):
        self.install_small_pack()
        self.assertEqual(catalog.MODEL_SPECS["karaoke_anvuew"].license_id, "GPL-3.0")
        self.assertTrue(catalog.MODEL_SPECS["wind_mega53"].license_unconfirmed)
        self.assertIn("许可待确认", self.mp.tasks.notices["six_stem_hybrid"].text())
        self.assertIn("仅限非商用", self.mp.tasks.notices["auto"].text())
        self.install("subroformer_base", "leap_xe")
        self.assertTrue(self.mp.tasks.notices["vocal_inst"].isHidden())
        self.assertIn("Leap Xe", self.mp.tasks.notices["auto"].toolTip())
        self.mp._on_set_default_variant("leap_xe", "leap_xe")
        self.assertIn("许可待确认", self.mp.tasks.notices["vocal_inst"].text())
