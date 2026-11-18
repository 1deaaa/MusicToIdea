"""RoFormer Studio 核心模块与 PySide6 界面自动化测试套件。"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

# 确保无头环境可稳定加载 Qt
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.downloader import (  # noqa: E402
    ROUTE_AUTO,
    ROUTE_CN_MIRROR,
    ROUTE_GLOBAL,
    build_candidate_urls,
    download_model,
    import_local_model_file,
)
from core.model_catalog import (  # noqa: E402
    MODEL_ORDER,
    MODEL_SPECS,
    WORKFLOW_MODES,
    WORKFLOW_ORDER,
    auto_register_models,
    get_missing_models_for_mode,
    get_model_status,
    validate_ckpt_file,
)
from core.pipeline import (  # noqa: E402
    HardwareInfo,
    SeparationConfig,
    SeparationRunner,
    build_separator_command,
    collect_audio_files,
    describe_pipeline_steps,
)


def _create_fake_zip_ckpt(path: Path, payload_size: int = 2048) -> Path:
    """在测试目录创建包含合法 ZIP 结构的伪权重文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", b"0" * payload_size)
    return path


class ModelCatalogTests(unittest.TestCase):
    """验证 SOTA 模型配置、完整性校验与工作流解锁门控。"""

    def test_bundled_yamls_exist_and_roformer_named(self) -> None:
        models_dir = ROOT_DIR / "models"
        for mid in MODEL_ORDER:
            spec = MODEL_SPECS[mid]
            yaml_path = models_dir / spec.yaml_filename
            self.assertTrue(yaml_path.is_file(), f"缺少配置文件: {yaml_path}")
            self.assertIn("roformer", spec.yaml_filename.lower())

    def test_validate_ckpt_rejects_corrupt_and_small_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "broken.ckpt"
            p.write_bytes(b"not a zip")
            ok, _ = validate_ckpt_file(p, min_size_bytes=1, require_zip=True)
            self.assertFalse(ok)

            zip_p = _create_fake_zip_ckpt(Path(tmp) / "small.ckpt", payload_size=128)
            ok_small, reason = validate_ckpt_file(zip_p, min_size_bytes=999_999, require_zip=True)
            self.assertFalse(ok_small)
            self.assertIn("过小", reason)

            ok_pass, _ = validate_ckpt_file(zip_p, min_size_bytes=10, require_zip=True)
            self.assertTrue(ok_pass)

    def test_missing_models_gate_by_workflow_and_pure_vocal_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "models"
            mdir.mkdir()
            for mid in MODEL_ORDER:
                (mdir / MODEL_SPECS[mid].yaml_filename).write_text("training: {}\n", encoding="utf-8")

            # 无权重时所有 5 种模式均受限
            for wid in WORKFLOW_ORDER:
                self.assertTrue(len(get_missing_models_for_mode(wid, mdir)) >= 1)

            # 仅放入 karaoke_anvuew 时：lead_backing 默认受限，开启纯人声后可解锁
            patched_k = MODEL_SPECS["karaoke_anvuew"].__class__(
                **{**MODEL_SPECS["karaoke_anvuew"].__dict__, "min_size_bytes": 10}
            )
            with mock.patch.dict("core.model_catalog.MODEL_SPECS", {"karaoke_anvuew": patched_k}):
                _create_fake_zip_ckpt(mdir / patched_k.filename)
                self.assertEqual(
                    [m.model_id for m in get_missing_models_for_mode("lead_backing", mdir, False)],
                    ["leap_xe"],
                )
                self.assertEqual(
                    get_missing_models_for_mode("lead_backing", mdir, True),
                    [],
                )

    def test_auto_register_models_on_real_package(self) -> None:
        auto_register_models(ROOT_DIR / "models")
        from importlib.resources import files

        models_json_path = Path(str(files("audio_separator").joinpath("models.json")))
        data = json.loads(models_json_path.read_text(encoding="utf-8"))
        roformer = data["roformer_download_list"]
        self.assertNotIn("Roformer Model: BS-Roformer-SW-Fixed", roformer)
        for mid in MODEL_ORDER:
            spec = MODEL_SPECS[mid]
            self.assertEqual(roformer.get(spec.registration_name), {spec.filename: spec.yaml_filename})


class DownloaderTests(unittest.TestCase):
    """验证多线路排序、HTTP Range 断点续传与网盘文件导入。"""

    def test_route_url_builders(self) -> None:
        spec = MODEL_SPECS["leap_xe"]
        cn_only = build_candidate_urls(spec, ROUTE_CN_MIRROR)
        self.assertTrue(all("hf-mirror.com" in u for _, u in cn_only))

        global_only = build_candidate_urls(spec, ROUTE_GLOBAL)
        self.assertTrue(all("huggingface.co" in u for _, u in global_only))

        with mock.patch("core.downloader._head_latency", side_effect=[1.5, 0.2]):
            auto_urls = build_candidate_urls(spec, ROUTE_AUTO)
            self.assertIn("huggingface.co", auto_urls[0][1])

        with mock.patch("core.downloader._head_latency", side_effect=[0.1, 2.0]):
            auto_urls_cn = build_candidate_urls(spec, ROUTE_AUTO)
            self.assertIn("hf-mirror.com", auto_urls_cn[0][1])

    def test_resumable_part_download_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            spec = MODEL_SPECS["leap_xe"]
            (mdir / spec.yaml_filename).write_text("training: {}\n", encoding="utf-8")

            src_zip = _create_fake_zip_ckpt(root / "full.ckpt", payload_size=2048)
            full_bytes = src_zip.read_bytes()
            split_at = len(full_bytes) // 2

            # 预写入前半段 .part 文件，模拟中断后恢复
            part_path = mdir / f"{spec.filename}.part"
            part_path.write_bytes(full_bytes[:split_at])

            seen_ranges = []

            class FakeResponse:
                def __init__(self, content: bytes, status_code: int, total: int, offset: int) -> None:
                    self._content = content
                    self.status_code = status_code
                    self.headers = {
                        "Content-Length": str(len(content)),
                        "Content-Range": f"bytes {offset}-{total - 1}/{total}",
                    }

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def raise_for_status(self) -> None:
                    return None

                def iter_content(self, chunk_size: int = 1024):
                    yield self._content[:128]
                    yield self._content[128:]

            def fake_get(url, headers=None, **kwargs):
                seen_ranges.append(headers.get("Range"))
                return FakeResponse(full_bytes[split_at:], 206, len(full_bytes), split_at)

            patched_spec = mock.replace if False else spec.__class__(
                **{**spec.__dict__, "size_bytes": len(full_bytes), "min_size_bytes": 100}
            )
            with (
                mock.patch.dict("core.model_catalog.MODEL_SPECS", {"leap_xe": patched_spec}),
                mock.patch.dict("core.downloader.MODEL_SPECS", {"leap_xe": patched_spec}),
                mock.patch("core.downloader._head_latency", return_value=0.1),
                mock.patch("core.downloader.requests.get", side_effect=fake_get),
            ):
                out = download_model("leap_xe", mdir, route_mode=ROUTE_AUTO)

            self.assertEqual(seen_ranges[0], f"bytes={split_at}-")
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes(), full_bytes)
            self.assertFalse(part_path.exists())

    def test_netdisk_import_alias_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            spec = MODEL_SPECS["karaoke_anvuew"]
            (mdir / spec.yaml_filename).write_text("training: {}\n", encoding="utf-8")

            alias_src = _create_fake_zip_ckpt(root / "bs_roformer_karaoke_anvuew.ckpt", payload_size=1024)
            patched_spec = spec.__class__(**{**spec.__dict__, "min_size_bytes": 100})

            with (
                mock.patch.dict("core.model_catalog.MODEL_SPECS", {"karaoke_anvuew": patched_spec}),
                mock.patch.dict("core.downloader.MODEL_SPECS", {"karaoke_anvuew": patched_spec}),
            ):
                imported_spec, dest = import_local_model_file(alias_src, mdir)

            self.assertEqual(imported_spec.model_id, "karaoke_anvuew")
            self.assertEqual(dest.name, spec.filename)
            self.assertTrue(dest.is_file())


class PipelineTests(unittest.TestCase):
    """验证音频队列扫描、命令行构造与多工作流编排顺序。"""

    def test_collect_audio_files_dedup_and_recursive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "nested"
            sub.mkdir()
            f1 = root / "a.wav"
            f2 = sub / "b.flac"
            f3 = sub / "note.txt"
            f1.write_bytes(b"1")
            f2.write_bytes(b"2")
            f3.write_bytes(b"3")

            collected = collect_audio_files([f1, root, f1])
            self.assertEqual(collected, [f1.resolve(), f2.resolve()])

    def test_command_builder_flags(self) -> None:
        cmd = build_separator_command(
            model_filename="bs_leap_xe_voc.ckpt",
            input_file=Path("song.wav"),
            output_dir=Path("out"),
            models_dir=Path("models"),
            output_format="flac",
            overlap=4,
            use_autocast=True,
            low_vram_mode=True,
            custom_output_names={"vocals": "song_(Vocals)"},
        )
        self.assertIn("--use_autocast", cmd)
        self.assertIn("--mdxc_override_model_segment_size", cmd)
        self.assertIn("--mdxc_segment_size", cmd)
        self.assertIn("512", cmd)
        idx = cmd.index("--custom_output_names")
        self.assertEqual(json.loads(cmd[idx + 1]), {"vocals": "song_(Vocals)"})

    def test_hybrid_parallel_vs_cascade_orchestration(self) -> None:
        for strategy in ("parallel", "cascade"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                mdir = root / "models"
                mdir.mkdir()
                song = root / "demo.wav"
                song.write_bytes(b"RIFFdemo")
                out_dir = root / "output"

                call_inputs = []

                def fake_step(*, model_id, input_file, target_dir, output_format, custom_output_names, **kwargs):
                    call_inputs.append((model_id, Path(input_file).name))
                    target_dir.mkdir(parents=True, exist_ok=True)
                    result = {}
                    for stem_base in custom_output_names.values():
                        p = target_dir / f"{stem_base}.{output_format.lower()}"
                        p.write_bytes(b"audio")
                        result[stem_base] = p
                    return result

                runner = SeparationRunner(root, mdir)
                cfg = SeparationConfig(
                    mode_id="six_stem_hybrid",
                    input_files=(song,),
                    output_dir=out_dir,
                    output_format="WAV",
                    hybrid_strategy=strategy,
                )

                with (
                    mock.patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                    mock.patch("core.pipeline.auto_register_models"),
                    mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                    mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
                ):
                    results = runner.run_batch(cfg, log_cb=lambda _m: None)

                self.assertEqual(len(results), 1)
                self.assertEqual(len(results[0].generated_files), 7)
                # 确认临时 _tmp_stage 已清理
                self.assertFalse((out_dir / "demo" / "_tmp_stage").exists())

                if strategy == "parallel":
                    self.assertEqual(call_inputs, [("leap_xe", "demo.wav"), ("sw_fixed", "demo.wav")])
                else:
                    self.assertEqual(
                        call_inputs,
                        [("leap_xe", "demo.wav"), ("sw_fixed", "demo_(Instrumental).wav")],
                    )

    def test_full_flagship_produces_9_stems_and_step_labels(self) -> None:
        cfg = SeparationConfig(
            mode_id="full_flagship",
            input_files=(Path("a.wav"),),
            output_dir=Path("out"),
            hybrid_strategy="parallel",
        )
        self.assertEqual(len(describe_pipeline_steps(cfg)), 3)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            song = root / "testtrack.wav"
            song.write_bytes(b"RIFFtest")
            out_dir = root / "out"

            def fake_step(*, target_dir, output_format, custom_output_names, **kwargs):
                target_dir.mkdir(parents=True, exist_ok=True)
                out = {}
                for stem_base in custom_output_names.values():
                    p = target_dir / f"{stem_base}.{output_format.lower()}"
                    p.write_bytes(b"audio")
                    out[stem_base] = p
                return out

            runner = SeparationRunner(root, mdir)
            real_cfg = SeparationConfig(
                mode_id="full_flagship",
                input_files=(song,),
                output_dir=out_dir,
                output_format="WAV",
            )
            with (
                mock.patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
            ):
                results = runner.run_batch(real_cfg, log_cb=lambda _m: None)

            names = sorted(p.name for p in results[0].generated_files)
            self.assertEqual(len(names), 9)
            self.assertIn("testtrack_(主唱干声_Lead).wav", names)
            self.assertIn("testtrack_(和声_Backing).wav", names)
            self.assertIn("testtrack_(Guitar).wav", names)


class PySide6UITests(unittest.TestCase):
    """验证 PySide6 6.8.2 主界面实例化、模型门控锁定与页签切换逻辑。"""

    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_empty_models_locks_modes_and_shows_banner(self) -> None:
        from ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            for mid in MODEL_ORDER:
                (mdir / MODEL_SPECS[mid].yaml_filename).write_text("training: {}\n", encoding="utf-8")

            hw = HardwareInfo(
                cuda_available=True,
                gpu_name="Test GPU",
                vram_gb=8.0,
                cpu_count=8,
                recommend_autocast=True,
                recommend_low_vram=False,
                summary_text="GPU 测试态",
            )
            win = MainWindow(base_dir=root, models_dir=mdir, hw_info=hw)
            try:
                self.assertFalse(win.workspace_page.empty_model_banner.isHidden())
                self.assertIsNone(win.workspace_page._selected_mode_id)
                self.assertIn("0/3", win.header_model_pill.text())
                for card in win.workspace_page._mode_cards.values():
                    self.assertTrue(card.property("locked"))
            finally:
                win.close()

    def test_ready_single_model_auto_selects_and_switches_tabs(self) -> None:
        from ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            for mid in MODEL_ORDER:
                (mdir / MODEL_SPECS[mid].yaml_filename).write_text("training: {}\n", encoding="utf-8")

            # 仅就绪 sw_fixed
            _create_fake_zip_ckpt(mdir / MODEL_SPECS["sw_fixed"].filename)
            patched_sw = MODEL_SPECS["sw_fixed"].__class__(
                **{**MODEL_SPECS["sw_fixed"].__dict__, "min_size_bytes": 100}
            )

            hw = HardwareInfo(
                cuda_available=False,
                gpu_name="CPU",
                vram_gb=None,
                cpu_count=4,
                recommend_autocast=False,
                recommend_low_vram=False,
                summary_text="CPU 模式",
            )
            with mock.patch.dict("core.model_catalog.MODEL_SPECS", {"sw_fixed": patched_sw}):
                win = MainWindow(base_dir=root, models_dir=mdir, hw_info=hw)
                try:
                    self.assertTrue(win.workspace_page.empty_model_banner.isHidden())
                    self.assertEqual(win.workspace_page._selected_mode_id, "six_stem_direct")
                    self.assertIn("1/3", win.header_model_pill.text())

                    # 测试页面切换
                    win.switch_page(1)
                    self.assertEqual(win.stack.currentIndex(), 1)
                    win.switch_page(0)
                    self.assertEqual(win.stack.currentIndex(), 0)
                finally:
                    win.close()

    def test_drag_and_drop_acceptance_and_auto_remove_completed(self) -> None:
        from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl
        from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
        from ui.theme import APP_STYLESHEET
        from ui.workspace_page import WorkspacePage

        self.app.setStyleSheet(APP_STYLESHEET)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            for mid in MODEL_ORDER:
                (mdir / MODEL_SPECS[mid].yaml_filename).write_text("training: {}\n", encoding="utf-8")

            s1 = root / "song_one.wav"
            s2 = root / "song_two.flac"
            s1.write_bytes(b"111")
            s2.write_bytes(b"222")

            hw = HardwareInfo(False, "CPU", None, 4, False, False, "CPU")
            wp = WorkspacePage(base_dir=root, models_dir=mdir, hw_info=hw)
            wp.resize(960, 660)
            wp.show()
            try:
                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(str(s1)), QUrl.fromLocalFile(str(s2))])

                # 验证列表与外框拖放均接受且绝不崩溃
                for target in (wp.queue_list.viewport(), wp.queue_card):
                    enter_ev = QDragEnterEvent(
                        QPoint(20, 20),
                        Qt.DropAction.CopyAction,
                        mime,
                        Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier,
                    )
                    self.app.sendEvent(target, enter_ev)
                    self.assertTrue(enter_ev.isAccepted())

                    move_ev = QDragMoveEvent(
                        QPoint(20, 20),
                        Qt.DropAction.CopyAction,
                        mime,
                        Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier,
                    )
                    self.app.sendEvent(target, move_ev)
                    self.assertTrue(move_ev.isAccepted())

                drop_ev = QDropEvent(
                    QPoint(20, 20),
                    Qt.DropAction.CopyAction,
                    mime,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                )
                self.app.sendEvent(wp.queue_list.viewport(), drop_ev)
                self.assertTrue(drop_ev.isAccepted())
                self.assertEqual(len(wp._queued_files), 2)
                self.assertEqual(wp.queue_list.count(), 2)

                # 验证完成第一首后自动移出队列，第二首仍保留
                wp._on_track_completed(s1)
                self.assertEqual(len(wp._queued_files), 1)
                self.assertEqual(wp._queued_files[0].name, "song_two.flac")
                self.assertIn("1 首", wp.queue_count_pill.text())

                # 验证滑块分段切换
                wp.format_selector.set_current_value("FLAC", emit=True, animate=False)
                self.assertEqual(wp._output_format, "FLAC")
                wp.overlap_selector.set_current_value(8, emit=True, animate=False)
                self.assertEqual(wp._overlap, 8)
            finally:
                wp.close()

    def test_runner_track_done_callback_invoked_per_song(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            s1 = root / "a.wav"
            s2 = root / "b.wav"
            s1.write_bytes(b"RIFFa")
            s2.write_bytes(b"RIFFb")

            def fake_step(*, target_dir, output_format, custom_output_names, **kwargs):
                target_dir.mkdir(parents=True, exist_ok=True)
                out = {}
                for stem_base in custom_output_names.values():
                    p = target_dir / f"{stem_base}.{output_format.lower()}"
                    p.write_bytes(b"audio")
                    out[stem_base] = p
                return out

            done_paths = []
            runner = SeparationRunner(root, mdir)
            cfg = SeparationConfig(
                mode_id="vocal_inst",
                input_files=(s1, s2),
                output_dir=root / "out",
                output_format="WAV",
            )
            with (
                mock.patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
            ):
                runner.run_batch(
                    cfg,
                    log_cb=lambda _m: None,
                    # 仅保留最后执行
                    track_done_cb=lambda tr: done_paths.append(tr.input_file),
                )
            self.assertEqual(done_paths, [s1, s2])

    def test_responsive_geometry_stability_across_mode_and_tab_switches(self) -> None:
        from PySide6.QtCore import QPoint
        from ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            patched = {}
            for mid in MODEL_ORDER:
                spec = MODEL_SPECS[mid]
                (mdir / spec.yaml_filename).write_text("training: {}\n", encoding="utf-8")
                _create_fake_zip_ckpt(mdir / spec.filename)
                patched[mid] = spec.__class__(**{**spec.__dict__, "min_size_bytes": 100})

            hw = HardwareInfo(True, "Test GPU", 16.0, 8, True, False, "GPU: Test GPU (16.0 GB)")
            with mock.patch.dict("core.model_catalog.MODEL_SPECS", patched):
                win = MainWindow(base_dir=root, models_dir=mdir, hw_info=hw)
                win.show()
                try:
                    for w, h in ((1150, 750), (900, 640)):
                        win.resize(w, h)
                        self.app.processEvents()
                        vp = win.workspace_page.left_scroll.viewport()
                        for mid in WORKFLOW_ORDER:
                            win.workspace_page._on_mode_card_clicked(mid)
                            self.app.processEvents()
                            win.workspace_page.left_scroll.sync_content_width()
                            self.app.processEvents()
                            self.assertEqual(win.width(), w)
                            self.assertEqual(win.height(), h)
                            for card in win.workspace_page._mode_cards.values():
                                right_edge = card.mapTo(vp, QPoint(card.width(), 0)).x()
                                self.assertLessEqual(right_edge, vp.width())
                        win.switch_page(1)
                        self.app.processEvents()
                        self.assertEqual(win.width(), w)
                        win.switch_page(0)
                        self.app.processEvents()
                        self.assertEqual(win.width(), w)
                finally:
                    win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
