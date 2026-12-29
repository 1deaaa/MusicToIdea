"""Music2Idea 核心模块与 PySide6 界面自动化测试套件。"""

from __future__ import annotations

import json
import os
import struct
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
    ALL_MODEL_ORDER,
    MIDI_MODEL_ORDER,
    MODEL_ORDER,
    MODEL_SPECS,
    SEPARATION_MODEL_ORDER,
    WORKFLOW_MODES,
    WORKFLOW_ORDER,
    auto_register_models,
    get_missing_models_for_direct_midi,
    get_missing_models_for_midi_targets,
    get_missing_models_for_mode,
    get_model_status,
    get_stem_sota_routing_table,
    inspect_muscriptor_safetensors_variant,
    validate_ckpt_file,
    validate_safetensors_file,
    validate_zip_onnx_dir,
)
from core.pipeline import (  # noqa: E402
    DirectMidiConfig,
    HardwareInfo,
    SeparationConfig,
    SeparationRunner,
    build_separator_command,
    collect_audio_files,
    describe_pipeline_steps,
    detect_hardware_info,
    estimate_peak_vram,
    resolve_preset_parameters,
)


def _create_fake_zip_ckpt(path: Path, payload_size: int = 2048) -> Path:
    """在测试目录创建包含合法 ZIP 结构的伪权重文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", b"0" * payload_size)
    return path


def _create_fake_safetensors(path: Path, *, dim: int = 1024, payload_size: int = 256) -> Path:
    """在测试目录创建带合法 JSON 张量头部索引的伪 safetensors 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "out_norm.weight": {"dtype": "BF16", "shape": [dim], "data_offsets": [0, payload_size]},
    }
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * payload_size)
    return path


def _create_fake_game_zip(path: Path) -> Path:
    """创建包含 OpenVPI GAME v1.0.3 ONNX 必需文件的测试 ZIP 包。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.dumps({"samplerate": 44100, "timestep": 0.01, "languages": {"zh": 1}, "loop": True})
    with zipfile.ZipFile(path, "w") as zf:
        prefix = "GAME-1.0.3-small-onnx/"
        zf.writestr(prefix + "config.json", cfg)
        for name in ("encoder.onnx", "segmenter.onnx", "estimator.onnx", "dur2bd.onnx", "bd2dur.onnx"):
            zf.writestr(prefix + name, b"ONNX_DUMMY_PAYLOAD" * 8)
    return path


SEPARATOR_YAML_IDS = tuple(mid for mid in MODEL_ORDER if MODEL_SPECS[mid].yaml_filename)


class ModelCatalogTests(unittest.TestCase):
    """验证 SOTA 模型配置、完整性校验与工作流解锁门控。"""

    def test_bundled_yamls_exist_and_separator_named(self) -> None:
        models_dir = ROOT_DIR / "models"
        for mid in SEPARATOR_YAML_IDS:
            spec = MODEL_SPECS[mid]
            yaml_path = models_dir / spec.yaml_filename
            self.assertTrue(yaml_path.is_file(), f"缺少配置文件: {yaml_path}")
            # 外部 audio-separator 库依赖 YAML 文件名中的 "roformer" 关键字触发 RoformerLoader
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
            for mid in SEPARATOR_YAML_IDS:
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
                    ["subroformer_base"],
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
        for mid in SEPARATOR_YAML_IDS:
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

        # 吞吐速率优先：即使官方源首包延迟更高，只要真实下载速率更快就应选中官方源（且无 150ms 偏向）
        with mock.patch(
            "core.downloader._probe_route_metrics",
            side_effect=[
                {"reachable": True, "ttfb_s": 0.08, "speed_bps": 1_500_000.0, "sample_bytes": 524_288},
                {"reachable": True, "ttfb_s": 0.35, "speed_bps": 8_000_000.0, "sample_bytes": 524_288},
            ],
        ):
            auto_urls = build_candidate_urls(spec, ROUTE_AUTO)
            self.assertIn("huggingface.co", auto_urls[0][1])

        # 无吞吐样本时直接比 TTFB，去掉原有 150ms 国内偏向（官方源快 50ms 也应胜出）
        with mock.patch(
            "core.downloader._probe_route_metrics",
            side_effect=[
                {"reachable": True, "ttfb_s": 0.25, "speed_bps": 0.0, "sample_bytes": 0},
                {"reachable": True, "ttfb_s": 0.20, "speed_bps": 0.0, "sample_bytes": 0},
            ],
        ):
            auto_urls_ttfb = build_candidate_urls(spec, ROUTE_AUTO)
            self.assertIn("huggingface.co", auto_urls_ttfb[0][1])

        with mock.patch(
            "core.downloader._probe_route_metrics",
            side_effect=[
                {"reachable": True, "ttfb_s": 0.10, "speed_bps": 5_000_000.0, "sample_bytes": 524_288},
                {"reachable": True, "ttfb_s": 0.40, "speed_bps": 1_000_000.0, "sample_bytes": 524_288},
            ],
        ):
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
                mock.patch(
                    "core.downloader._probe_route_metrics",
                    return_value={"reachable": True, "ttfb_s": 0.1, "speed_bps": 2_000_000.0, "sample_bytes": 524_288},
                ),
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

    def test_separator_launches_with_portable_python_from_gui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "便携 Python"
            scripts = runtime / "Scripts"
            scripts.mkdir(parents=True)
            (scripts / "audio-separator.exe").touch()
            with mock.patch.object(sys, "executable", str(runtime / "pythonw.exe")):
                cmd = build_separator_command(
                    model_filename="bs_leap_xe_voc.ckpt",
                    input_file=Path("歌曲.mp3"),
                    output_dir=Path("out"),
                    models_dir=Path("models"),
                    output_format="WAV",
                    overlap=4,
                    use_autocast=True,
                    low_vram_mode=False,
                )

        self.assertEqual(cmd[0], str(runtime / "python.exe"))
        self.assertEqual(cmd[1:3], ["-m", "core.separator_cli"])
        self.assertEqual(cmd[3], "歌曲.mp3")

    @mock.patch("core.pipeline.vocal_separator_id", return_value="leap_xe")
    def test_leap_preserves_song_name_when_separator_sanitizes_output(self, _variant) -> None:
        separator_script = """
import json, re, sys
from pathlib import Path
args = sys.argv[1:]
out = Path(args[args.index('--output_dir') + 1])
names = json.loads(args[args.index('--custom_output_names') + 1])
for stem, name in names.items():
    name = re.sub(r'_+', '_', name).strip('_. ')
    (out / f'{name}.wav').write_text(stem, encoding='utf-8')
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = root / "_歌名__现场.ogg"
            config = SeparationConfig("vocal_inst", (song,), root / "out")
            runner = SeparationRunner(root, root / "models")
            with (
                mock.patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                mock.patch("core.pipeline.configure_ffmpeg_env"),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline._resolve_cli_entrypoint", return_value=[sys.executable, "-c", separator_script]),
            ):
                results = runner.run_batch(config, lambda _: None)

            self.assertEqual(
                {p.name: p.read_text(encoding="utf-8") for p in results[0].generated_files},
                {"_歌名__现场_(Vocals).wav": "vocals", "_歌名__现场_(Instrumental).wav": "other"},
            )
            self.assertCountEqual(list(results[0].track_output_dir.iterdir()), results[0].generated_files)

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
                    self.assertEqual(call_inputs, [("subroformer_base", "demo.wav"), ("sw_fixed", "demo.wav")])
                else:
                    self.assertEqual(
                        call_inputs,
                        [("subroformer_base", "demo.wav"), ("sw_fixed", "demo_(Instrumental).wav")],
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

    def test_workers_log_original_exception_chain(self) -> None:
        from ui.workspace_page import _DirectMidiWorker, _SeparationWorker

        def fail(*args, **kwargs):
            try:
                raise OSError("底层工具原始错误\n第二行详情")
            except OSError as exc:
                raise RuntimeError("导出失败") from exc

        for worker_cls, method in (
            (_SeparationWorker, "run_batch"),
            (_DirectMidiWorker, "run_direct_midi_batch"),
        ):
            with self.subTest(worker=worker_cls.__name__):
                runner = mock.Mock(spec=SeparationRunner)
                getattr(runner, method).side_effect = fail
                worker = worker_cls(runner, mock.Mock())
                logs = []
                results = []
                worker.log_line.connect(logs.append)
                worker.finished.connect(lambda *args: results.append(args))

                worker.run()

                log = "\n".join(logs)
                self.assertIn("Traceback", log)
                self.assertIn("OSError: 底层工具原始错误\n第二行详情", log)
                self.assertIn("RuntimeError: 导出失败", log)
                self.assertEqual(results, [(False, "RuntimeError: 导出失败", [])])

    def test_empty_models_locks_modes_and_shows_banner(self) -> None:
        from ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            for mid in SEPARATOR_YAML_IDS:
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
                self.assertIn("按需下载", win.header_model_pill.text())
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
            for mid in SEPARATOR_YAML_IDS:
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
                    # 分离组件已就绪，空音源目录仍应单独提示试听所需的音源。
                    self.assertFalse(win.workspace_page.empty_model_banner.isHidden())
                    self.assertIn("尚未下载 MIDI 试听音源", win.workspace_page.empty_model_banner_label.text())
                    self.assertEqual(win.workspace_page._selected_mode_id, "six_stem_direct")
                    self.assertIn("分离", win.header_model_pill.text())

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
            for mid in SEPARATOR_YAML_IDS:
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
            for mid in SEPARATOR_YAML_IDS:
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

    def test_ui_midi_direct_mode_presets_vram_and_categorized_manager(self) -> None:
        from ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            for mid in SEPARATOR_YAML_IDS:
                (mdir / MODEL_SPECS[mid].yaml_filename).write_text("training: {}\n", encoding="utf-8")

            hw = HardwareInfo(
                cuda_available=True,
                gpu_name="NVIDIA GeForce RTX 4070 Ti SUPER",
                vram_gb=16.0,
                cpu_count=16,
                recommend_autocast=True,
                recommend_low_vram=False,
                summary_text="GPU: RTX 4070 Ti SUPER (16.0 GB · Ada · BF16)",
                compute_capability=(8, 9),
                gpu_arch="Ada",
                supports_bf16=True,
                supports_fp16=True,
                recommended_precision="BF16",
                recommended_preset="max_perf",
                recommended_segment_size=0,
                recommended_muscriptor_variant="large",
                onnx_cuda_available=False,
            )
            win = MainWindow(base_dir=root, models_dir=mdir, hw_info=hw)
            win.show()
            try:
                wp = win.workspace_page
                # 默认根据 Ada 16GB 自动选择自动最强 + BF16
                self.assertEqual(wp._precision, "BF16")
                self.assertEqual(wp._perf_preset, "max_perf")
                self.assertIn("总显存 16.0 GB", wp.vram_estimate_label.text())

                # 切到省显存预设应联动分段与精细度
                wp.perf_preset_selector.set_current_value("low_vram", emit=True, animate=False)
                self.assertEqual(wp._segment_size_override, 512)
                self.assertEqual(wp._overlap, 2)
                self.assertEqual(wp._muscriptor_variant, "small")

                # 切换至转 MIDI 乐谱模式：默认「整首歌」显示保留分轨选项，底层路由摘要收在进阶抽屉中
                wp.workflow_kind_selector.set_current_value("midi_only", emit=True, animate=False)
                self.app.processEvents()
                self.assertFalse(wp.direct_midi_container.isHidden())
                self.assertTrue(wp.sep_modes_container.isHidden())
                self.assertFalse(wp.chk_direct_keep_stems.isHidden())
                self.assertIn("Transkun V2", wp.direct_sota_route_label.text())
                self.assertIn("Dettato", wp.direct_sota_route_label.text())
                self.assertIn("GAME", wp.direct_sota_route_label.text())
                self.assertIn("MuScriptor", wp.direct_sota_route_label.text())
                self.assertIn("MIDI", wp.btn_start.text())

                wp.song_method_selector.set_current_value("dettato", emit=True, animate=False)
                self.assertTrue(wp.chk_direct_keep_stems.isHidden())
                self.assertIn("尾音", wp.direct_profile_desc.text())
                self.assertFalse(wp.chk_follow_beats.isChecked())
                self.assertIn("速写", wp.direct_profile_title.text())

                # 选择钢琴时因 transkun 随包内置应显示已就绪，且隐藏整曲分轨选项
                wp.direct_target_selector.set_current_value("piano", emit=True, animate=False)
                self.app.processEvents()
                self.assertTrue(wp.chk_direct_keep_stems.isHidden())
                self.assertIn("已就绪", wp.direct_profile_status.text())
                self.assertIn("钢琴", wp.direct_profile_title.text())

                # 引擎与音源页签（TAB_MODELS=2）分类筛选、单卡多尺寸切换与精简布局检查
                win.switch_page(win.TAB_MODELS)
                self.app.processEvents()
                mp = win.model_page
                self.assertFalse(hasattr(mp, "license_banner"))
                self.assertEqual(len(mp._group_cards), 15)  # 分离 5 张 + 转 MIDI 9 张 + 专业音源 1 张
                for stage in ("dettato_evidence", "dettato_grouper"):
                    self.assertEqual(mp._group_cards[stage].active_model_id(), stage)
                mus_card = mp._group_cards["muscriptor_group"]
                self.assertEqual(mus_card.active_model_id(), "muscriptor_medium")
                mus_card.select_variant("muscriptor_large")
                self.assertEqual(mus_card.active_model_id(), "muscriptor_large")
                self.assertEqual(mus_card.spec.model_id, "muscriptor_large")

                mp.advanced_filter.set_current_value("midi", emit=True, animate=False)
                self.app.processEvents()
                self.assertTrue(mp.sep_section.isHidden())
                self.assertFalse(mp.midi_section.isHidden())
                self.assertTrue(MODEL_SPECS["sw_fixed"].license_unconfirmed)
                self.assertTrue(MODEL_SPECS["adtof_drums"].is_non_commercial)
                self.assertTrue(MODEL_SPECS["muscriptor_medium"].is_non_commercial)
            finally:
                win.close()


class MidiAndHardwareTests(unittest.TestCase):
    def test_model_selection_respects_vram_and_preset_limit(self) -> None:
        from types import SimpleNamespace

        from core.midi_pipeline import _muscriptor_batch_size
        from core.model_catalog import (
            get_best_available_game_model, get_best_available_muscriptor_model, recommend_game_model,
        )
        import torch

        def status(mid, _models_dir):
            return SimpleNamespace(spec=MODEL_SPECS[mid], is_ready=mid != "muscriptor_small")

        with (
            mock.patch("core.model_catalog.get_model_status", side_effect=status),
            mock.patch("core.model_catalog.load_preferred_variants", return_value={}) as preferences,
        ):
            self.assertEqual(get_best_available_game_model(".", vram_gb=4).spec.model_id, "game_small")
            self.assertEqual(get_best_available_game_model(".", vram_gb=6).spec.model_id, "game_medium")
            self.assertEqual(
                get_best_available_game_model(".", vram_gb=16, free_vram_gb=3.3).spec.model_id,
                "game_medium",
            )
            self.assertIsNone(get_best_available_muscriptor_model(".", preferred_variant="small"))
            preferences.return_value = {"game_group": "game_large"}
            self.assertEqual(get_best_available_game_model(".", vram_gb=4).spec.model_id, "game_large")

        self.assertEqual(_muscriptor_batch_size(8, torch.bfloat16), 8)
        self.assertEqual(_muscriptor_batch_size(4, torch.bfloat16), 2)
        self.assertEqual(_muscriptor_batch_size(4, torch.float32), 1)
        self.assertEqual(_muscriptor_batch_size(None, torch.bfloat16), 1)
        self.assertEqual(recommend_game_model(4), "game_small")

    """验证转 MIDI 乐谱模型目录、净度校验、纯 NumPy 算法、硬件探测与混血管线。"""

    def test_midi_catalog_licenses_and_validators(self) -> None:
        self.assertEqual(MODEL_ORDER, SEPARATION_MODEL_ORDER)
        self.assertEqual(set(ALL_MODEL_ORDER), set(SEPARATION_MODEL_ORDER) | set(MIDI_MODEL_ORDER))
        self.assertTrue(MODEL_SPECS["sw_fixed"].license_unconfirmed)
        self.assertTrue(MODEL_SPECS["adtof_drums"].is_non_commercial)
        for v in ("muscriptor_small", "muscriptor_medium", "muscriptor_large"):
            self.assertTrue(MODEL_SPECS[v].is_non_commercial)
            self.assertIn("CC BY-NC", MODEL_SPECS[v].license_id)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()

            # 1. Transkun V2 随包内置即开箱就绪
            self.assertTrue(get_model_status("transkun_v2", mdir).is_ready)

            # 2. safetensors 头识别与网盘导入自动补齐 config.json
            st_src = _create_fake_safetensors(root / "model.safetensors", dim=1024, payload_size=512)
            self.assertTrue(validate_safetensors_file(st_src, min_size_bytes=16)[0])
            self.assertEqual(inspect_muscriptor_safetensors_variant(st_src), "muscriptor_medium")

            patched_med = MODEL_SPECS["muscriptor_medium"].__class__(
                **{**MODEL_SPECS["muscriptor_medium"].__dict__, "min_size_bytes": 100}
            )
            with (
                mock.patch.dict("core.model_catalog.MODEL_SPECS", {"muscriptor_medium": patched_med}),
                mock.patch.dict("core.downloader.MODEL_SPECS", {"muscriptor_medium": patched_med}),
            ):
                spec, dest = import_local_model_file(st_src, mdir)
                self.assertEqual(spec.model_id, "muscriptor_medium")
                self.assertTrue((dest.parent / "config.json").is_file())
                self.assertTrue(get_model_status("muscriptor_medium", mdir).is_ready)

            # 3. GAME ZIP 原子解压（展平单层顶目录）与校验
            zip_src = _create_fake_game_zip(root / "GAME-1.0.3-small-onnx.zip")
            patched_game = MODEL_SPECS["game_small"].__class__(
                **{**MODEL_SPECS["game_small"].__dict__, "min_size_bytes": 100}
            )
            with (
                mock.patch.dict("core.model_catalog.MODEL_SPECS", {"game_small": patched_game}),
                mock.patch.dict("core.downloader.MODEL_SPECS", {"game_small": patched_game}),
                mock.patch("onnxruntime.InferenceSession", return_value=mock.MagicMock()),
            ):
                gspec, gdir = import_local_model_file(zip_src, mdir)
                self.assertEqual(gspec.model_id, "game_small")
                ok, _, _ = validate_zip_onnx_dir(gdir, gspec.required_archive_files, min_total_bytes=100)
                self.assertTrue(ok)

            # 4. 缺省目标与全曲一键 SOTA 依赖检查
            missing = get_missing_models_for_midi_targets(("piano", "drums"), mdir)
            self.assertEqual([m.model_id for m in missing], ["adtof_drums", "dettato_drums"])
            missing_auto_sota = get_missing_models_for_direct_midi("auto", mdir, skip_separation=False)
            self.assertEqual(
                {m.model_id for m in missing_auto_sota},
                {"subroformer_base", "sw_fixed", "dettato_notes", "adtof_drums", "dettato_drums", "game_medium", "muscriptor_medium"},
            )
            missing_auto_skip = get_missing_models_for_direct_midi("auto", mdir, skip_separation=True)
            self.assertEqual([m.model_id for m in missing_auto_skip], ["muscriptor_medium"])
            route_table = get_stem_sota_routing_table(mdir)
            self.assertEqual([r[0] for r in route_table], ["钢琴轨", "鼓组轨", "人声轨", "吉他/贝斯/其他"])

    def test_hardware_detection_presets_and_vram_estimation(self) -> None:
        real_hw = detect_hardware_info()
        self.assertGreaterEqual(real_hw.cpu_count, 1)

        turing_hw = HardwareInfo(
            cuda_available=True,
            gpu_name="NVIDIA GeForce RTX 2060",
            vram_gb=6.0,
            cpu_count=8,
            recommend_autocast=True,
            recommend_low_vram=True,
            summary_text="GPU: RTX 2060 (6.0 GB · Turing · FP16)",
            compute_capability=(7, 5),
            gpu_arch="Turing",
            supports_bf16=False,
            supports_fp16=True,
            recommended_precision="FP16",
            recommended_preset="low_vram",
            recommended_segment_size=512,
            recommended_muscriptor_variant="small",
        )
        p_max = resolve_preset_parameters("max_perf", turing_hw)
        self.assertEqual(p_max["precision"], "FP16")

        est_tight = estimate_peak_vram(
            turing_hw,
            workflow_kind="separate",
            mode_id="six_stem_hybrid",
            precision="FP32",
            segment_size_override=0,
            enable_midi=True,
            midi_targets=("guitar",),
            muscriptor_variant="large",
        )
        self.assertEqual(est_tight.risk_level, "exceed")

        est_ok = estimate_peak_vram(
            turing_hw,
            workflow_kind="separate",
            mode_id="six_stem_hybrid",
            precision="FP16",
            segment_size_override=512,
            enable_midi=True,
            midi_targets=("piano", "drums"),
        )
        self.assertEqual(est_ok.risk_level, "ok")

    def test_adtof_peak_picker_game_slicer_and_midi_merge(self) -> None:
        import numpy as np
        import pretty_midi
        from core.midi_pipeline import (
            ADTOF_DRUM_LABELS,
            _AudioSilenceSlicer,
            merge_midi_files,
            pick_adtof_drum_hits,
        )

        # ADTOF 峰值拾取验证（构造 200 帧，在 0.5s 和 1.2s 放入脉冲）
        acts = np.zeros((1, 200, 5), dtype=np.float32)
        acts[0, 50, 0] = 0.85  # Kick (35) @ 0.50s
        acts[0, 120, 1] = 0.78  # Snare (38) @ 1.20s
        hits = pick_adtof_drum_hits(acts, fps=100)
        self.assertAlmostEqual(hits[ADTOF_DRUM_LABELS[0]][0][0], 0.50, places=2)
        self.assertAlmostEqual(hits[ADTOF_DRUM_LABELS[1]][0][0], 1.20, places=2)

        # GAME Slicer 在静音段正确切片
        sr = 44100
        tone = 0.25 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 1.2, int(1.2 * sr), dtype=np.float32))
        sil = np.zeros(int(0.6 * sr), dtype=np.float32)
        wave = np.concatenate([tone, sil, tone])
        chunks = _AudioSilenceSlicer(sr=sr).slice(wave)
        self.assertEqual(len(chunks), 2)
        self.assertGreater(chunks[1][0], 1.1)

        # 多轨合并保留乐器名称与鼓通道标识
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pm_p = pretty_midi.PrettyMIDI()
            inst_p = pretty_midi.Instrument(program=0, is_drum=False, name="Piano")
            inst_p.notes.append(pretty_midi.Note(90, 60, 0.1, 0.5))
            pm_p.instruments.append(inst_p)
            p_path = tdir / "p.mid"
            pm_p.write(str(p_path))

            pm_d = pretty_midi.PrettyMIDI()
            inst_d = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
            inst_d.notes.append(pretty_midi.Note(100, 36, 0.0, 0.1))
            pm_d.instruments.append(inst_d)
            d_path = tdir / "d.mid"
            pm_d.write(str(d_path))

            out_merged = merge_midi_files([("piano", p_path), ("drums", d_path)], tdir / "Full.mid")
            self.assertIsNotNone(out_merged)
            merged_pm = pretty_midi.PrettyMIDI(str(out_merged))
            self.assertEqual(len(merged_pm.instruments), 2)
            self.assertFalse(merged_pm.instruments[0].is_drum)
            self.assertTrue(merged_pm.instruments[1].is_drum)

    def test_pipeline_with_midi_chaining_and_direct_midi_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            song = root / "track.wav"
            song.write_bytes(b"RIFFdemo")
            out_dir = root / "output"

            def fake_step(*, target_dir, output_format, custom_output_names, **kwargs):
                target_dir.mkdir(parents=True, exist_ok=True)
                out = {}
                for stem_base in custom_output_names.values():
                    p = target_dir / f"{stem_base}.{output_format.lower()}"
                    p.write_bytes(b"audio")
                    out[stem_base] = p
                return out

            called_roles = []

            def fake_transcribe(*, audio_path, stem_role, out_midi_path, **kwargs):
                import pretty_midi

                called_roles.append(stem_role)
                pm = pretty_midi.PrettyMIDI()
                inst = pretty_midi.Instrument(program=0, is_drum=(stem_role == "drums"), name=stem_role)
                inst.notes.append(pretty_midi.Note(80, 60 if stem_role != "drums" else 36, 0.1, 0.4))
                pm.instruments.append(inst)
                out_midi_path.parent.mkdir(parents=True, exist_ok=True)
                pm.write(str(out_midi_path))
                return Path(out_midi_path)

            runner = SeparationRunner(root, mdir)
            cfg = SeparationConfig(
                mode_id="six_stem_hybrid",
                input_files=(song,),
                output_dir=out_dir,
                enable_midi=True,
                midi_targets=("vocals", "piano", "drums"),
                midi_merge_score=True,
            )
            with (
                mock.patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
                mock.patch("core.pipeline.transcribe_stem_to_midi", side_effect=fake_transcribe),
            ):
                results = runner.run_batch(cfg, log_cb=lambda _m: None)

            self.assertEqual(set(called_roles), {"vocals", "piano", "drums"})
            mids = [p.name for p in results[0].generated_files if p.suffix == ".mid"]
            self.assertIn("track_(Full_Score).mid", mids)
            self.assertEqual(len(mids), 4)

            # 测试直转单轨（钢琴 -> Transkun V2）
            called_roles.clear()
            direct_cfg = DirectMidiConfig(
                target_profile="piano",
                input_files=(song,),
                output_dir=out_dir,
            )
            with (
                mock.patch("core.pipeline.get_missing_models_for_direct_midi", return_value=[]),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch("core.pipeline.transcribe_stem_to_midi", side_effect=fake_transcribe),
            ):
                d_res = runner.run_direct_midi_batch(direct_cfg, log_cb=lambda _m: None)
            self.assertEqual(called_roles, ["piano"])
            self.assertEqual(d_res[0].generated_files[0].name, "track_(piano).mid")

            # 测试「全曲一键 SOTA」默认自动先分离（Leap Xe + SW-Fixed），再将 6 轨分派给各自最佳 SOTA 并合成总谱
            called_roles.clear()
            sep_models_called = []

            def fake_sep_for_auto(*, model_id, target_dir, output_format, custom_output_names, **kwargs):
                sep_models_called.append(model_id)
                return fake_step(
                    target_dir=target_dir,
                    output_format=output_format,
                    custom_output_names=custom_output_names,
                )

            auto_cfg = DirectMidiConfig(
                target_profile="auto",
                input_files=(song,),
                output_dir=out_dir / "auto_sota",
                skip_separation=False,
                keep_separated_stems=False,
            )
            with (
                mock.patch("core.pipeline.get_missing_models_for_direct_midi", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_sep_for_auto),
                mock.patch("core.pipeline.transcribe_stem_to_midi", side_effect=fake_transcribe),
            ):
                auto_res = runner.run_direct_midi_batch(auto_cfg, log_cb=lambda _m: None)

            self.assertEqual(sep_models_called, ["subroformer_base", "sw_fixed"])
            self.assertEqual(set(called_roles), {"vocals", "piano", "drums", "guitar", "bass", "other"})
            auto_names = {p.name for p in auto_res[0].generated_files}
            self.assertIn("track_(Full_Score_SOTA).mid", auto_names)
            self.assertIn("track_(Piano_Transkun).mid", auto_names)
            self.assertIn("track_(Drums_ADTOF).mid", auto_names)
            self.assertIn("track_(Vocals_GAME).mid", auto_names)
            self.assertFalse((out_dir / "auto_sota" / "track" / "_tmp_sep").exists())

            # 测试手动勾选跳过分轨时才直接走通用大模型兜底
            called_roles.clear()
            sep_models_called.clear()
            skip_cfg = DirectMidiConfig(
                target_profile="auto",
                input_files=(song,),
                output_dir=out_dir / "auto_skip",
                skip_separation=True,
            )
            with (
                mock.patch("core.pipeline.get_missing_models_for_direct_midi", return_value=[]),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch("core.pipeline.transcribe_stem_to_midi", side_effect=fake_transcribe),
            ):
                runner.run_direct_midi_batch(skip_cfg, log_cb=lambda _m: None)
            self.assertEqual(sep_models_called, [])
            self.assertEqual(called_roles, ["auto"])

    def test_muscriptor_bf16_and_offline_beat_this_guard(self) -> None:
        import torch
        from core.midi_pipeline import _local_beat_this_guard, _resolve_muscriptor_dtype

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "models"
            mdir.mkdir()
            # 未安装 beat_this 时，guard 应秒退抛出 BeatDetectionError 而不是联网下载
            import beat_this.inference as bt_inf
            from muscriptor.utils.beats import BeatDetectionError

            with _local_beat_this_guard(mdir):
                with self.assertRaises(BeatDetectionError):
                    bt_inf.load_checkpoint("final0", "cpu")

        self.assertEqual(_resolve_muscriptor_dtype("FP32", "cpu"), torch.float32)

    def test_canonical_exporter_smf1_and_legacy_bar_offset_sync(self) -> None:
        import warnings
        import mido
        import pretty_midi
        from core.midi import (
            CanonicalNote,
            CanonicalTrack,
            MasterTempoGrid,
            export_canonical_tracks_to_midi,
            merge_midi_files,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            grid = MasterTempoGrid(bpm=90.0, beats_per_bar=4, steady=True, source="beat_this_steady")
            piano_tr = CanonicalTrack(
                name="Piano (Transkun V2)",
                program=0,
                notes=[CanonicalNote(pitch=60, start=1.0, end=1.5, velocity=86)],
                has_native_velocity=True,
                role="piano",
            )
            p_path = export_canonical_tracks_to_midi([piano_tr], tdir / "piano.mid", tempo_grid=grid)

            # 1. 严格 SMF Type-1 校验：set_tempo 仅出现在 Track 0，pretty_midi 读取零告警
            mf = mido.MidiFile(str(p_path))
            self.assertEqual(mf.type, 1)
            self.assertTrue(any(m.type == "set_tempo" for m in mf.tracks[0]))
            for tr in mf.tracks[1:]:
                self.assertFalse(any(m.type == "set_tempo" for m in tr))
                self.assertFalse(any(m.type == "time_signature" for m in tr))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pm = pretty_midi.PrettyMIDI(str(p_path))
            runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warns, [])
            self.assertAlmostEqual(pm.instruments[0].notes[0].start, 1.0, delta=0.005)

            # 2. 构造带旧版 muscriptor:bar_offset=0.5640 偏移的吉他轨，验证合并后完全回正同步
            legacy_mid = mido.MidiFile(type=1, ticks_per_beat=480)
            t0 = mido.MidiTrack()
            t0.append(mido.MetaMessage("marker", text="muscriptor:bar_offset=0.5640", time=0))
            t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90.0), time=0))
            t0.append(mido.MetaMessage("end_of_track", time=0))
            t1 = mido.MidiTrack()
            t1.append(mido.MetaMessage("track_name", name="acoustic guitar", time=0))
            t1.append(mido.Message("program_change", program=25, channel=0, time=0))
            # 音频 1.000s + bar_offset 0.564s = 1.564s -> 在 90 BPM 下为 2.346 拍 = 1126 ticks
            tick_on = int(round(1.564 * (90.0 / 60.0) * 480))
            tick_off = int(round(2.064 * (90.0 / 60.0) * 480))
            t1.append(mido.Message("note_on", note=64, velocity=100, channel=0, time=tick_on))
            t1.append(mido.Message("note_off", note=64, velocity=0, channel=0, time=tick_off - tick_on))
            t1.append(mido.MetaMessage("end_of_track", time=0))
            legacy_mid.tracks.extend([t0, t1])
            g_path = tdir / "guitar_legacy.mid"
            legacy_mid.save(str(g_path))

            merged_path = merge_midi_files([("piano", p_path), ("guitar", g_path)], tdir / "full.mid", tempo_grid=grid)
            self.assertIsNotNone(merged_path)
            pm_full = pretty_midi.PrettyMIDI(str(merged_path))
            self.assertEqual(len(pm_full.instruments), 2)
            # 合并后钢琴与吉他应在 t=1.000s 精确对齐（误差 <5ms），且继承 90 BPM
            self.assertAlmostEqual(pm_full.instruments[0].notes[0].start, 1.0, delta=0.005)
            self.assertAlmostEqual(pm_full.instruments[1].notes[0].start, 1.0, delta=0.005)
            self.assertAlmostEqual(float(pm_full.get_tempo_changes()[1][0]), 90.0, delta=0.1)

    def test_piano_pedal_baking_re_onset_and_audio_silence_guard(self) -> None:
        import numpy as np
        from core.midi import (
            PIANO_PEDAL_BAKE,
            PIANO_PEDAL_PRESERVE,
            CanonicalCC,
            CanonicalNote,
            CanonicalTrack,
            apply_piano_pedal_policy,
        )

        # 两个同音 C4 (0.1->0.25s, 0.8->0.95s) + 一个 E4 (0.1->0.25s)，踏板 0.08->2.20s 踩下
        tr = CanonicalTrack(
            name="Piano",
            program=0,
            notes=[
                CanonicalNote(pitch=60, start=0.10, end=0.25, velocity=80),
                CanonicalNote(pitch=64, start=0.10, end=0.25, velocity=78),
                CanonicalNote(pitch=60, start=0.80, end=0.95, velocity=85),
            ],
            control_changes=[
                CanonicalCC(number=64, value=127, time=0.08),
                CanonicalCC(number=64, value=0, time=2.20),
            ],
            has_native_velocity=True,
            role="piano",
        )

        # 1. preserve_cc64 保留原始 KeyOff 与 CC64
        preserved = apply_piano_pedal_policy(tr, mode=PIANO_PEDAL_PRESERVE)
        self.assertEqual(len(preserved.control_changes), 2)
        self.assertAlmostEqual(preserved.notes[0].end, 0.25, delta=0.01)

        # 2. bake 融合踏板：第一个 C4 必须在 0.80s 同音再击前截断；E4 延展至踏板松开（但遇音频纯静音提前截断）
        sr = 16000
        wave = np.zeros(int(3.0 * sr), dtype=np.float32)
        t = np.arange(int(1.4 * sr), dtype=np.float32) / sr
        wave[: len(t)] = 0.35 * np.sin(2.0 * np.pi * 329.63 * t)
        baked = apply_piano_pedal_policy(tr, mode=PIANO_PEDAL_BAKE, waveform=wave, sr=sr)
        self.assertEqual(baked.control_changes, [])
        c4_notes = sorted([n for n in baked.notes if n.pitch == 60], key=lambda n: n.start)
        e4_note = [n for n in baked.notes if n.pitch == 64][0]
        self.assertLess(c4_notes[0].end, c4_notes[1].start)
        self.assertGreater(c4_notes[0].end, 0.75)
        # 音频在 1.4s 后完全静音，因此 E4 应在 ~1.4-1.6s 附近被静音护栏截断，而不是拖到 2.2s
        self.assertGreater(e4_note.end, 1.25)
        self.assertLess(e4_note.end, 1.80)

    def test_master_tempo_ransac_slip_and_octave_jump_immunity(self) -> None:
        import numpy as np
        from core.midi import TEMPO_MODE_DYNAMIC, TEMPO_MODE_STEADY, estimate_master_tempo_from_beats

        # 1. 恒速 90.0 BPM，但在中段注入 15% 的 -166.7ms 切分跳拍（还原《若能化作彗星》故障场景）
        beats_90 = np.arange(200, dtype=float) * (60.0 / 90.0) + 0.10
        beats_90[60:80] -= 0.1667
        beats_90[140:150] -= 0.160
        g1 = estimate_master_tempo_from_beats(beats_90, tempo_mode=TEMPO_MODE_STEADY)
        self.assertTrue(g1.steady)
        self.assertAlmostEqual(g1.bpm, 90.0, delta=0.1)
        self.assertEqual(len(g1.tempo_changes), 1)

        # 2. 半拍 40 BPM + 2/4 下拍 -> 应自动折叠为 80 BPM + 4/4
        beats_40 = np.arange(80, dtype=float) * 1.5 + 0.2
        downs_40 = beats_40[::2]
        g2 = estimate_master_tempo_from_beats(beats_40, downs_40)
        self.assertAlmostEqual(g2.bpm, 80.0, delta=0.1)
        self.assertEqual(g2.beats_per_bar, 4)

        # 3. 前 5/6 段 60 BPM、尾段倍频跳变到 120 BPM（还原《一番の寶物》场景）-> 不得产生翻倍变速
        part1 = np.arange(100, dtype=float) * 1.0
        part2 = part1[-1] + np.arange(1, 40, dtype=float) * 0.5
        g3 = estimate_master_tempo_from_beats(np.concatenate([part1, part2]))
        self.assertTrue(g3.steady)
        self.assertAlmostEqual(g3.bpm, 60.0, delta=1.5)

        # 4. 真实大范围渐快（80 -> 112 BPM）在显式 dynamic 模式下应生成平滑单调变速表
        bpms = np.linspace(80.0, 112.0, 64)
        beats_acc = np.concatenate([[0.0], np.cumsum(60.0 / bpms)])
        g4 = estimate_master_tempo_from_beats(beats_acc, tempo_mode=TEMPO_MODE_DYNAMIC)
        self.assertFalse(g4.steady)
        self.assertGreaterEqual(len(g4.tempo_changes), 3)
        self.assertLess(g4.tempo_changes[0][1], g4.tempo_changes[-1][1])

    def test_harmonic_velocity_recovery_and_onset_refinement(self) -> None:
        import numpy as np
        from core.midi import (
            CanonicalNote,
            CanonicalTrack,
            estimate_harmonic_velocities,
            refine_onsets_to_audio,
        )

        sr = 16000
        dur = 2.5
        n_samp = int(dur * sr)
        wave = np.zeros(n_samp, dtype=np.float32)

        def add_tone(t_start: float, length: float, freq: float, amp: float) -> None:
            i0 = int(round(t_start * sr))
            i1 = min(n_samp, int(round((t_start + length) * sr)))
            tt = np.arange(i1 - i0, dtype=np.float32) / sr
            env = np.exp(-tt * 3.0) * np.minimum(1.0, tt / 0.004)
            sig = amp * env * (np.sin(2 * np.pi * freq * tt) + 0.4 * np.sin(4 * np.pi * freq * tt))
            wave[i0:i1] += sig.astype(np.float32)

        # t=0.500s：高音 A4 强奏 (amp=0.55) + 低音 C3 弱奏 (amp=0.10)；t=1.300s：整体轻奏 (amp=0.08)
        add_tone(0.500, 0.6, 440.0, 0.55)
        add_tone(0.500, 0.6, 130.81, 0.10)
        add_tone(1.300, 0.6, 440.0, 0.08)

        # 模拟 MuScriptor 粗帧误差（+15ms 滞后）与恒定 velocity=100
        tr = CanonicalTrack(
            name="acoustic piano",
            program=0,
            notes=[
                CanonicalNote(pitch=69, start=0.515, end=1.05, velocity=100),
                CanonicalNote(pitch=48, start=0.515, end=1.05, velocity=100),
                CanonicalNote(pitch=69, start=1.315, end=1.85, velocity=100),
            ],
            has_native_velocity=False,
            source_engine="muscriptor",
            role="piano",
        )
        refined = refine_onsets_to_audio(tr, wave, sr)
        # 同步和弦应被一起拉回到真实瞬态 t=0.500s（误差 <8ms），且和弦两音保持同步
        self.assertAlmostEqual(refined.notes[0].start, 0.500, delta=0.008)
        self.assertAlmostEqual(refined.notes[1].start, 0.500, delta=0.008)
        self.assertAlmostEqual(refined.notes[0].start, refined.notes[1].start, delta=0.001)

        with_vel = estimate_harmonic_velocities(refined, wave, sr)
        n_loud_hi = [n for n in with_vel.notes if n.pitch == 69 and n.start < 0.8][0]
        n_soft_lo = [n for n in with_vel.notes if n.pitch == 48][0]
        n_quiet_hi = [n for n in with_vel.notes if n.pitch == 69 and n.start > 1.0][0]
        self.assertGreater(n_loud_hi.velocity, n_soft_lo.velocity + 12)
        self.assertGreater(n_loud_hi.velocity, n_quiet_hi.velocity + 20)

    def test_syncopated_pedal_recatch_and_acoustic_offset_repair(self) -> None:
        import numpy as np
        from core.midi import (
            PIANO_PEDAL_BAKE,
            CanonicalCC,
            CanonicalNote,
            CanonicalTrack,
            apply_piano_pedal_policy,
            repair_premature_offsets_from_audio,
        )

        sr = 16000
        n_samp = int(3.0 * sr)
        wave = np.zeros(n_samp, dtype=np.float32)

        def add_note_audio(t_start: float, length: float, pitch: int, amp: float = 0.35) -> None:
            freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            i0 = int(round(t_start * sr))
            i1 = min(n_samp, int(round((t_start + length) * sr)))
            tt = np.arange(i1 - i0, dtype=np.float32) / sr
            # 模拟自然衰减 + 末尾 25ms 制音器迅速衰减断崖
            env = np.exp(-tt * 1.2)
            fade = np.minimum(1.0, np.maximum(0.0, (length - tt) / 0.025))
            sig = amp * env * fade * (np.sin(2 * np.pi * freq * tt) + 0.5 * np.sin(4 * np.pi * freq * tt))
            wave[i0:i1] += sig.astype(np.float32)

        # 场景 1 (t=0.20s)：柱式和弦 C4(60)+E4(64) 真实发声持续 0.90s，踏板在 0.35s 才完成换踩重压；
        # 模型却在 0.29s (dur=0.09s) 提前截断了 C4 -> 音后踏板回捕必须把 C4 顺延到踏板抬起 1.10s！
        add_note_audio(0.20, 0.90, 60)
        add_note_audio(0.20, 0.90, 64)

        # 场景 2 (t=1.50s)：真实跳音 G4(67) 只发声 0.11s 即被制音器猛刹，随后 1.72s 才踩踏板；
        # 音频验证必须识别出跳音已断音，绝不可错误延展！
        add_note_audio(1.50, 0.11, 67)

        # 场景 3 (t=2.00s)：无踏板柱式和弦 A3(57)+C4(60) 真实持续 0.55s，但 A3 被误截成 0.05s；
        # repair_premature_offsets_from_audio 必须沿真实音频衰减修补回 ~0.55s！
        add_note_audio(2.00, 0.55, 57)
        add_note_audio(2.00, 0.55, 60)

        tr = CanonicalTrack(
            name="Piano",
            program=0,
            notes=[
                CanonicalNote(pitch=60, start=0.20, end=0.29, velocity=82),
                CanonicalNote(pitch=64, start=0.20, end=0.50, velocity=80),
                CanonicalNote(pitch=67, start=1.50, end=1.61, velocity=85),
                CanonicalNote(pitch=57, start=2.00, end=2.05, velocity=78),
                CanonicalNote(pitch=60, start=2.00, end=2.55, velocity=82),
            ],
            control_changes=[
                CanonicalCC(number=64, value=127, time=0.35),
                CanonicalCC(number=64, value=0, time=1.10),
                CanonicalCC(number=64, value=127, time=1.72),
                CanonicalCC(number=64, value=0, time=1.95),
            ],
            has_native_velocity=True,
            role="piano",
        )

        baked = apply_piano_pedal_policy(tr, mode=PIANO_PEDAL_BAKE, waveform=wave, sr=sr)
        repaired = repair_premature_offsets_from_audio(baked, wave, sr)

        c4_sync = [n for n in repaired.notes if n.pitch == 60 and n.start < 0.5][0]
        g4_stacc = [n for n in repaired.notes if n.pitch == 67][0]
        a3_chop = [n for n in repaired.notes if n.pitch == 57][0]

        # 1. 音后踏板回捕成功：C4 从 0.09s 恢复至 ~0.90s
        self.assertGreater(c4_sync.end - c4_sync.start, 0.75)
        # 2. 真实跳音被完整保护：G4 保持 < 0.16s
        self.assertLess(g4_stacc.end - g4_stacc.start, 0.16)
        # 3. 无踏板和弦内 50ms 异常短音 A3 被音频衰减修补至 > 0.45s
        self.assertGreater(a3_chop.end - a3_chop.start, 0.45)

    def test_piano_accent_respects_inner_voices_and_chord_power(self) -> None:
        import numpy as np
        from core.midi.postprocess import _restore_piano_accent

        # 最高音比另两键早几毫秒，不能把排序最后的键当成最高音。
        pitches = [76, 52, 60]
        native = np.array([95., 72., 80.])
        current = np.array([76, 70, 80])
        restored = _restore_piano_accent(pitches, native, current, 30)
        self.assertGreater(restored[0], restored[2])
        self.assertGreater(restored[2], restored[1])
        self.assertAlmostEqual(restored[1] / restored[2], 70 / 80, delta=.02)
        power = np.sum(restored.astype(float) ** 4) / np.sum(current.astype(float) ** 4)
        self.assertLess(abs(10 * np.log10(power)), .15)
        np.testing.assert_array_equal(current, [76, 70, 80])
        for source, output in [
            ([78, 72, 80], current),  # 内声部本来就更强。
            ([84, 72, 80], current),  # 原始差距不足。
            (native, np.array([81, 70, 80])),  # 校准后仍然突出。
        ]:
            np.testing.assert_array_equal(
                _restore_piano_accent(pitches, np.array(source), output, 30), output
            )

    def test_v4_pareto_pedal_anti_mud_dead_tail_and_dual_scale_velocity(self) -> None:
        import numpy as np
        from core.midi import (
            PIANO_PEDAL_BAKE,
            CanonicalCC,
            CanonicalNote,
            CanonicalTrack,
            apply_piano_pedal_policy,
            calibrate_piano_velocities_from_audio,
            repair_premature_offsets_from_audio,
        )

        sr = 16000
        n_samp = int(4.2 * sr)
        wave = np.zeros(n_samp, dtype=np.float32)

        def add_tone(t_start: float, length: float, pitch: int, amp: float = 0.35) -> None:
            freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            i0 = int(round(t_start * sr))
            i1 = min(n_samp, int(round((t_start + length) * sr)))
            tt = np.arange(i1 - i0, dtype=np.float32) / sr
            env = np.exp(-tt * 1.3) * np.minimum(1.0, np.maximum(0.0, (length - tt) / 0.02))
            sig = amp * env * (np.sin(2 * np.pi * freq * tt) + 0.55 * np.sin(4 * np.pi * freq * tt))
            wave[i0:i1] += sig.astype(np.float32)

        # 场景 1：低音临界频带 (Low-Interval Limit) — F#2(42) 在 0.10s 发声、手指 0.55s 松开，
        # 0.65s 换小三度低音 A2(45)；踏板误连至 1.80s -> 必须在换根处干净收口防低频粗糙度
        add_tone(0.10, 0.55, 42, amp=0.35)
        add_tone(0.65, 0.90, 45, amp=0.35)
        # 场景 2：小二度半音碰撞 — C#5(73) 在 0.10s 发声、手指 0.40s 松开，0.50s 走到 C5(72)
        add_tone(0.10, 0.35, 73, amp=0.35)
        add_tone(0.50, 0.90, 72, amp=0.35)
        # 场景 3：防抖持续死尾 — G4(67) 在 0.10s 发声且仅持续 0.55s 即完全衰减，但踏板误延至 1.80s
        add_tone(0.10, 0.55, 67, amp=0.35)

        tr = CanonicalTrack(
            name="Piano",
            program=0,
            notes=[
                CanonicalNote(pitch=42, start=0.10, end=0.55, velocity=78),
                CanonicalNote(pitch=45, start=0.65, end=1.20, velocity=80),
                CanonicalNote(pitch=73, start=0.10, end=0.40, velocity=84),
                CanonicalNote(pitch=72, start=0.50, end=1.20, velocity=86),
                CanonicalNote(pitch=67, start=0.10, end=0.45, velocity=82),
            ],
            control_changes=[
                CanonicalCC(number=64, value=127, time=0.08),
                CanonicalCC(number=64, value=0, time=1.80),
            ],
            has_native_velocity=True,
            role="piano",
        )
        baked = apply_piano_pedal_policy(tr, mode=PIANO_PEDAL_BAKE, waveform=wave, sr=sr)
        n42 = [n for n in baked.notes if n.pitch == 42][0]
        n73 = [n for n in baked.notes if n.pitch == 73][0]
        n67 = [n for n in baked.notes if n.pitch == 67][0]
        self.assertLess(n42.end, 0.75)
        self.assertLess(n73.end, 0.60)
        self.assertLess(n67.end, 0.95)

        # 场景 4：早期经过音保护 — 0.10s 踏板和弦 E4(64) (raw_end=0.18s) 若在 0.20s 遇到短暂半音 F4(65)，
        # 收口不得把 E4 截成 <0.20s 残缺短音，应保持完整踏板时值
        add_tone(0.10, 0.90, 64, amp=0.35)
        add_tone(0.20, 0.12, 65, amp=0.25)
        tr_early = CanonicalTrack(
            name="Piano",
            program=0,
            notes=[
                CanonicalNote(pitch=64, start=0.10, end=0.18, velocity=80),
                CanonicalNote(pitch=65, start=0.20, end=0.32, velocity=74),
            ],
            control_changes=[
                CanonicalCC(number=64, value=127, time=0.08),
                CanonicalCC(number=64, value=0, time=1.05),
            ],
            has_native_velocity=True,
            role="piano",
        )
        baked_early = apply_piano_pedal_policy(tr_early, mode=PIANO_PEDAL_BAKE, waveform=wave, sr=sr)
        e4_early = [n for n in baked_early.notes if n.pitch == 64][0]
        self.assertGreaterEqual(e4_early.end - e4_early.start, 0.50)

        # 场景 5：欠延修复同步遵守不协和上限 — 2.00s 的 B4(71) 持续 0.22s，2.26s 出现半音 C5(72)，
        # 即使 B4 音频仍在响，repair 也不应把 B4 拖过 2.35s 制造半音串扰
        add_tone(2.00, 0.65, 71, amp=0.35)
        add_tone(2.26, 0.60, 72, amp=0.35)
        tr_rep = CanonicalTrack(
            name="Piano",
            program=0,
            notes=[
                CanonicalNote(pitch=71, start=2.00, end=2.22, velocity=80),
                CanonicalNote(pitch=72, start=2.26, end=2.85, velocity=82),
            ],
            has_native_velocity=True,
            role="piano",
        )
        repaired = repair_premature_offsets_from_audio(tr_rep, wave, sr)
        b4_rep = [n for n in repaired.notes if n.pitch == 71][0]
        self.assertLessEqual(b4_rep.end, 2.32)

        # 场景 6：双尺度声学-神经力度校准 — 模拟神经模型局部增益不变（弱段与强段都猜成 76），
        # 但音频在 3.00s 为 pp 弱奏(amp=0.06)，在 3.55s 为 ff 强奏和弦(顶音 C5 更亮 amp=0.55, 内声部 E4 amp=0.32)
        add_tone(3.00, 0.40, 60, amp=0.06)
        add_tone(3.55, 0.45, 64, amp=0.32)
        add_tone(3.55, 0.45, 72, amp=0.55)
        tr_vel = CanonicalTrack(
            name="Piano",
            program=0,
            notes=[
                CanonicalNote(pitch=60, start=3.00, end=3.40, velocity=76),
                CanonicalNote(pitch=64, start=3.55, end=4.00, velocity=72),
                CanonicalNote(pitch=72, start=3.55, end=4.00, velocity=82),
            ],
            has_native_velocity=True,
            role="piano",
        )
        cal = calibrate_piano_velocities_from_audio(tr_vel, wave, sr)
        v_pp = [n for n in cal.notes if n.pitch == 60][0].velocity
        v_ff_inner = [n for n in cal.notes if n.pitch == 64][0].velocity
        v_ff_top = [n for n in cal.notes if n.pitch == 72][0].velocity
        # 跨乐段宏观动态显著拉开，且同和弦内顶声部旋律仍高于内声部
        self.assertGreater(v_ff_top - v_pp, 24)
        self.assertGreater(v_ff_top, v_ff_inner + 4)

        # 场景 7：复音并发补偿 — 同一单弦触键幅值(amp=0.28)下，稀疏低音单音不应因和弦总 RMS 更高而被压成极弱音
        wave_poly = np.zeros(int(2.0 * sr), dtype=np.float32)

        def add_poly(t_s: float, p: int, amp: float = 0.28) -> None:
            freq = 440.0 * (2.0 ** ((p - 69) / 12.0))
            i0 = int(round(t_s * sr))
            i1 = min(len(wave_poly), int(round((t_s + 0.5) * sr)))
            tt = np.arange(i1 - i0, dtype=np.float32) / sr
            env = np.exp(-tt * 1.4)
            wave_poly[i0:i1] += (amp * env * (np.sin(2 * np.pi * freq * tt) + 0.5 * np.sin(4 * np.pi * freq * tt))).astype(np.float32)

        add_poly(0.20, 45, 0.28)  # 稀疏单音 A2
        for cp in (48, 55, 64, 72):
            add_poly(1.00, cp, 0.28)  # 同等单弦力度的 4 音大柱式和弦
        tr_poly = CanonicalTrack(
            name="Piano",
            program=0,
            notes=[
                CanonicalNote(pitch=45, start=0.20, end=0.70, velocity=74),
                CanonicalNote(pitch=48, start=1.00, end=1.50, velocity=74),
                CanonicalNote(pitch=55, start=1.00, end=1.50, velocity=74),
                CanonicalNote(pitch=64, start=1.00, end=1.50, velocity=74),
                CanonicalNote(pitch=72, start=1.00, end=1.50, velocity=74),
            ],
            has_native_velocity=True,
            role="piano",
        )
        cal_poly = calibrate_piano_velocities_from_audio(tr_poly, wave_poly, sr)
        v_solo_bass = [n for n in cal_poly.notes if n.pitch == 45][0].velocity
        v_chord_avg = float(np.mean([n.velocity for n in cal_poly.notes if n.start > 0.8]))
        # 复音能量补偿后，同等单弦力度的稀疏单音与 4 音和弦均值差应收敛在 12 以内且单音保持 >= 58
        self.assertGreaterEqual(v_solo_bass, 58)
        self.assertLess(abs(v_chord_avg - v_solo_bass), 12.0)


class MidiEditorAndSoundFontTests(unittest.TestCase):
    """验证跨平台 SoundFont 音源目录、MIDI 读写往返、COOP/COEP 本地桥接服务与校谱页集成。"""

    @staticmethod
    def _create_fake_sf(path: Path, payload_size: int = 8192) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = b"sfbk" + (b"\x00" * payload_size)
        header = b"RIFF" + struct.pack("<I", len(body)) + body
        path.write_bytes(header)
        return path

    def test_soundfont_validation_discovery_and_custom_import(self) -> None:
        from core.downloader import import_custom_soundfont_file
        from core.model_catalog import (
            SOUNDFONT_MODEL_ORDER,
            discover_soundfonts,
            validate_soundfont_file,
        )

        self.assertEqual(
            SOUNDFONT_MODEL_ORDER,
            ("musescore_general_sf3", "sgm_yamaha_grand_sf2", "orpheus_hd_sf2"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()

            bad_sf = root / "broken.sf3"
            bad_sf.write_bytes(b"NOT_A_RIFF" * 1024)
            ok_bad, _ = validate_soundfont_file(bad_sf, min_size_bytes=128)
            self.assertFalse(ok_bad)

            good_sf = self._create_fake_sf(root / "MyCustomPiano.sf2", payload_size=8192)
            ok_good, _ = validate_soundfont_file(good_sf, min_size_bytes=1024)
            self.assertTrue(ok_good)

            dest = import_custom_soundfont_file(good_sf, mdir)
            self.assertEqual(dest.parent, mdir / "soundfonts")
            self.assertTrue(dest.is_file())

            # 也放入一个内置首选名 MuseScore_General.sf3，应排在自定义音源之前
            self._create_fake_sf(mdir / "soundfonts" / "MuseScore_General.sf3", payload_size=8192)
            found = discover_soundfonts(mdir)
            self.assertEqual(len(found), 2)
            self.assertEqual(found[0]["id"], "musescore_general_sf3")
            self.assertEqual(found[1]["filename"], "MyCustomPiano.sf2")

            # 验证「刷新装载」：直接把未改名音源放到 models/ 根目录应自动归位到 models/soundfonts/
            from core.downloader import rescan_and_mount_local_assets

            self._create_fake_sf(mdir / "UserDroppedBank.sf2", payload_size=8192)
            mounted, errs = rescan_and_mount_local_assets(mdir)
            self.assertFalse(errs)
            self.assertTrue(any("UserDroppedBank.sf2" in m for m in mounted))
            self.assertTrue((mdir / "soundfonts" / "UserDroppedBank.sf2").is_file())
            self.assertFalse((mdir / "UserDroppedBank.sf2").exists())

    def test_midi_document_roundtrip_and_reference_audio_matching(self) -> None:
        from core.midi.exporter import export_canonical_tracks_to_midi
        from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid
        from core.midi_editor_service import (
            find_matching_reference_audio,
            load_midi_document,
            save_midi_document,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            midi_dir = root / "song_a" / "midi"
            midi_dir.mkdir(parents=True)
            ref_wav = root / "song_a" / "demo_(Piano).wav"
            ref_wav.write_bytes(b"RIFF" + b"\x00" * 64)
            mid_path = midi_dir / "demo_(Piano)_midi.mid"

            tracks = [
                CanonicalTrack(
                    name="Piano",
                    program=0,
                    is_drum=False,
                    notes=[
                        CanonicalNote(pitch=60, start=0.0, end=0.5, velocity=88),
                        CanonicalNote(pitch=64, start=0.5, end=1.2, velocity=96),
                    ],
                    control_changes=[
                        CanonicalCC(number=64, value=127, time=0.0),
                        CanonicalCC(number=64, value=0, time=1.1),
                    ],
                ),
                CanonicalTrack(
                    name="Drums",
                    program=0,
                    is_drum=True,
                    notes=[CanonicalNote(pitch=36, start=0.0, end=0.1, velocity=110)],
                ),
            ]
            grid = MasterTempoGrid(bpm=128.0, beats_per_bar=4, steady=True, tempo_changes=((0.0, 128.0),))
            export_canonical_tracks_to_midi(tracks, mid_path, tempo_grid=grid)

            # 验证智能匹配上级目录同名分轨音频
            matched = find_matching_reference_audio(mid_path)
            self.assertEqual(matched, ref_wav)

            # 验证 MIDI -> JSON -> 编辑 -> 保存 -> 重读无损往返
            doc = load_midi_document(mid_path)
            self.assertAlmostEqual(doc["tempo_grid"]["bpm"], 128.0, delta=0.2)
            self.assertEqual(len(doc["tracks"]), 2)
            self.assertFalse(doc["tracks"][0]["is_drum"])
            self.assertTrue(doc["tracks"][1]["is_drum"])
            self.assertEqual(len(doc["tracks"][0]["control_changes"]), 2)

            # 模拟前端新增一个音符并修改 BPM 后原子保存
            doc["tracks"][0]["notes"].append({"id": 999, "pitch": 67, "start": 1.25, "end": 1.8, "velocity": 102})
            doc["tempo_grid"]["bpm"] = 132.0
            doc["tempo_grid"]["tempo_changes"] = [[0.0, 132.0]]
            out_mid = root / "edited.mid"
            save_midi_document(doc, out_mid)

            reloaded = load_midi_document(out_mid)
            self.assertAlmostEqual(reloaded["tempo_grid"]["bpm"], 132.0, delta=0.2)
            self.assertEqual(len(reloaded["tracks"][0]["notes"]), 3)
            self.assertEqual(reloaded["tracks"][0]["notes"][-1]["pitch"], 67)
            self.assertEqual(len(reloaded["tracks"][1]["notes"]), 1)

    def test_http_bridge_server_headers_range_security_and_save(self) -> None:
        import requests
        from core.midi.exporter import export_canonical_tracks_to_midi
        from core.midi.schema import CanonicalNote, CanonicalTrack
        from core.midi_editor_service import MidiEditorHttpServer, MidiEditorSessionState

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            self._create_fake_sf(mdir / "soundfonts" / "MuseScore_General.sf3", payload_size=8192)
            mid_path = root / "sample.mid"
            export_canonical_tracks_to_midi(
                [CanonicalTrack(name="Piano", program=0, notes=[CanonicalNote(pitch=60, start=0.2, end=0.8, velocity=90)])],
                mid_path,
            )
            wav_path = root / "sample.wav"
            wav_path.write_bytes(b"RIFF" + bytes(range(64)))

            web_root = ROOT_DIR / "ui" / "midi_editor_web"
            state = MidiEditorSessionState(models_dir=mdir, web_root=web_root)
            state.open_midi(mid_path)
            srv = MidiEditorHttpServer(state)
            srv.start()
            try:
                base = srv.base_url
                tok = state.token

                # 1. 首页与离线 SpessaSynth 资源必须返回 200 且附带 COOP/COEP 安全头
                r_home = requests.get(f"{base}/", timeout=5)
                self.assertEqual(r_home.status_code, 200)
                self.assertEqual(r_home.headers.get("Cross-Origin-Opener-Policy"), "same-origin")
                self.assertEqual(r_home.headers.get("Cross-Origin-Embedder-Policy"), "require-corp")

                r_vendor = requests.head(f"{base}/vendor/spessasynth_bundle.js", timeout=5)
                self.assertEqual(r_vendor.status_code, 200)
                r_proc = requests.head(f"{base}/vendor/spessasynth_processor.min.js", timeout=5)
                self.assertEqual(r_proc.status_code, 200)

                # 2. API 鉴权校验
                r_unauth = requests.get(f"{base}/api/bootstrap?token=wrong", timeout=5)
                self.assertEqual(r_unauth.status_code, 403)

                r_boot = requests.get(f"{base}/api/bootstrap?token={tok}", timeout=5)
                self.assertEqual(r_boot.status_code, 200)
                boot_json = r_boot.json()
                self.assertEqual(boot_json["document"]["file_name"], "sample.mid")
                self.assertIsNotNone(boot_json["audio"])
                self.assertEqual(len(boot_json["soundfonts"]), 1)

                # 3. 参考音频 Range 请求返回 206
                r_range = requests.get(
                    f"{base}{boot_json['audio']['url']}",
                    headers={"Range": "bytes=0-15"},
                    timeout=5,
                )
                self.assertEqual(r_range.status_code, 206)
                self.assertEqual(len(r_range.content), 16)

                # 4. SoundFont 路径穿越防护与正常下载
                r_trav = requests.get(f"{base}/api/soundfonts/..%2F..%2Fgui.py?token={tok}", timeout=5)
                self.assertIn(r_trav.status_code, (400, 403, 404))
                r_sf = requests.get(f"{base}{boot_json['soundfonts'][0]['url']}", timeout=5)
                self.assertEqual(r_sf.status_code, 200)
                self.assertTrue(r_sf.content.startswith(b"RIFF"))

                # 5. POST /api/save 原子写回
                doc = boot_json["document"]
                doc["tracks"][0]["notes"].append({"id": 2, "pitch": 67, "start": 1.0, "end": 1.5, "velocity": 100})
                r_save = requests.post(
                    f"{base}/api/save?token={tok}",
                    json={"document": doc},
                    timeout=5,
                )
                self.assertEqual(r_save.status_code, 200)
                self.assertTrue(r_save.json()["ok"])
                self.assertEqual(len(state.open_midi(mid_path)["document"]["tracks"][0]["notes"]), 2)
            finally:
                srv.stop()

    def test_mainwindow_three_tabs_and_midi_editor_integration(self) -> None:
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            for mid in SEPARATOR_YAML_IDS:
                (mdir / MODEL_SPECS[mid].yaml_filename).write_text("training: {}\n", encoding="utf-8")

            hw = HardwareInfo(
                cuda_available=False,
                gpu_name="CPU",
                vram_gb=None,
                cpu_count=8,
                recommend_autocast=False,
                recommend_low_vram=False,
                summary_text="CPU 模式",
            )
            win = MainWindow(base_dir=ROOT_DIR, models_dir=mdir, hw_info=hw)
            try:
                self.assertEqual(win.stack.count(), 3)
                # 新导航顺序：0=分轨扒谱, 1=校谱试听, 2=引擎与音源
                win.switch_page(win.TAB_EDITOR)
                app.processEvents()
                self.assertEqual(win.stack.currentIndex(), 1)

                # 引擎与音源页签支持筛选至 MIDI 音源分区
                win.switch_page(win.TAB_MODELS)
                win.model_page.advanced_filter.set_current_value("soundfont", emit=True, animate=False)
                app.processEvents()
                self.assertTrue(win.model_page.sep_section.isHidden())
                self.assertTrue(win.model_page.midi_section.isHidden())
                self.assertFalse(win.model_page.soundfont_section.isHidden())

                # 验证工作台成果区记录与一键快捷预览提示横幅
                from types import SimpleNamespace
                from core.midi.exporter import export_canonical_tracks_to_midi
                from core.midi.schema import CanonicalNote, CanonicalTrack

                song_dir = root / "output" / "demo_song"
                mid_file = song_dir / "demo_song_(Full_Score).mid"
                export_canonical_tracks_to_midi(
                    [CanonicalTrack(name="Piano", program=0, notes=[CanonicalNote(60, 0.0, 0.5, 90)])],
                    mid_file,
                )
                fake_res = [SimpleNamespace(input_file=root / "demo_song.wav", output_dir=song_dir, generated_files=[mid_file])]
                win.workspace_page._on_batch_finished(True, "完成 1 首", fake_res)
                app.processEvents()
                self.assertFalse(win.workspace_page.quick_preview_banner.isHidden())
                self.assertEqual(win.workspace_page._last_midi_path, mid_file)
            finally:
                win.close()

    def test_root_svg_logo_loaded_as_pyside_app_and_header_logo(self) -> None:
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.widgets import BrandLogoWidget, build_svg_app_icon, resolve_app_logo_path

        logo_path = resolve_app_logo_path(ROOT_DIR)
        self.assertIsNotNone(logo_path)
        self.assertEqual(logo_path, ROOT_DIR / "logo.svg")

        app = QApplication.instance() or QApplication([])
        icon = build_svg_app_icon(logo_path)
        self.assertFalse(icon.isNull())
        self.assertFalse(icon.pixmap(32, 32).isNull())
        self.assertFalse(icon.pixmap(128, 128).isNull())

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "models"
            mdir.mkdir()
            hw = HardwareInfo(
                cuda_available=False,
                gpu_name="CPU",
                vram_gb=None,
                cpu_count=8,
                recommend_autocast=False,
                recommend_low_vram=False,
                summary_text="CPU 模式",
            )
            win = MainWindow(base_dir=ROOT_DIR, models_dir=mdir, hw_info=hw)
            try:
                self.assertFalse(win.windowIcon().isNull())
                self.assertIsInstance(win.brand_logo, BrandLogoWidget)
                self.assertTrue(win.brand_logo.is_loaded)
                win.brand_logo.set_hovered(True)
                app.processEvents()
            finally:
                win.close()


class OtherRefinementTests(unittest.TestCase):
    def test_wiener_blocks_match_whole_fft_on_unaligned_stereo_tail(self) -> None:
        import numpy as np
        from core.pipeline import _wiener_project_torch

        rng = np.random.default_rng(805)
        strings = rng.standard_normal((9173, 2), dtype=np.float32) * 0.2
        wind = rng.standard_normal((9173, 2), dtype=np.float32) * 0.1
        other = strings + wind + rng.standard_normal((9173, 2), dtype=np.float32) * 0.1

        def project(frame_count, has_w):
            with mock.patch("core.pipeline._WIENER_BLOCK_FRAMES", frame_count):
                return _wiener_project_torch(
                    other, strings, wind, has_s=True, has_w=has_w,
                    power=2.0, nperseg=512, hop=131, device="cpu",
                )

        for has_w in (True, False):
            with self.subTest(has_w=has_w):
                whole = project(200, has_w)
                blocked = project(11, has_w)
                np.testing.assert_allclose(blocked, whole, rtol=2e-5, atol=2e-7)
                np.testing.assert_allclose(sum(blocked), other, atol=1e-7)

    """验证 Other 轨细拆（弓弦乐 + 管乐 + 合成器杂项）复数谱投影、管线编排、MIDI 分组与 UI 联动。"""

    def test_wiener_projection_phase_conservation_and_separation(self) -> None:
        import numpy as np
        from core.pipeline import project_other_stems_wiener

        sr = 44100
        t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
        # 构造 3 个互不重叠的正弦声源：弦乐 440Hz、管乐 880Hz、合成器 1760Hz
        sig_str = np.stack([0.30 * np.sin(2 * np.pi * 440.0 * t), 0.25 * np.sin(2 * np.pi * 440.0 * t)], axis=1)
        sig_wind = np.stack([0.25 * np.sin(2 * np.pi * 880.0 * t), 0.30 * np.sin(2 * np.pi * 880.0 * t)], axis=1)
        sig_synth = np.stack([0.20 * np.sin(2 * np.pi * 1760.0 * t), 0.20 * np.sin(2 * np.pi * 1760.0 * t)], axis=1)
        other_mix = sig_str + sig_wind + sig_synth

        # 模拟候选模型带吉他 220Hz 串音（该频点在 Other 中不存在，应被投影彻底挡掉）
        guitar_bleed = np.stack([0.40 * np.sin(2 * np.pi * 220.0 * t), 0.40 * np.sin(2 * np.pi * 220.0 * t)], axis=1)
        s_out, w_out, m_out = project_other_stems_wiener(
            other_mix,
            sig_str + guitar_bleed,
            sig_wind,
            power=1.8,
        )

        # 1. 严格逐采样相位守恒：Strings + Wind + Synth_Misc == Other
        recon_err = float(np.max(np.abs((s_out + w_out + m_out) - other_mix)))
        self.assertLess(recon_err, 1e-5)

        # 2. 各成分高相关性分离且吉他串音被完全拦截
        corr_s = float(np.corrcoef(s_out[:, 0], sig_str[:, 0])[0, 1])
        corr_w = float(np.corrcoef(w_out[:, 0], sig_wind[:, 0])[0, 1])
        corr_m = float(np.corrcoef(m_out[:, 0], sig_synth[:, 0])[0, 1])
        self.assertGreater(corr_s, 0.98)
        self.assertGreater(corr_w, 0.98)
        self.assertGreater(corr_m, 0.98)

    def test_other_refine_pipeline_and_midi_groups(self) -> None:
        import numpy as np
        import soundfile as sf
        from core.midi_editor_service import _friendly_midi_role_label
        from core.midi_pipeline import MUSCRIPTOR_INSTRUMENT_GROUPS, classify_stem_role

        self.assertEqual(classify_stem_role("sym_(Strings).wav"), "strings")
        self.assertEqual(classify_stem_role("sym_(Wind).wav"), "wind")
        self.assertEqual(classify_stem_role("sym_(Synth_Misc).wav"), "synth_misc")
        self.assertEqual(_friendly_midi_role_label(Path("sym_(Strings).mid")), "弓弦乐")
        self.assertEqual(_friendly_midi_role_label(Path("sym_(Wind).mid")), "管乐")
        self.assertEqual(_friendly_midi_role_label(Path("sym_(Synth_Misc).mid")), "合成器/杂项")
        self.assertIn("violin", MUSCRIPTOR_INSTRUMENT_GROUPS["strings"])
        self.assertIn("french_horn", MUSCRIPTOR_INSTRUMENT_GROUPS["wind"])
        self.assertIn("flutes", MUSCRIPTOR_INSTRUMENT_GROUPS["wind"])
        self.assertIn("english_horn", MUSCRIPTOR_INSTRUMENT_GROUPS["wind"])
        self.assertIn("tuba", MUSCRIPTOR_INSTRUMENT_GROUPS["wind"])
        self.assertIn("synth_pad", MUSCRIPTOR_INSTRUMENT_GROUPS["synth_misc"])
        self.assertNotIn("violin", MUSCRIPTOR_INSTRUMENT_GROUPS["synth_misc"])

        # 验证空轨/纯底噪静音门控能直接跳过 MuScriptor 推理，不产生幻觉音符
        with tempfile.TemporaryDirectory() as sil_tmp:
            sil_wav = Path(sil_tmp) / "bleed_guitar.wav"
            rng = np.random.default_rng(42)
            # -60 dBFS 极低残余底噪
            noise = (rng.standard_normal((44100 * 2, 2)).astype(np.float32)) * 1e-3
            sf.write(str(sil_wav), noise, 44100)
            out_sil_mid = Path(sil_tmp) / "bleed_guitar.mid"
            from core.midi_pipeline import transcribe_muscriptor

            fake_st = mock.MagicMock()
            fake_st.spec.short_name = "MuScriptor-Mock"
            fake_st.ckpt_path = Path(sil_tmp) / "fake.safetensors"
            with (
                mock.patch("core.midi_pipeline.get_best_available_muscriptor_model", return_value=fake_st),
                mock.patch("muscriptor.TranscriptionModel.load_model", side_effect=AssertionError("空轨不应加载模型")),
            ):
                transcribe_muscriptor(
                    sil_wav,
                    out_sil_mid,
                    models_dir=Path(sil_tmp),
                    target_profile="guitar",
                )
            import pretty_midi

            pm_sil = pretty_midi.PrettyMIDI(str(out_sil_mid))
            self.assertEqual(sum(len(inst.notes) for inst in pm_sil.instruments), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            sr = 44100
            t = np.linspace(0.0, 0.2, sr // 5, endpoint=False, dtype=np.float32)
            tone = np.stack([0.2 * np.sin(2 * np.pi * 440.0 * t), 0.2 * np.sin(2 * np.pi * 440.0 * t)], axis=1)
            song = root / "symphony.wav"
            sf.write(str(song), tone, sr)
            out_dir = root / "output"

            calls = []

            def fake_step(*, model_id, input_file, target_dir, output_format, custom_output_names, single_stem=None, **kwargs):
                calls.append((model_id, Path(input_file).name, single_stem))
                target_dir.mkdir(parents=True, exist_ok=True)
                res = {}
                for stem_base in custom_output_names.values():
                    p = target_dir / f"{stem_base}.{output_format.lower()}"
                    sf.write(str(p), tone, sr)
                    res[stem_base] = p
                return res

            called_midi_roles = []

            def fake_transcribe(*, audio_path, stem_role, out_midi_path, **kwargs):
                import pretty_midi

                called_midi_roles.append(stem_role)
                pm = pretty_midi.PrettyMIDI()
                inst = pretty_midi.Instrument(program=48, is_drum=False, name=stem_role)
                inst.notes.append(pretty_midi.Note(80, 60, 0.0, 0.2))
                pm.instruments.append(inst)
                out_midi_path.parent.mkdir(parents=True, exist_ok=True)
                pm.write(str(out_midi_path))
                return Path(out_midi_path)

            runner = SeparationRunner(root, mdir)
            cfg = SeparationConfig(
                mode_id="six_stem_hybrid",
                input_files=(song,),
                output_dir=out_dir,
                output_format="WAV",
                refine_other_stems=True,
                other_refine_tta=True,
                symphonic_merge_bass=False,
                enable_midi=True,
                midi_targets=("strings", "wind", "other"),
                midi_merge_score=True,
            )
            self.assertEqual(len(describe_pipeline_steps(cfg)), 5)

            with (
                mock.patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
                mock.patch("core.pipeline.transcribe_stem_to_midi", side_effect=fake_transcribe),
            ):
                results = runner.run_batch(cfg, log_cb=lambda _m: None)

            # TTA 开启时 bowed_strings 和 wind_mega53 各调用 2 次（原图 + 翻转反相）
            self.assertEqual([c[0] for c in calls], ["subroformer_base", "sw_fixed", "bowed_strings", "bowed_strings", "wind_mega53", "wind_mega53"])
            self.assertEqual(calls[2][1], "symphony_(Instrumental).wav")
            self.assertEqual(calls[2][2], "strings")
            self.assertEqual(calls[4][2], "wind")

            gen_names = {p.name for p in results[0].generated_files}
            self.assertIn("symphony_(Strings).wav", gen_names)
            self.assertIn("symphony_(Wind).wav", gen_names)
            self.assertIn("symphony_(Synth_Misc).wav", gen_names)
            self.assertNotIn("symphony_(Other).wav", gen_names)
            self.assertEqual(set(called_midi_roles), {"strings", "wind", "synth_misc"})
            self.assertIn("symphony_(Full_Score).mid", gen_names)

            # 测试「一键转 MIDI (auto)」开启 8 轨细拆 + 交响低音归并
            calls.clear()
            called_midi_roles.clear()
            auto_cfg = DirectMidiConfig(
                target_profile="auto",
                input_files=(song,),
                output_dir=out_dir / "direct_sym",
                refine_other_stems=True,
                symphonic_merge_bass=True,
                keep_separated_stems=True,
            )
            with (
                mock.patch("core.pipeline.get_missing_models_for_direct_midi", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
                mock.patch("core.pipeline.transcribe_stem_to_midi", side_effect=fake_transcribe),
            ):
                auto_res = runner.run_direct_midi_batch(auto_cfg, log_cb=lambda _m: None)

            self.assertEqual([c[0] for c in calls], ["subroformer_base", "sw_fixed", "bowed_strings", "wind_mega53"])
            self.assertEqual(
                set(called_midi_roles),
                {"vocals", "piano", "drums", "guitar", "strings", "wind", "synth_misc"},
            )
            auto_names = {p.name for p in auto_res[0].generated_files}
            self.assertIn("symphony_(Strings_MuScriptor).mid", auto_names)
            self.assertIn("symphony_(Wind_MuScriptor).mid", auto_names)
            self.assertIn("symphony_(Synth_Misc_MuScriptor).mid", auto_names)
            self.assertIn("symphony_(Full_Score_SOTA).mid", auto_names)

    def test_grouped_velocity_preserves_climax_and_hierarchy(self) -> None:
        """验证同分轨多乐器共享统一 dB 标尺时，强主奏高潮不削峰且弱副轨不再反杀主奏。"""
        import numpy as np
        from core.midi.postprocess import estimate_harmonic_velocities_grouped
        from core.midi.schema import CanonicalNote, CanonicalTrack

        sr = 16000
        dur = 6.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        wave = np.zeros_like(t)

        # 前半段：主奏圆号 3 个强弱递进音符（0.25 -> 0.50 -> 0.85 高潮）
        lead_notes = []
        for idx, (st, amp, pitch) in enumerate([(0.4, 0.22, 60), (1.4, 0.48, 64), (2.4, 0.85, 67)]):
            f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            mask = (t >= st) & (t < st + 0.65)
            wave[mask] += amp * np.sin(2.0 * np.pi * f0 * (t[mask] - st))
            lead_notes.append(CanonicalNote(pitch=pitch, start=st, end=st + 0.65, velocity=80))

        # 后半段：微弱偶发副轨 2 个极轻音符（振幅仅 0.08，比高潮轻 -20.5 dB）
        weak_notes = []
        for st, amp, pitch in [(3.6, 0.08, 72), (4.6, 0.09, 74)]:
            f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            mask = (t >= st) & (t < st + 0.55)
            wave[mask] += amp * np.sin(2.0 * np.pi * f0 * (t[mask] - st))
            weak_notes.append(CanonicalNote(pitch=pitch, start=st, end=st + 0.55, velocity=80))

        tr_lead = CanonicalTrack(name="french horn", program=60, notes=lead_notes, role="wind")
        tr_weak = CanonicalTrack(name="baritone sax", program=67, notes=weak_notes, role="wind")

        out = estimate_harmonic_velocities_grouped([tr_lead, tr_weak], wave, sr)
        lead_vels = [n.velocity for n in out[0].notes]
        weak_vels = [n.velocity for n in out[1].notes]

        # 1. 主奏内部强弱递增完整保留，且高潮音符饱满直达 >=105（绝不无脑削峰）
        self.assertLess(lead_vels[0], lead_vels[1])
        self.assertLess(lead_vels[1], lead_vels[2])
        self.assertGreaterEqual(lead_vels[2], 105)
        # 2. 弱副轨不再被孤立归一化到 98，而是显著低于主奏高潮（至少低 25 个力度点）
        self.assertLess(max(weak_vels), lead_vels[2] - 25)

    def test_smart_mix_intelligence_across_genres_and_midi_roundtrip(self) -> None:
        """验证方案 A 智能轨管与跨轨物理响度均衡在交响/电子/独奏三类曲风及磁盘往返下均稳定可用。"""
        import numpy as np
        import soundfile as sf
        from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_to_canonical_tracks
        from core.midi.postprocess import apply_multistem_mix_intelligence
        from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid
        from core.midi_editor_service import load_midi_document, save_midi_document

        def _make_notes(cnt: int, vel: int = 92, pitch: int = 60) -> list[CanonicalNote]:
            return [
                CanonicalNote(pitch=pitch, start=i * 0.25, end=i * 0.25 + 0.2, velocity=vel)
                for i in range(cnt)
            ]

        def _write_tone(path: Path, amp: float, sr: int = 16000, sec: float = 3.0) -> Path:
            t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
            sf.write(str(path), (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr)
            return path

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)

            # ---- 场景 1：大型交响总谱 ----
            w_strings = _write_tone(tdir / "sym_strings.wav", 0.50)  # 主角 0 dB
            w_wind = _write_tone(tdir / "sym_wind.wav", 0.30)  # -4.4 dB
            w_synth = _write_tone(tdir / "sym_synth.wav", 0.14)  # 残余轨，能量占比约 5.4%
            w_guitar = _write_tone(tdir / "sym_guitar.wav", 0.05)  # 极弱串音，-20 dB 且能量占比 <1%
            w_mix = _write_tone(tdir / "sym_mix.wav", 0.62)

            sym_tracks = [
                CanonicalTrack(name="violin", program=40, notes=_make_notes(220, vel=106, pitch=69), role="strings"),
                CanonicalTrack(name="french horn", program=60, notes=_make_notes(150, vel=100, pitch=60), role="wind"),
                CanonicalTrack(name="brass section", program=61, notes=_make_notes(2, vel=90, pitch=55), role="wind"),
                CanonicalTrack(name="tenor sax", program=66, notes=_make_notes(20, vel=95, pitch=58), role="wind"),
                CanonicalTrack(name="orchestral harp", program=46, notes=_make_notes(120, vel=90, pitch=64), role="synth_misc"),
                CanonicalTrack(name="organ", program=16, notes=_make_notes(90, vel=90, pitch=52), role="synth_misc"),
                CanonicalTrack(name="synth pad", program=89, notes=_make_notes(80, vel=90, pitch=60), role="synth_misc"),
                CanonicalTrack(name="clean electric guitar", program=26, notes=_make_notes(90, vel=100, pitch=62), role="guitar"),
            ]
            res_sym = apply_multistem_mix_intelligence(
                sym_tracks,
                stem_audio_paths={"strings": w_strings, "wind": w_wind, "synth_misc": w_synth, "guitar": w_guitar},
                mix_audio_path=w_mix,
            )
            by_name = {tr.name: tr for tr in res_sym}
            # 1) 2 音碎片被清理
            self.assertNotIn("brass section", by_name)
            # 2) 主角小提琴高潮力度完全不削峰 (scale=1.0 -> 106)
            self.assertEqual(by_name["violin"].notes[0].velocity, 106)
            self.assertFalse(by_name["violin"].default_muted)
            # 3) 交响竖琴保持开启，残余 organ / synth pad、极弱串音 guitar 与低占比萨克斯副轨默认静音且保留全部音符
            self.assertFalse(by_name["orchestral harp"].default_muted)
            self.assertTrue(by_name["organ"].default_muted)
            self.assertEqual(len(by_name["organ"].notes), 90)
            self.assertTrue(by_name["synth pad"].default_muted)
            self.assertTrue(by_name["clean electric guitar"].default_muted)
            self.assertTrue(by_name["tenor sax"].default_muted)
            # 4) 弱串音 guitar 力度按真实物理分贝自然退让（远低于主角 106）
            self.assertLess(by_name["clean electric guitar"].notes[0].velocity, 68)

            # ---- 场景 2：纯电子舞曲 / Synthwave（Synth_Misc 是主角）----
            e_synth = _write_tone(tdir / "edm_synth.wav", 0.55)
            e_bass = _write_tone(tdir / "edm_bass.wav", 0.35)
            e_mix = _write_tone(tdir / "edm_mix.wav", 0.68)
            edm_tracks = [
                CanonicalTrack(name="synth lead", program=80, notes=_make_notes(180, vel=108, pitch=72), role="synth_misc"),
                CanonicalTrack(name="synth pad", program=89, notes=_make_notes(140, vel=96, pitch=60), role="synth_misc"),
                CanonicalTrack(name="electric bass", program=33, notes=_make_notes(120, vel=100, pitch=38), role="bass"),
                CanonicalTrack(name="Piano", program=0, notes=_make_notes(80, vel=92, pitch=64), role="piano"),
            ]
            res_edm = apply_multistem_mix_intelligence(
                edm_tracks,
                stem_audio_paths={"synth_misc": e_synth, "bass": e_bass},
                mix_audio_path=e_mix,
            )
            edm_map = {tr.name: tr for tr in res_edm}
            self.assertFalse(edm_map["synth lead"].default_muted)
            self.assertFalse(edm_map["synth pad"].default_muted)
            self.assertEqual(edm_map["synth lead"].notes[0].velocity, 108)

            # ---- 场景 3：短小钢琴独奏（绝不误删、绝不误静音、力度无损）----
            solo_tracks = [
                CanonicalTrack(name="Piano (Transkun V2)", program=0, notes=_make_notes(12, vel=112, pitch=60), role="piano"),
            ]
            res_solo = apply_multistem_mix_intelligence(solo_tracks)
            self.assertEqual(len(res_solo), 1)
            self.assertFalse(res_solo[0].default_muted)
            self.assertEqual(res_solo[0].notes[0].velocity, 112)

            # ---- 场景 4：辅助轨静音元信息经标准 SMF Type-1 MIDI 磁盘往返无损保留 ----
            mid_path = tdir / "sym_roundtrip.mid"
            grid = MasterTempoGrid(bpm=120.0, beats_per_bar=4, steady=True)
            export_canonical_tracks_to_midi(res_sym, mid_path, tempo_grid=grid)
            reloaded_tracks = read_midi_to_canonical_tracks(mid_path)
            reloaded_map = {tr.name: tr for tr in reloaded_tracks}
            self.assertFalse(reloaded_map["violin"].default_muted)
            self.assertTrue(reloaded_map["organ"].default_muted)
            self.assertIn("静音", reloaded_map["organ"].aux_reason)

            doc = load_midi_document(mid_path)
            doc_map = {t["name"]: t for t in doc["tracks"]}
            self.assertFalse(doc_map["violin"]["muted"])
            self.assertTrue(doc_map["organ"]["muted"])
            self.assertTrue(doc_map["organ"]["is_aux"])
            # 模拟用户在前端一键取消静音 organ 并保存后重开
            doc_map["organ"]["muted"] = False
            saved_path = tdir / "sym_saved.mid"
            save_midi_document(doc, saved_path)
            doc2 = load_midi_document(saved_path)
            doc2_map = {t["name"]: t for t in doc2["tracks"]}
            self.assertFalse(doc2_map["organ"]["muted"])

    def test_cross_track_dedup_voice_leading_hops_and_wind_bleed_guard(self) -> None:
        """验证跨轨同音去重、5s切片/短乐句防乱跳粘合，以及流行弦乐串音至Wind拦截且不误伤真管乐Solo。"""
        import numpy as np
        import soundfile as sf
        from core.midi.postprocess import (
            apply_multistem_mix_intelligence,
            consolidate_voice_leading_hops,
            deduplicate_cross_track_overlaps,
        )
        from core.midi.schema import CanonicalNote, CanonicalTrack

        # 1) 跨轨同音叠影去重：4把管乐同时叠唱同一音高 C5 -> 仅保留主力轨 1 份，且不伤不同音高的真实和声
        t_oboe = CanonicalTrack(
            name="oboe",
            program=68,
            role="wind",
            notes=[
                CanonicalNote(72, 1.00, 2.20, 92),
                CanonicalNote(74, 2.30, 3.00, 90),
                CanonicalNote(76, 3.10, 4.00, 91),
            ]
            + [CanonicalNote(72, 5.0 + i * 0.4, 5.3 + i * 0.4, 88) for i in range(15)],
        )
        t_flute = CanonicalTrack(
            name="flute",
            program=73,
            role="wind",
            notes=[
                CanonicalNote(72, 1.02, 2.15, 86),  # 同音叠影（应去掉）
                CanonicalNote(79, 1.00, 2.20, 88),  # 高五度和声（必须保留）
            ],
        )
        t_horn = CanonicalTrack(
            name="french horn",
            program=60,
            role="wind",
            notes=[CanonicalNote(72, 1.03, 2.10, 85)],  # 同音叠影（应去掉）
        )
        deduped = deduplicate_cross_track_overlaps([t_oboe, t_flute, t_horn], stem_role="wind")
        dmap = {tr.name: tr for tr in deduped}
        self.assertIn("oboe", dmap)
        self.assertIn("flute", dmap)
        self.assertNotIn("french horn", dmap)
        self.assertEqual([n.pitch for n in dmap["flute"].notes], [79])

        # 2) 同子家族防乱跳粘合：5.0s 切片边界同音缝合 + 短乐句无缝归并，且严禁跨铜管/木管家族乱并
        oboe_main_notes = [
            CanonicalNote(69, 4.00, 4.98, 90),  # 在 5.0s 边界前结束
            CanonicalNote(71, 6.40, 7.00, 88),
            CanonicalNote(72, 7.10, 7.70, 88),
            CanonicalNote(74, 10.20, 11.00, 90),
        ] + [CanonicalNote(69 + (i % 4), 12.0 + i * 0.35, 12.28 + i * 0.35, 86) for i in range(25)]
        tr_oboe = CanonicalTrack(name="oboe", program=68, role="wind", notes=oboe_main_notes)
        tr_ehorn = CanonicalTrack(
            name="english horn",
            program=69,
            role="wind",
            notes=[
                CanonicalNote(69, 5.02, 6.20, 86),  # 5.0s 切片边界同音接力 -> 缝回 oboe 成为 4.00..6.20
                CanonicalNote(72, 8.00, 8.60, 85),  # 孤立3音延续乐句 -> 粘合回 oboe
                CanonicalNote(74, 8.70, 9.30, 85),
                CanonicalNote(76, 9.40, 9.95, 85),
            ],
        )
        tr_trumpet = CanonicalTrack(
            name="trumpet",
            program=56,
            role="wind",
            notes=[
                CanonicalNote(72, 8.05, 8.55, 92),  # 铜管跨家族，绝不能被并入木管 oboe
            ],
        )
        merged_hops = consolidate_voice_leading_hops([tr_oboe, tr_ehorn, tr_trumpet], stem_role="wind")
        hmap = {tr.name: tr for tr in merged_hops}
        self.assertNotIn("english horn", hmap)
        self.assertIn("trumpet", hmap)
        self.assertEqual(len(hmap["trumpet"].notes), 1)
        stitched_a4 = [n for n in hmap["oboe"].notes if n.pitch == 69 and abs(n.start - 4.0) < 0.05]
        self.assertEqual(len(stitched_a4), 1)
        self.assertGreaterEqual(stitched_a4[0].end, 6.15)

        # 3) 流行弦乐串音至 Wind 拦截 vs 真实 8 秒萨克斯/长笛独奏保护（零误伤）
        sr = 16000
        dur = 20.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        base_sig = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 3a) 流行歌（无真管乐，Strings 为副歌真实铺底 -10dB，Wind 仅为微弱弦乐串音 -18dB 且无独立时段）
            mix_a = 0.55 * base_sig
            str_a = 0.18 * base_sig
            wind_bleed = 0.05 * base_sig
            p_mix_a = tdir / "pop_a_mix.wav"
            p_str_a = tdir / "pop_a_str.wav"
            p_wnd_a = tdir / "pop_a_wnd.wav"
            sf.write(str(p_mix_a), mix_a, sr)
            sf.write(str(p_str_a), str_a, sr)
            sf.write(str(p_wnd_a), wind_bleed, sr)

            notes_dummy = [CanonicalNote(64, i * 0.25, i * 0.25 + 0.2, 92) for i in range(60)]
            res_a = apply_multistem_mix_intelligence(
                [
                    CanonicalTrack(name="Piano", program=0, role="piano", notes=list(notes_dummy)),
                    CanonicalTrack(name="string ensemble 1", program=48, role="strings", notes=list(notes_dummy)),
                    CanonicalTrack(name="french horn", program=60, role="wind", notes=list(notes_dummy)),
                ],
                stem_audio_paths={"piano": p_mix_a, "strings": p_str_a, "wind": p_wnd_a},
                mix_audio_path=p_mix_a,
            )
            map_a = {tr.name: tr for tr in res_a}
            self.assertFalse(map_a["string ensemble 1"].default_muted)
            self.assertTrue(map_a["french horn"].default_muted)

            # 3b) 流行歌带一段 8 秒真实长笛/萨克斯 Solo（全曲总能量占比低，但 6s..14s 独立主导清晰超过 Strings）
            mix_b = 0.50 * base_sig
            str_b = 0.08 * base_sig
            wind_solo = np.zeros_like(base_sig)
            i0, i1 = int(6.0 * sr), int(14.0 * sr)
            wind_solo[i0:i1] = 0.28 * base_sig[i0:i1]
            p_mix_b = tdir / "pop_b_mix.wav"
            p_str_b = tdir / "pop_b_str.wav"
            p_wnd_b = tdir / "pop_b_wnd.wav"
            sf.write(str(p_mix_b), mix_b, sr)
            sf.write(str(p_str_b), str_b, sr)
            sf.write(str(p_wnd_b), wind_solo, sr)

            res_b = apply_multistem_mix_intelligence(
                [
                    CanonicalTrack(name="Piano", program=0, role="piano", notes=list(notes_dummy)),
                    CanonicalTrack(name="flute", program=73, role="wind", notes=list(notes_dummy)),
                ],
                stem_audio_paths={"piano": p_mix_b, "strings": p_str_b, "wind": p_wnd_b},
                mix_audio_path=p_mix_b,
            )
            map_b = {tr.name: tr for tr in res_b}
            self.assertFalse(map_b["flute"].default_muted)

    def test_soft_agc_and_residual_stem_bleed_suppression(self) -> None:
        """验证 MuScriptor 静音门控软 AGC 与跨分轨 Synth_Misc 残余串音音符级去重。"""
        import numpy as np
        import soundfile as sf
        from core.midi.postprocess import suppress_residual_stem_bleed_notes
        from core.midi.schema import CanonicalNote, CanonicalTrack
        from core.midi_pipeline import _prepare_muscriptor_audio_agc

        sr = 16000
        # 1) 软 AGC：前半 3s 为 -36dB 轻柔独奏笛子，后半 3s 为 -66dB 纯静音底噪
        t3 = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
        quiet_flute = (0.022 * np.sin(2.0 * np.pi * 880.0 * t3)).astype(np.float32)
        silence_floor = (0.0005 * np.sin(2.0 * np.pi * 220.0 * t3)).astype(np.float32)
        wave = np.concatenate([quiet_flute, silence_floor])
        agc = _prepare_muscriptor_audio_agc(wave, target_profile="wind")
        flute_in_db = 20.0 * np.log10(float(np.sqrt(np.mean(quiet_flute ** 2))) + 1e-9)
        flute_out_db = 20.0 * np.log10(float(np.sqrt(np.mean(agc[: sr * 3] ** 2))) + 1e-9)
        sil_out_db = 20.0 * np.log10(float(np.sqrt(np.mean(agc[sr * 3 + 8000 :] ** 2))) + 1e-9)
        self.assertGreater(flute_out_db, flute_in_db + 12.0)  # 弱笛子明显抬升至健康电平
        self.assertLess(sil_out_db, -55.0)  # 纯底噪绝不放大

        # 2) 跨分轨残余去重：0..4s 为真实前景钢片琴/竖琴（misc响），4..8s 为高潮管弦串音（core远响于misc）
        t8 = np.linspace(0.0, 8.0, sr * 8, endpoint=False, dtype=np.float32)
        s_tone = np.sin(2.0 * np.pi * 440.0 * t8).astype(np.float32)
        wind_wav = np.zeros_like(s_tone)
        misc_wav = np.zeros_like(s_tone)
        wind_wav[: sr * 4] = 0.08 * s_tone[: sr * 4]
        misc_wav[: sr * 4] = 0.14 * s_tone[: sr * 4]  # 0..4s misc 是主角
        wind_wav[sr * 4 :] = 0.55 * s_tone[sr * 4 :]  # 4..8s 管弦全奏高潮
        misc_wav[sr * 4 :] = 0.10 * s_tone[sr * 4 :]  # 4..8s misc 落后 >14 dB

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            p_wind = tdir / "wind.wav"
            p_misc = tdir / "misc.wav"
            sf.write(str(p_wind), wind_wav, sr)
            sf.write(str(p_misc), misc_wav, sr)

            tr_wind = CanonicalTrack(
                name="flutes",
                program=73,
                role="wind",
                notes=[
                    CanonicalNote(76, 1.0, 2.0, 75),
                    CanonicalNote(76, 5.0, 6.0, 108),  # 高潮长笛主音
                ],
            )
            tr_harp = CanonicalTrack(
                name="orchestral harp",
                program=46,
                role="synth_misc",
                notes=[
                    CanonicalNote(79, 1.0, 1.8, 82),  # 0..4s 真实前景竖琴独音 -> 必保留
                    CanonicalNote(76, 1.02, 1.8, 80), # 0..4s 前景 misc 响于 wind -> 必保留
                    CanonicalNote(76, 5.04, 5.8, 72), # 4..8s 高潮重复长笛串音 -> 必剔除
                    CanonicalNote(64, 6.2, 6.8, 52),  # 4..8s 落后>14dB 弱混响汤底鬼音 -> 必剔除
                    CanonicalNote(88, 6.5, 7.2, 92),  # 4..8s 高潮极亮独立高音竖琴 -> 必保留
                ],
            )
            cleaned = suppress_residual_stem_bleed_notes(
                [tr_wind, tr_harp],
                stem_audio_paths={"wind": p_wind, "synth_misc": p_misc},
                role_energy_share={"wind": 0.88, "synth_misc": 0.12},
            )
            harp_out = [t for t in cleaned if t.name == "orchestral harp"][0]
            kept_starts = [(round(n.start, 2), n.pitch) for n in harp_out.notes]
            self.assertEqual(kept_starts, [(1.0, 79), (1.02, 76), (6.5, 88)])

            # 3) 纯电子舞曲（synth_share >= 0.28）绝不误删任何音符
            edm_cleaned = suppress_residual_stem_bleed_notes(
                [tr_wind, tr_harp],
                stem_audio_paths={"wind": p_wind, "synth_misc": p_misc},
                role_energy_share={"wind": 0.45, "synth_misc": 0.55},
            )
            edm_harp = [t for t in edm_cleaned if t.name == "orchestral harp"][0]
            self.assertEqual(len(edm_harp.notes), 5)

    def test_adaptive_other_stem_presence_gate_prevents_tearing(self) -> None:
        """验证 Other 细拆自适应存在性防撕裂门控：拦截流行无管乐强拆撕裂弦乐、纯电音无损归还 Synth_Misc，且零误伤真铜管/交响。"""
        import numpy as np
        from core.pipeline import evaluate_other_stem_presence, project_other_stems_wiener

        sr = 16000
        dur = 12.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        mix_ref = (0.60 * np.sin(2.0 * np.pi * 220.0 * t) + 0.35 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)

        # 场景 1：流行测试一模型 —— 真实副歌弦乐 + 管乐模型误拆出的弱闷糊中低频弦乐体（350Hz, -16dB, 无 >1kHz）
        s_body = (0.09 * np.sin(2.0 * np.pi * 1400.0 * t) + 0.06 * np.sin(2.0 * np.pi * 2200.0 * t)).astype(np.float32)
        w_stolen = (0.065 * np.sin(2.0 * np.pi * 350.0 * t)).astype(np.float32)
        other_pop = (s_body + w_stolen).astype(np.float32)
        diag_pop: dict = {}
        s_out, w_out, c_out = project_other_stems_wiener(
            other_pop,
            s_body,
            w_stolen,
            reference_audio=mix_ref,
            sr=sr,
            adaptive_presence_gate=True,
            diagnostics_out=diag_pop,
        )
        self.assertTrue(diag_pop["strings_present"])
        self.assertFalse(diag_pop["wind_present"])
        self.assertTrue(diag_pop["absorb_wind_into_strings"])
        # Wind 彻底归零，且被窃低中频完整归还 Strings，同时严格满足相位守恒
        self.assertLess(float(np.max(np.abs(w_out))), 1e-6)
        self.assertGreater(float(np.sqrt(np.mean(s_out ** 2))), float(np.sqrt(np.mean(s_body ** 2))) * 1.15)
        self.assertLess(float(np.max(np.abs((s_out + w_out + c_out)[:, 0] - other_pop))), 1e-5)

        # 场景 2：纯电子舞曲（既无弦乐也无管乐）-> 无损原样返回 synth_misc == other
        other_edm = (0.35 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
        s_tiny = (0.01 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
        w_tiny = (0.002 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
        diag_edm: dict = {}
        s2, w2, c2 = project_other_stems_wiener(
            other_edm,
            s_tiny,
            w_tiny,
            reference_audio=mix_ref,
            sr=sr,
            adaptive_presence_gate=True,
            diagnostics_out=diag_edm,
        )
        self.assertFalse(diag_edm["strings_present"])
        self.assertFalse(diag_edm["wind_present"])
        self.assertLess(float(np.max(np.abs(s2))), 1e-6)
        self.assertLess(float(np.max(np.abs(w2))), 1e-6)
        self.assertLess(float(np.max(np.abs(c2[:, 0] - other_edm))), 1e-6)

        # 场景 3：放克流行含 5 秒纯净独立明亮铜管齐奏（此时 Strings 静音，Wind > +20dB 且富含 >1kHz 谐波）-> 必保留 Wind
        w_brass = np.zeros_like(t)
        i0, i1 = int(2.0 * sr), int(7.5 * sr)
        w_brass[i0:i1] = (0.14 * np.sin(2.0 * np.pi * 520.0 * t[i0:i1]) + 0.14 * np.sin(2.0 * np.pi * 1560.0 * t[i0:i1])).astype(np.float32)
        s_bridge = np.zeros_like(t)
        s_bridge[int(8.0 * sr) :] = (0.10 * np.sin(2.0 * np.pi * 1320.0 * t[int(8.0 * sr) :])).astype(np.float32)
        other_funk = (w_brass + s_bridge).astype(np.float32)
        diag_funk: dict = {}
        s3, w3, c3 = project_other_stems_wiener(
            other_funk,
            s_bridge,
            w_brass,
            reference_audio=mix_ref,
            sr=sr,
            adaptive_presence_gate=True,
            diagnostics_out=diag_funk,
        )
        self.assertTrue(diag_funk["wind_present"])
        self.assertTrue(diag_funk["strings_present"])
        self.assertGreater(float(np.sqrt(np.mean(w3[i0:i1] ** 2))), 0.08)

    def test_orchestral_convergence_physical_ranges_and_hd_soundfonts(self) -> None:
        """验证物理音域硬校验、交响/流行双模态弓弦收敛、Bass 音色锁定、同族管乐碎轨收敛、静音属性保真与高清音源注册。"""
        from core.midi.postprocess import (
            consolidate_voice_leading_hops,
            enforce_instrument_physical_ranges,
            sanitize_track_notes,
        )
        from core.midi.schema import CanonicalNote, CanonicalTrack
        from core.model_catalog import MODEL_SPECS, SOUNDFONT_CARD_GROUPS, SOUNDFONT_MODEL_ORDER

        # 1) 物理音域硬校验：Timpani G6/D6 泛音鬼音被拦截，Clarinet C2/F2 越界低音无损转交圆号，Flutes B7 泛音被拦截
        tr_timp = CanonicalTrack(
            name="timpani",
            program=47,
            role="synth_misc",
            notes=[
                CanonicalNote(38, 1.0, 1.4, 90),  # D2 合法定音鼓
                CanonicalNote(43, 2.0, 2.4, 92),  # G2 合法定音鼓
                CanonicalNote(86, 5.0, 5.3, 80),  # D6 物理不可能
                CanonicalNote(91, 5.5, 5.8, 82),  # G6 物理不可能
            ],
        )
        res_timp = enforce_instrument_physical_ranges([tr_timp], stem_role="synth_misc")
        self.assertEqual([n.pitch for n in res_timp[0].notes], [38, 43])

        tr_horn = CanonicalTrack(
            name="french horn",
            program=60,
            role="wind",
            notes=[CanonicalNote(53, i * 0.5, i * 0.5 + 0.4, 88) for i in range(40)],
        )
        tr_clar = CanonicalTrack(
            name="clarinet",
            program=71,
            role="wind",
            notes=[
                CanonicalNote(64, 1.0, 1.5, 86),  # E4 合法
                CanonicalNote(36, 6.0, 6.8, 85),  # C2 低于单簧管物理下限 -> 应转交圆号
                CanonicalNote(41, 7.0, 7.8, 85),  # F2 低于单簧管物理下限 -> 应转交圆号
            ],
        )
        tr_fl = CanonicalTrack(
            name="flutes",
            program=73,
            role="wind",
            notes=[CanonicalNote(76, 1.0, 1.5, 90), CanonicalNote(107, 2.0, 2.3, 75)],
        )
        res_wind_rng = enforce_instrument_physical_ranges([tr_horn, tr_clar, tr_fl], stem_role="wind")
        wmap = {t.name: t for t in res_wind_rng}
        self.assertEqual([n.pitch for n in wmap["clarinet"].notes], [64])
        self.assertIn(41, [n.pitch for n in wmap["french horn"].notes])
        self.assertEqual([n.pitch for n in wmap["flutes"].notes], [76])

        # 2) 弓弦双模态收敛：交响 5 轨 -> 消除第 5 轨 string_ensemble 归位四部弓弦；流行铺底 -> 合并为 1 条 string ensemble
        sym_str = [
            CanonicalTrack(name="violin", program=40, role="strings", notes=[CanonicalNote(76, i * 0.4, i * 0.4 + 0.3, 90) for i in range(80)]),
            CanonicalTrack(name="viola", program=41, role="strings", notes=[CanonicalNote(60, i * 0.4, i * 0.4 + 0.3, 85) for i in range(60)]),
            CanonicalTrack(name="cello", program=42, role="strings", notes=[CanonicalNote(48, i * 0.4, i * 0.4 + 0.3, 85) for i in range(60)]),
            CanonicalTrack(name="contrabass", program=43, role="strings", notes=[CanonicalNote(36, i * 0.4, i * 0.4 + 0.3, 85) for i in range(50)]),
            CanonicalTrack(
                name="string ensemble",
                program=48,
                role="strings",
                notes=[CanonicalNote(79, 40.0, 41.0, 88), CanonicalNote(40, 40.0, 41.0, 84)],
            ),
        ]
        res_sym_str = consolidate_voice_leading_hops(sym_str, stem_role="strings")
        snames = {t.name for t in res_sym_str}
        self.assertNotIn("string ensemble", snames)
        self.assertEqual(snames, {"violin", "viola", "cello", "contrabass"})

        pop_str = [
            CanonicalTrack(name="string ensemble", program=48, role="strings", notes=[CanonicalNote(64, i * 0.4, i * 0.4 + 0.3, 88) for i in range(160)]),
            CanonicalTrack(name="viola", program=41, role="strings", notes=[CanonicalNote(60, 10.0 + i * 0.5, 10.3 + i * 0.5, 82) for i in range(18)]),
            CanonicalTrack(name="cello", program=42, role="strings", notes=[CanonicalNote(48, 20.0 + i * 0.5, 20.3 + i * 0.5, 82) for i in range(18)]),
        ]
        res_pop_str = consolidate_voice_leading_hops(pop_str, stem_role="strings")
        self.assertEqual([t.name for t in res_pop_str], ["string ensemble"])
        self.assertGreaterEqual(len(res_pop_str[0].notes), 190)

        # 3) Bass 单轨音色锁定：无复调 5s 切换合并为 1 条主贝斯轨
        tr_eb = CanonicalTrack(name="electric bass", program=33, role="bass", notes=[CanonicalNote(40, i * 0.5, i * 0.5 + 0.35, 92) for i in range(60)])
        tr_ab = CanonicalTrack(name="acoustic bass", program=32, role="bass", notes=[CanonicalNote(43, 35.0 + i * 0.5, 35.35 + i * 0.5, 88) for i in range(15)])
        res_bass = consolidate_voice_leading_hops([tr_eb, tr_ab], stem_role="bass")
        self.assertEqual([t.name for t in res_bass], ["electric bass"])
        self.assertEqual(len(res_bass[0].notes), 75)

        # 4) 同子家族微碎片收敛（铜管碎片归入圆号，木管碎片归入长笛，绝不跨铜/木家族）
        tr_fl_big = CanonicalTrack(name="flutes", program=73, role="wind", notes=[CanonicalNote(76, i * 0.3, i * 0.3 + 0.25, 90) for i in range(160)])
        tr_eh_tiny = CanonicalTrack(name="english horn", program=69, role="wind", notes=[CanonicalNote(67, 50.0 + i * 0.5, 50.3 + i * 0.5, 84) for i in range(14)])
        tr_hn_big = CanonicalTrack(name="french horn", program=60, role="wind", notes=[CanonicalNote(57, i * 0.3, i * 0.3 + 0.25, 90) for i in range(150)])
        tr_tp_tiny = CanonicalTrack(name="trumpet", program=56, role="wind", notes=[CanonicalNote(69, 60.0 + i * 0.5, 60.3 + i * 0.5, 88) for i in range(16)])
        res_wconv = consolidate_voice_leading_hops([tr_fl_big, tr_eh_tiny, tr_hn_big, tr_tp_tiny], stem_role="wind")
        self.assertEqual({t.name for t in res_wconv}, {"flutes", "french horn"})

        # 5) sanitize_track_notes 必须完整保留 default_muted 与 aux_reason
        tr_muted = CanonicalTrack(
            name="acoustic guitar",
            program=24,
            role="guitar",
            notes=[CanonicalNote(60, 1.0, 1.5, 70)],
            default_muted=True,
            aux_reason="极弱串音/伴随轨",
        )
        san = sanitize_track_notes(tr_muted)
        self.assertTrue(san.default_muted)
        self.assertEqual(san.aux_reason, "极弱串音/伴随轨")

        # 6) 高清免费音源目录完整性检查（全项目仅保留 MuseScore 38M / SGM 528M / Orpheus 1.2G 三档）
        self.assertEqual(
            SOUNDFONT_MODEL_ORDER,
            ("musescore_general_sf3", "sgm_yamaha_grand_sf2", "orpheus_hd_sf2"),
        )
        for sf_id in ("musescore_general_sf3", "sgm_yamaha_grand_sf2", "orpheus_hd_sf2"):
            self.assertIn(sf_id, MODEL_SPECS)
            self.assertIn(sf_id, SOUNDFONT_CARD_GROUPS[0].variant_ids)

    def test_muscriptor_decoupled_unbiased_decoding_and_mix_relative_agc(self) -> None:
        """验证 MuScriptor 解耦无偏解码（多乐器候选池禁正向催眠、保家族硬掩码）与混音相对软 AGC。"""
        import numpy as np
        import torch
        from core.midi_pipeline import _iter_muscriptor_events_guarded, _prepare_muscriptor_audio_agc

        sr = 16000
        t3 = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)

        # 1) 混音相对软 AGC：
        #    前半 3s：独奏轻柔长笛（wind=-32dB, mix=-30dB，差仅 2dB -> 应大幅托举 >+10dB）
        #    后半 3s：全奏高潮串音（wind=-32dB, mix=-8dB，差 24dB -> 应拒绝拉响，维持原低电平）
        quiet_tone = (0.035 * np.sin(2.0 * np.pi * 880.0 * t3)).astype(np.float32)
        loud_mix = (0.56 * np.sin(2.0 * np.pi * 440.0 * t3)).astype(np.float32)
        solo_mix = (0.044 * np.sin(2.0 * np.pi * 880.0 * t3)).astype(np.float32)

        wind_wave = np.concatenate([quiet_tone, quiet_tone])
        mix_wave = np.concatenate([solo_mix, loud_mix])

        agc_wind = _prepare_muscriptor_audio_agc(wind_wave, target_profile="wind", mix_wave_16k=mix_wave)
        in_db = 20.0 * np.log10(float(np.sqrt(np.mean(quiet_tone ** 2))) + 1e-9)
        solo_out_db = 20.0 * np.log10(float(np.sqrt(np.mean(agc_wind[4000 : sr * 3 - 4000] ** 2))) + 1e-9)
        bleed_out_db = 20.0 * np.log10(float(np.sqrt(np.mean(agc_wind[sr * 3 + 8000 :] ** 2))) + 1e-9)
        self.assertGreater(solo_out_db, in_db + 10.0)   # 真实轻柔独奏正常抬升
        self.assertLess(bleed_out_db, in_db + 2.5)      # 落后全混 24 dB 的高潮串音绝不强行放大

        # 前景核心轨（Strings）即使落后全混也不触发次级轨串音压抑
        agc_str = _prepare_muscriptor_audio_agc(wind_wave, target_profile="strings", mix_wave_16k=mix_wave)
        str_second_db = 20.0 * np.log10(float(np.sqrt(np.mean(agc_str[sr * 3 + 8000 :] ** 2))) + 1e-9)
        self.assertGreater(str_second_db, in_db + 10.0)

        # 2) 解耦无偏解码验证（用轻量桩模型拦截 _build_conditions 与 forbidden_token_ids 调用实参）
        recorded_cond_groups = []
        recorded_forbidden = []

        class _FakeTokenizer:
            eos_id = 1
            frame_rate = 100
            _vocab = None

            def forbidden_token_ids(self, names):
                recorded_forbidden.append(list(names))
                return [99, 100]

            def tie_section_token_ids(self, open_keys):
                return []

        class _FakeLM:
            def generate(self, *, prompt, conditions, forbidden_tokens=None, **kwargs):
                yield torch.tensor([1])  # 立即输出 EOS

        class _FakeMuscModel:
            _device = torch.device("cpu")
            _tokenizer = _FakeTokenizer()
            _model = _FakeLM()

            def _build_conditions(self, chunk_t, inst_group):
                recorded_cond_groups.append(inst_group)
                return ["cond"]

            def _instrument_for_program(self, prog):
                return "flutes"

        fake_m = _FakeMuscModel()
        sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t3)).astype(np.float32)

        with mock.patch(
            "muscriptor.events.decode_model_tokens",
            side_effect=lambda stream, *_a, **_kw: iter(() if list(stream) else ()),
        ):
            # 多乐器候选池（len > 1）：必须 inst_group=None（零正向催眠），但保留 forbidden_tokens（家族掩码）
            list(
                _iter_muscriptor_events_guarded(
                    fake_m,
                    sig,
                    sig,
                    instruments=["flutes", "oboe", "trumpet"],
                    use_prelude_forcing=True,
                )
            )
            self.assertEqual(recorded_cond_groups[-1], None)
            self.assertEqual(recorded_forbidden[-1], ["flutes", "oboe", "trumpet"])

            # 单一确切乐器轨（len == 1）：允许同时传正向条件与词表掩码
            list(
                _iter_muscriptor_events_guarded(
                    fake_m,
                    sig,
                    sig,
                    instruments=["voice"],
                    use_prelude_forcing=True,
                )
            )
            self.assertIsNotNone(recorded_cond_groups[-1])
            self.assertEqual(recorded_forbidden[-1], ["voice"])

            attempted_sizes = []

            def generate_with_memory_limit(*, conditions, **kwargs):
                attempted_sizes.append(len(conditions))
                if len(conditions) > 1:
                    raise torch.cuda.OutOfMemoryError("模拟批量显存不足")
                yield torch.tensor([1])

            two_chunks = np.tile(sig, 3)
            with (
                mock.patch.object(fake_m._model, "generate", side_effect=generate_with_memory_limit),
                mock.patch("torch.cuda.empty_cache") as empty_cache,
            ):
                list(
                    _iter_muscriptor_events_guarded(
                        fake_m, two_chunks, two_chunks, use_prelude_forcing=False, batch_size=2,
                    )
                )
            self.assertEqual(attempted_sizes, [2, 1, 1])
            empty_cache.assert_called_once()


class WindowsLongPathProtectionTests(unittest.TestCase):
    """验证 Windows MAX_PATH 路径预算截断、短名暂存、输入硬链接与写入错误透传。"""

    def test_fit_song_stem_preserves_short_and_hashes_long(self) -> None:
        from core.pipeline import _fit_song_stem

        short_out = Path("C:/short/output")
        self.assertEqual(
            _fit_song_stem(short_out, "青花瓷", force_limit=True),
            "青花瓷",
        )

        # 精确还原真实故障目录与 84 字符对象存储歌名
        long_out = Path(r"C:\Users\37951\Downloads\MusicToIdea-main\MusicToIdea-main\output")
        raw_a = "obj_wo3DlMOGwrbDjj7DisKw_13128913941_73e2_6169_2f67_od904881c2caedfec6801086f52b0c86"
        raw_b = "obj_wo3DlMOGwrbDjj7DisKw_13128913941_73e2_6169_2f67_od904881c2caedfec6801086f52b0c99"
        fit_a = _fit_song_stem(long_out, raw_a, reserved_rel_len=36, force_limit=True)
        fit_b = _fit_song_stem(long_out, raw_b, reserved_rel_len=36, force_limit=True)

        self.assertLess(len(fit_a), len(raw_a))
        self.assertNotEqual(fit_a, fit_b)
        self.assertEqual(fit_a, _fit_song_stem(long_out, raw_a, reserved_rel_len=36, force_limit=True))

        worst = f"{long_out}\\{fit_a}\\midi\\{fit_a}_(Instrumental_Merged).flac"
        self.assertLessEqual(len(worst), 240)

        # 截断后不得留下尾部空格或点号
        spaced = ("a" * 60) + " . " + ("b" * 60)
        fit_spaced = _fit_song_stem(long_out, spaced, reserved_rel_len=36, force_limit=True)
        prefix = fit_spaced.rsplit("_", 1)[0]
        self.assertEqual(prefix, prefix.rstrip(" ."))

        # 输出目录本身过长时早失败并给出清晰中文提示
        too_deep = Path("C:/" + "/".join(["nested_folder"] * 15))
        with self.assertRaises(ValueError) as ctx:
            _fit_song_stem(too_deep, "song", force_limit=True)
        self.assertIn("输出目录路径过长", str(ctx.exception))

    def test_run_batch_short_stage_and_safe_stem(self) -> None:
        from core.pipeline import _STAGE_ROOT_NAME, _fit_song_stem
        from core.midi_editor_service import find_matching_reference_audio

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            out_dir = root / "Downloads" / "MusicToIdea-main" / "MusicToIdea-main" / "output"
            raw_stem = "obj_wo3DlMOGwrbDjj7DisKw_13128913941_73e2_6169_2f67_od904881c2caedfec6801086f52b0c86"
            song = root / f"{raw_stem}.wav"
            song.write_bytes(b"RIFFdemo")

            observed_stage_files = []

            def fake_step(*, model_id, input_file, target_dir, output_format, custom_output_names, **kwargs):
                target_dir.mkdir(parents=True, exist_ok=True)
                res = {}
                for stem_base in custom_output_names.values():
                    p = target_dir / f"{stem_base}.{output_format.lower()}"
                    p.write_bytes(b"audio")
                    observed_stage_files.append((model_id, p))
                    res[stem_base] = p
                return res

            runner = SeparationRunner(root, mdir)
            cfg = SeparationConfig(
                mode_id="six_stem_hybrid",
                input_files=(song,),
                output_dir=out_dir,
                output_format="WAV",
                hybrid_strategy="parallel",
            )

            expected_stem = _fit_song_stem(out_dir, raw_stem, reserved_rel_len=36, force_limit=True)
            with (
                mock.patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
            ):
                results = runner.run_batch(cfg, log_cb=lambda _m: None)

            self.assertEqual(len(results), 1)
            res = results[0]
            self.assertEqual(res.input_file, song)
            self.assertEqual(res.track_output_dir.name, expected_stem)
            self.assertFalse((out_dir / _STAGE_ROOT_NAME).exists())

            stage_names = {p.name for _, p in observed_stage_files}
            self.assertIn("vocals.wav", stage_names)
            self.assertIn("inst.wav", stage_names)
            self.assertIn("piano.wav", stage_names)
            self.assertNotIn(f"{raw_stem}_(Instrumental).wav", stage_names)

            for out_file in res.generated_files:
                self.assertTrue(out_file.name.startswith(f"{expected_stem}_("))
                if os.name == "nt":
                    self.assertLessEqual(len(str(out_file.resolve())), 240)

            # 统一 safe_stem 下，MIDI 伴奏自动配对逻辑保持无缝兼容
            fake_midi = res.track_output_dir / "midi" / f"{expected_stem}_(Piano).mid"
            fake_midi.parent.mkdir(parents=True, exist_ok=True)
            fake_midi.write_bytes(b"MThd")
            matched = find_matching_reference_audio(fake_midi)
            self.assertEqual(matched, res.track_output_dir / f"{expected_stem}_(Piano).wav")

    def test_run_midi_batch_short_stage_and_cleanup(self) -> None:
        from core.pipeline import DirectMidiConfig, _STAGE_ROOT_NAME, _fit_song_stem

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            out_dir = root / "Downloads" / "MusicToIdea-main" / "MusicToIdea-main" / "output"
            raw_stem = "obj_wo3DlMOGwrbDjj7DisKw_13128913941_73e2_6169_2f67_od904881c2caedfec6801086f52b0c86"
            song = root / f"{raw_stem}.wav"
            song.write_bytes(b"RIFFdemo")

            observed_names = []

            def fake_step(*, model_id, target_dir, output_format, custom_output_names, **kwargs):
                target_dir.mkdir(parents=True, exist_ok=True)
                out = {}
                for stem_base in custom_output_names.values():
                    p = target_dir / f"{stem_base}.{output_format.lower()}"
                    p.write_bytes(b"audio")
                    observed_names.append(p.name)
                    out[stem_base] = p
                return out

            def fake_transcribe(*, audio_path, stem_role, out_midi_path, **kwargs):
                Path(out_midi_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_midi_path).write_bytes(b"MThd")
                return Path(out_midi_path)

            runner = SeparationRunner(root, mdir)
            cfg = DirectMidiConfig(
                input_files=(song,),
                output_dir=out_dir,
                target_profile="auto",
                keep_separated_stems=False,
            )
            expected_stem = _fit_song_stem(out_dir, raw_stem, reserved_rel_len=32, force_limit=True)

            with (
                mock.patch("core.pipeline.get_missing_models_for_direct_midi", return_value=[]),
                mock.patch("core.pipeline.auto_register_models"),
                mock.patch("core.pipeline.configure_ffmpeg_env", return_value=None),
                mock.patch("core.pipeline.estimate_audio_master_tempo", return_value=None),
                mock.patch("core.pipeline.transcribe_stem_to_midi", side_effect=fake_transcribe),
                mock.patch("core.pipeline.merge_midi_files", return_value=None),
                mock.patch.object(runner, "_run_model_step", side_effect=fake_step),
            ):
                results = runner.run_direct_midi_batch(cfg, log_cb=lambda _m: None)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].track_output_dir.name, expected_stem)
            self.assertIn("vocals.wav", observed_names)
            self.assertIn("inst.wav", observed_names)
            self.assertIn("piano.wav", observed_names)
            self.assertFalse((out_dir / _STAGE_ROOT_NAME).exists())
            if os.name == "nt":
                for p in results[0].generated_files:
                    self.assertLessEqual(len(str(p.resolve())), 240)

    def test_short_input_alias_and_subroformer_write_error_no_fallback(self) -> None:
        from core.pipeline import _cleanup_stage_dir, _make_stage_dir, _prepare_short_input_path
        from core.subroformer import SubRoformerWriteError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "long_source.wav"
            src.write_bytes(b"RIFFpayload")
            stage_dir, tmp_root = _make_stage_dir(root / "output")

            alias = _prepare_short_input_path(src, stage_dir, lambda _m: None, threshold=5, force_check=True)
            self.assertNotEqual(alias, src)
            self.assertEqual(alias.parent, stage_dir)
            self.assertEqual(alias.suffix, ".wav")
            self.assertEqual(alias.read_bytes(), b"RIFFpayload")
            _cleanup_stage_dir(stage_dir, tmp_root)
            self.assertFalse(tmp_root.exists())

            # 写入错误不得回退重跑 leap_xe（即使 leap_xe 已就绪）
            mdir = root / "models"
            mdir.mkdir()
            runner = SeparationRunner(root, mdir)
            leap_status = mock.Mock(is_ready=True, ckpt_path=mdir / "leap.ckpt")
            sub_status = mock.Mock(is_ready=True, ckpt_path=mdir / "sub.safetensors")

            def fake_status(mid, _mdir):
                return sub_status if mid == "subroformer_base" else leap_status

            with (
                mock.patch("core.subroformer.separate", side_effect=SubRoformerWriteError("写入失败")),
                mock.patch("core.pipeline.get_model_status", side_effect=fake_status),
                mock.patch.object(runner, "_run_separator_process") as run_cli,
            ):
                with self.assertRaises(SubRoformerWriteError):
                    runner._run_model_step(
                        model_id="subroformer_base",
                        input_file=src,
                        target_dir=root / "stage",
                        output_format="WAV",
                        overlap=2,
                        use_autocast=False,
                        low_vram_mode=False,
                        segment_size_override=0,
                        custom_output_names={"vocals": "vocals", "other": "inst"},
                        log_cb=lambda _m: None,
                    )
                run_cli.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
