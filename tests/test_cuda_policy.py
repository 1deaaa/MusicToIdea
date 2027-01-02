"""无需实体显卡即可验证各代设备的精度分流。"""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from core import cuda_policy
from core.midi.dettato_runtime import dettato_device, engines, load_notes
from core.midi_pipeline import _resolve_muscriptor_dtype, _retry_muscriptor
from core.pipeline import detect_hardware_info, resolve_preset_parameters


class CudaPolicyTests(unittest.TestCase):
    def setUp(self):
        cuda_policy._kernel_works.cache_clear()
        self.addCleanup(cuda_policy._kernel_works.cache_clear)
        self.cuda = self.enterContext(patch.object(torch, "cuda", wraps=torch.cuda))
        self.cuda.is_available.return_value = True
        self.cuda.current_device.return_value = 0
        self.cuda.device.return_value = nullcontext()
        self.cuda.OutOfMemoryError = torch.OutOfMemoryError
        self.ones = self.enterContext(patch.object(torch, "ones"))
        self.ones.return_value.item.return_value = 1
        self.enterContext(patch("core.pipeline._detect_ort_cuda_ready", return_value=True))

    def test_generations(self):
        for name, major, minor, precision in (
            ("Maxwell", 5, 0, "FP32"), ("Maxwell", 5, 2, "FP32"),
            ("Pascal", 6, 1, "FP32"), ("Volta", 7, 0, "FP16"),
            ("Turing", 7, 5, "FP16"), ("Ampere", 8, 6, "BF16"),
            ("Ada", 8, 9, "BF16"), ("Hopper", 9, 0, "BF16"),
            ("Blackwell", 10, 0, "BF16"), ("Blackwell", 12, 0, "BF16"),
        ):
            with self.subTest(arch=name, minor=minor):
                self.cuda.get_device_properties.return_value = SimpleNamespace(
                    name=name, total_memory=8 * 1024**3, major=major, minor=minor
                )
                self.cuda.get_device_capability.return_value = major, minor
                self.cuda.is_bf16_supported.side_effect = lambda including_emulation=True: including_emulation or major >= 8
                hw = detect_hardware_info()
                self.assertEqual(hw.gpu_arch, name)
                self.assertEqual(hw.recommended_precision, precision)
                self.assertEqual(resolve_preset_parameters("balanced", hw)["precision"], precision)
                self.assertEqual(resolve_preset_parameters("low_vram", hw)["precision"],
                                 "FP16" if major >= 7 else "FP32")
                self.assertEqual(dettato_device(), "cuda")
                self.assertEqual(_resolve_muscriptor_dtype("BF16", "cuda"),
                                 {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}[precision])
                self.assertEqual(_resolve_muscriptor_dtype("FP32", "cuda"), torch.float32)

    def test_emulation_only(self):
        self.cuda.get_device_capability.return_value = (8, 6)
        self.cuda.is_bf16_supported.side_effect = lambda including_emulation=True: including_emulation
        self.assertEqual(cuda_policy.cuda_precision(), "FP16")
        self.assertEqual(dettato_device(), "cuda")
        self.cuda.is_bf16_supported.side_effect = None
        self.cuda.is_bf16_supported.return_value = False
        self.assertEqual(dettato_device(), "cuda")

    def test_dettato_legacy_adapter(self):
        from dettato.transcriber.model import LaneGRU
        from dettato.transcriber import Transcriber
        from dettato.grouper.core import Grouper

        for major in (5, 7, 8):
            self.cuda.get_device_capability.return_value = major, 0
            self.cuda.is_bf16_supported.return_value = True
            notes, groups, drums = engines("cuda")
            if major == 8:
                self.assertIs(notes, Transcriber)
                self.assertIs(groups, Grouper)
                continue
            with patch("torch.autocast") as cast:
                for method in (notes.windows, groups.predict):
                    method.__wrapped__.__globals__["_autocast"]("cuda")
                drums._autocast(SimpleNamespace(device="cuda"))
                self.assertEqual(cast.call_count, 3)
                cast.assert_called_with("cuda", dtype=torch.float16, enabled=major == 7)
            net = torch.nn.Sequential(LaneGRU(4, hidden=2))
            with patch.object(Transcriber, "__init__", return_value=None):
                load_notes(net, {}, "cuda")
            self.assertFalse(net[0].bf16)

    def test_incompatible_build(self):
        self.ones.side_effect = RuntimeError("no kernel image")
        with self.assertLogs("core.cuda_policy", level="WARNING"):
            self.assertFalse(detect_hardware_info().cuda_available)
        self.assertEqual(dettato_device(), "cpu")
        self.ones.assert_called_once()

    def test_muscriptor_precision_retries_stay_on_gpu(self):
        self.cuda.get_device_capability.return_value = (8, 6)
        self.cuda.is_bf16_supported.return_value = True
        attempts = []

        @_retry_muscriptor
        def infer(src, dst, *, device, precision):
            attempts.append((device, precision))
            if precision != "FP32":
                raise RuntimeError(f"not implemented for {precision}")
            return dst

        self.assertEqual(infer("in", "out"), "out")
        self.assertEqual(attempts, [("cuda", mode) for mode in ("BF16", "FP16", "FP32")])
        attempts.clear()
        self.cuda.get_device_capability.return_value = (7, 5)
        infer("in", "out")
        self.assertEqual(attempts, [("cuda", "FP16"), ("cuda", "FP32")])

    def test_muscriptor_oom_and_other_failures(self):
        self.cuda.get_device_capability.return_value = (7, 5)
        with patch("core.midi_pipeline._load_muscriptor_model") as infer:
            infer.side_effect = [torch.OutOfMemoryError(), "done"]
            self.assertEqual(_retry_muscriptor(infer)("in", "out"), "done")
            self.assertEqual(infer.call_args.kwargs["device"], "cpu")
            infer.side_effect = RuntimeError("权重损坏")
            with self.assertRaisesRegex(RuntimeError, "权重损坏"):
                _retry_muscriptor(infer)("in", "out")

    def test_cpu_and_transient_oom(self):
        self.cuda.is_available.return_value = False
        self.assertFalse(cuda_policy.cuda_ready())
        self.assertEqual(_retry_muscriptor(lambda src, dst, device: device)("in", "out"), "cpu")
        self.ones.assert_not_called()
        self.cuda.is_available.return_value = True
        self.ones.side_effect = torch.OutOfMemoryError()
        self.assertFalse(cuda_policy.cuda_ready())
        self.ones.side_effect = None
        self.assertTrue(cuda_policy.cuda_ready())
