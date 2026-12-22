"""MuScriptor 逐项加载的兼容性和权重完整性。"""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from core.midi.muscriptor_loader import _copy_weights, load_cpu


class LoaderTests(unittest.TestCase):
    def test_remapped_weights_and_shape_checks(self):
        model = torch.nn.Linear(2, 3)
        reader = Mock()
        stored = {"w": torch.ones(3, 2), "b": torch.arange(3.)}
        reader.keys.side_effect = stored.keys
        reader.get_tensor.side_effect = stored.__getitem__
        mapping = {"weight": "w", "bias": "b"}
        _copy_weights(model, reader, mapping)
        self.assertTrue(torch.equal(model.weight, stored["w"]))
        self.assertTrue(torch.equal(model.bias, stored["b"]))
        stored["w"] = torch.ones(1, 2)
        with self.assertRaisesRegex(ValueError, "形状"):
            _copy_weights(model, reader, mapping)
        stored["extra"] = torch.zeros(3)
        with self.assertRaisesRegex(ValueError, "名称"):
            _copy_weights(model, reader, mapping)

    def test_old_backend_only_falls_back_for_unsupported_option(self):
        from muscriptor import TranscriptionModel

        path = Path("model.safetensors")
        with patch.object(TranscriptionModel, "load_model") as upstream, \
                patch("safetensors.safe_open") as reader, patch("sys.platform", "win32"):
            reader.side_effect = TypeError("unexpected keyword argument 'backend'")
            self.assertIs(load_cpu(path, torch.float32), upstream.return_value)
            upstream.assert_called_once_with(weights_path=path, device="cpu", dtype=torch.float32)
            reader.side_effect = OSError("模型读取失败")
            with self.assertRaises(OSError):
                load_cpu(path, torch.float32)
