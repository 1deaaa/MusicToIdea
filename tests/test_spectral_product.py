"""模拟部分显卡拒绝复数批量乘法的情况。"""

import unittest
from unittest.mock import patch

import torch

from core.vendor.subroformer.frontend.subband.dsp.convolve import spectral_product


class SpectralProductTests(unittest.TestCase):
    def test_complex_reduction(self):
        x = torch.randn(2, 60, 257, dtype=torch.complex64)
        h = torch.randn(16, 60, 257, dtype=torch.complex64)
        expected = spectral_product(x, h)
        error = RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasCgemmStridedBatched")
        with patch.object(torch, "einsum", side_effect=error):
            torch.testing.assert_close(spectral_product(x, h), expected, atol=2e-5, rtol=1e-5)
        with patch.object(torch, "einsum", side_effect=RuntimeError("CUDA out of memory")):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                spectral_product(x, h)
