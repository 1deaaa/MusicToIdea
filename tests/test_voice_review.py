"""联合声部复核中补音的轨道选择。"""

import unittest

import numpy as np

from core.midi.voice_review.refine import _additions


class BrassAdditionTests(unittest.TestCase):
    def target(self, program, *, protect=True):
        # 补音恰好与长号同拍，窗口里另有两条小号。
        parts = np.array([[1., 50, 1.2, 57, 0, 80],
                          [2., 67, 2.2, 56, 1, 80],
                          [4., 72, 4.2, 56, 2, 80]])
        extra = np.array([[1., 70, 1.2, program, 3, 80]])
        note, = _additions(parts, extra, np.array([.8]), np.zeros(1), False,
                           protect_lines=protect)
        return note[3]

    def test_nearest_same_instrument_or_family_fallback(self):
        self.assertEqual(self.target(56), 1)
        self.assertEqual(self.target(58), 0)
        self.assertEqual(self.target(56, protect=False), 0)
