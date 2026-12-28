"""联合声部复核中补音的轨道选择。"""

import unittest

import numpy as np

from core.midi.recovery import PitchTimeline
from core.midi.schema import CanonicalNote
from core.midi.voice_review.orchestral import _guide_gaps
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


class OrchestraGapTests(unittest.TestCase):
    def test_conflicts_long_tails_and_repeated_partials(self):
        # 第一个候选紧接已由钢琴承接的乐句，第二个已有跨窗延音。
        pitches = [60, 61, 64, 64, 64, 64, 67, 69, 71]
        candidates = np.array([[2. * i, p, 2. * i + .3, 40, 1, 80]
                               for i, p in enumerate(pitches)])
        line = np.vstack(([0.4, 62, .6, 40, 1, 80], candidates))
        main = np.array([[0.4, 62, .6, 0, 0, 80]])
        scores = np.zeros((len(pitches), 16))
        scores[:, 5] = .9
        scores[-1, 5] = .2
        occupied = PitchTimeline([CanonicalNote(61, .1, 2.1)])
        extra = list(_guide_gaps(main, line, candidates, scores, occupied))
        self.assertEqual([(f, n.pitch) for f, n in extra], [(5, 67), (5, 69)])
        self.assertTrue(all(n.velocity < 80 for _, n in extra))
        scores[:, 8] = .95
        self.assertEqual(list(_guide_gaps(main, line, candidates, scores, occupied)), [])
