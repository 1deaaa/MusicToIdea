"""跨来源起音匹配不应破坏齐奏、重击或原始分轨。"""

import unittest
from unittest.mock import Mock

from core.midi.recovery import recover_missing
from core.midi.schema import CanonicalNote, CanonicalTrack


def track(*times, pitch=60, **opts):
    return CanonicalTrack("Test", notes=[CanonicalNote(pitch, t, t + 0.5) for t in times], **opts)


class RecoveryTests(unittest.TestCase):
    def test_repeated_attacks_and_silent_stems(self):
        stems = [track(0, 0.2, 0.4, 1), track(0.21), track(2, default_muted=True), track(3, is_drum=True)]
        active = [track(0)]
        out = recover_missing(stems, active, lambda: [(60, x) for x in (0, 0.22, 0.4, 2, 3)])
        self.assertEqual([n.start for n in out[-1].notes], [0.2, 0.4])
        self.assertEqual(out[-1].notes[0].end, 0.4)
        self.assertEqual(stems[0].notes[1].end, 0.7)
        self.assertEqual(len(active), 1)

    def test_octave_requires_local_repetition(self):
        result = recover_missing([track(1, 2, 3, 9)], [], lambda: [(60, 1), (72, 2), (60, 3), (72, 9)])
        self.assertEqual([n.start for n in result[0].notes], [1, 2, 3])

    def test_no_work_and_full_channels(self):
        infer = Mock()
        stems = [track(1)]
        self.assertEqual(recover_missing(stems, stems, infer), stems)
        self.assertEqual(len(recover_missing(stems, [track(2)] * 15, infer)), 15)
        infer.assert_not_called()
