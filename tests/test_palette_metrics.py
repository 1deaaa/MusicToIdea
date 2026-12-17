"""检查配器评测是否误计真实换奏、齐奏和漏音。"""
import unittest

from core.midi.schema import CanonicalNote, CanonicalTrack
from scripts.palette_metrics import compare, held_changes, labels, links


def voice(gm, *notes):
    return CanonicalTrack("声部", gm, notes=[CanonicalNote(*n) for n in notes])


class PaletteMetricsTests(unittest.TestCase):
    def test_unison_handoff_and_omission(self):
        a, b, c = (60, 0, 1), (63, 1, 2), (64, 2, 3)
        ref = [voice(40, a, b), voice(60, c)]
        pairs = links(ref, float)
        self.assertEqual(len(pairs), 1)
        self.assertFalse(links([*ref, voice(73, b)], float))
        self.assertFalse(links([*ref, voice(40, b)], float))
        before = labels(pairs, [voice(40, a), voice(73, b)])
        missing = labels(pairs, [voice(40, a)])
        self.assertEqual(compare(pairs, before, missing)["共同可判"], 0)
        self.assertEqual(compare(pairs, before, missing)["消除"], 0)
        self.assertEqual(compare(pairs, before, labels(pairs, ref))["消除且正确"], 1)
        self.assertEqual(compare(pairs, before, labels(pairs, [voice(73, a, b)]))["消除且正确"], 0)

    def test_sustain(self):
        ref = [voice(40, (60, 0, 2))]
        switched = [voice(40, (60, 0, 1)), voice(56, (60, 1, 2))]
        counts, events = held_changes(ref, float, [switched, ref])
        self.assertEqual(counts["自动内部跳变"], 1)
        self.assertEqual(counts["锁定内部跳变"], 0)
        self.assertEqual(events[0]["时刻"], 1)
        self.assertEqual(held_changes(ref, float, [switched, switched[:1]])[1], [])
        self.assertEqual(held_changes(switched, float, [switched, switched])[1], [])
