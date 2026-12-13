"""律动跟随的和弦、弱拍、装饰音及边界回归。"""

import unittest

from core.m2i.operations import validate
from core.m2i.patcher import apply_score_patch
from core.midi.schema import CanonicalNote as Note, CanonicalTrack, MasterTempoGrid


class GrooveTest(unittest.TestCase):
    def apply(self, notes, guides, **options):
        tracks = [CanonicalTrack("和弦", notes=notes), CanonicalTrack("参考", notes=guides)]
        op = dict(op="match_groove", track=0, bars="1", reference_track=1, **options)
        return apply_score_patch(tracks, MasterTempoGrid(), [op])

    def test_same_chord_offset_and_unmatched_note(self):
        notes = [Note(60, 0.5, 0.8, 90), Note(64, 0.506, 0.706, 75), Note(67, 1, 1.9)]
        result = self.apply(notes, [Note(40, 0.54, 0.62)], strength=0.5)
        self.assertEqual(len(result.note_delta), 2)
        report = result.op_results[0].metrics
        self.assertEqual((report["matched"], report["groups"]), (1, 2))
        self.assertEqual((report["median_lag_ms"], report["median_abs_after_ms"]), (-40, 20))
        a, b, c = result.tracks[0].notes
        self.assertAlmostEqual(a.start, 0.52)
        self.assertAlmostEqual(b.start - a.start, 0.006)
        self.assertAlmostEqual(b.end - b.start, 0.2)
        self.assertEqual((a.velocity, b.velocity), (90, 75))
        self.assertEqual(c, notes[2])
        self.assertEqual(notes[0].start, 0.5)

    def test_ambiguous_flams_and_overlap(self):
        notes = [Note(60, 0.48, 0.49), Note(60, 0.52, 0.65)]
        self.assertFalse(self.apply(notes, [Note(42, 0.5, 0.6)]).note_delta)
        tight = [Note(60, 0.3, 0.499), Note(60, 0.5, 0.72)]
        self.assertFalse(self.apply(tight, [Note(42, 0.47, 0.5)]).note_delta)
        loose = [Note(60, 0.3, 0.48), Note(60, 0.5, 0.72)]
        a, b = self.apply(loose, [Note(42, 0.47, 0.5)], strength=1).tracks[0].notes
        self.assertLess(a.end, b.start)
        self.assertLess(b.start, 0.5)

    def test_dynamic_transfer_is_optional_and_relative(self):
        notes = [Note(60, 0, 0.4), Note(60, 0.5, 0.7)]
        guides = [Note(42, 0.03, 0.1, 50), Note(42, 0.51, 0.6, 90)]
        result = self.apply(notes, guides, strength=0, velocity_strength=0.5)
        self.assertEqual([(n.start, n.velocity) for n in result.tracks[0].notes], [(0, 72), (0.5, 88)])

    def test_scope_and_invalid_options(self):
        op = dict(op="match_groove", track=0, reference_track=1)
        for invalid in ({}, dict(window_ms=999, selection=True), dict(bars="1", velocity_strength=-1),
                        dict(bars="1", reference_drum="other")):
            with self.assertRaises(ValueError):
                validate({**op, **invalid})
