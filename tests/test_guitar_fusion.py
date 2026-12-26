"""联合转谱中电吉他误归的正例与保护条件。"""

import unittest
from dataclasses import replace

from core.midi.guitar_fusion import reconnect_guitar, restore_high_guitar
from core.midi.instrumentation import Palette
from core.midi.schema import CanonicalNote as Note, CanonicalTrack as Track


class GuitarFusionTests(unittest.TestCase):
    def setUp(self):
        self.notes = [Note(48 + i % 6, i / 4, i / 4 + .2) for i in range(48)]
        self.guide = Track("电吉他", 26, notes=self.notes)
        self.bass = Track("贝斯", 33, notes=self.notes, role="bass")
        self.pad = Track("合成器", 89, notes=self.notes[:16] + [Note(70, 6., 7.)])

    def test_preserves_independent_layer_and_parks_only_doubles(self):
        guide = [self.guide, Track("铺底", 89, notes=self.notes[:2])]
        (guitar, pad), held = restore_high_guitar(
            [self.bass, self.pad], self.notes, guide, Palette())
        self.assertEqual((guitar.program, guitar.notes), (26, self.notes))
        self.assertEqual(pad.notes, self.notes[:2] + self.pad.notes[-1:])
        self.assertEqual([n["start"] for n in held], [n.start for n in self.notes[2:16]])
        self.assertTrue(all(n["reason"] == "guitar_double" for n in held))

    def test_real_bass_controls_and_ambiguous_evidence_block_reassignment(self):
        low = replace(self.bass, notes=[*self.notes, Note(38, 12, 13)])
        for bass, pad, guide, palette in (
            (low, self.pad, [self.guide], Palette()),
            (self.bass, self.pad, [self.guide, self.bass], Palette()),
            (self.bass, self.pad, [self.guide], Palette("family", ("吉他", "贝斯"))),
            (self.bass, self.pad, [self.guide], Palette("exact", (26, 33))),
            (self.bass, replace(self.pad, pitch_bends=[(.1, 12)]), [self.guide], Palette()),
            (self.bass, replace(self.pad, notes=self.notes[:16]), [self.guide], Palette()),
        ):
            ts = [bass, pad]
            self.assertEqual(restore_high_guitar(ts, self.notes, guide, palette), (ts, []))

    def test_rejoin_only_across_verified_boundary(self):
        first = replace(self.guide, notes=self.notes[:24])
        second = Track("电钢琴", 2, notes=self.notes[24:])
        acoustic = Track("木吉他", 24, role="guitar", notes=[Note(52, .3, .8)])
        ts = [first, second, acoustic]
        merged, kept = reconnect_guitar(ts, self.notes, [self.guide], Palette())
        self.assertEqual(merged, self.guide)
        self.assertIs(kept, acoustic)
        for tracks, guide in (
            (ts, [self.guide, second]),
            ([first, replace(second, role="piano")], [self.guide]),
            ([first, replace(second, notes=self.notes[18:])], [self.guide]),
        ):
            self.assertIs(reconnect_guitar(tracks, self.notes, guide, Palette()), tracks)
