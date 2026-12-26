"""合成器主奏和铺底的归轨边界。"""

import unittest
from dataclasses import replace

from core.midi.instrumentation import Palette
from core.midi.schema import CanonicalCC, CanonicalNote as Note, CanonicalTrack as Track
from core.midi.synth_fusion import restore_synth_parts


class SynthFusionTests(unittest.TestCase):
    def setUp(self):
        self.lead = Track("主奏", 80, notes=[Note(60 + i % 3, i, i + .3, 91) for i in range(20)])
        self.pad = Track("铺底", 88, notes=[Note(72 + i % 3, i, i + .7, 57) for i in range(20)])
        self.guide = [self.lead, self.pad]
        self.mix = self.lead.notes + self.pad.notes
        self.choir = Track("合唱", 52, notes=list(self.mix))

    def test_split_preserves_notes_and_protects_ambiguous_unison(self):
        middle = Note(60, 1.5, 1.8, 48)
        both = self.lead.notes[6]
        guide = [self.lead, replace(self.pad, notes=self.pad.notes + [both])]
        extra = Track("补音", 52, notes=[middle], role="recovered")
        human = replace(self.choir, role="vocals")
        tracks = [self.choir, extra, human]
        result = restore_synth_parts(tracks, self.mix, guide, Palette())
        self.assertEqual(result[0].notes, [both])
        self.assertIs(result[1], human)
        self.assertEqual([t.program for t in result], [52, 52, 81, 89])
        self.assertIn(middle, result[2].notes)
        self.assertEqual(result[2].control_changes, [CanonicalCC(7, 75, 0.)])
        self.assertCountEqual([id(n) for t in tracks for n in t.notes],
                              [id(n) for t in result for n in t.notes])
        self.assertIs(restore_synth_parts(result, self.mix, guide, Palette()), result)

    def test_leave_uncertain_or_protected_sources_alone(self):
        for source in (replace(self.choir, default_muted=True), replace(self.choir, role="vocals"),
                       replace(self.choir, pitch_bends=[(1., 25)]),
                       replace(self.choir, control_changes=[CanonicalCC(11, 80, 0.)])):
            tracks = [source]
            self.assertIs(restore_synth_parts(tracks, self.mix, self.guide, Palette()), tracks)
        tracks = [self.choir]
        for guide, mix, palette in (([self.lead], self.mix, Palette()),
                                    (self.guide + [self.choir], self.mix, Palette()),
                                    (self.guide, self.lead.notes, Palette()),
                                    (self.guide, self.mix, Palette("exact", (52,))),
                                    (self.guide, self.mix, Palette("family", ("弦乐",)))):
            self.assertIs(restore_synth_parts(tracks, mix, guide, palette), tracks)

    def test_abort_on_same_key_overlap_between_tracks(self):
        extra = Track("补音", 52, notes=[Note(60, 2.9, 3.1)], role="recovered")
        tracks = [self.choir, extra]
        self.assertIs(restore_synth_parts(tracks, self.mix, self.guide, Palette()), tracks)
