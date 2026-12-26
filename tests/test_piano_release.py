"""钢琴提前松键、连续断奏和同键重击保护。"""

import unittest
from dataclasses import replace

import numpy as np

from core.midi.instrumentation import Palette
from core.midi.piano_release import repair_piano_releases
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


class PianoReleaseTests(unittest.TestCase):
    def setUp(self):
        notes = [CanonicalNote(69, i * .5, i * .5 + .25, 76) for i in range(16)]
        self.guide = CanonicalTrack("钢琴", notes=notes)
        shortened = [replace(n, end=n.start + .05) if i == 6 else n for i, n in enumerate(notes)]
        self.source = CanonicalTrack("专轨", role="piano", notes=shortened)
        self.wave = np.sin(2 * np.pi * 440 * np.arange(8 * 16000) / 16000)

    def repair(self, source, wave=None, palette=Palette()):
        def load():
            self.assertIsNotNone(wave, "无合格音符时不应加载分轨")
            return wave

        return repair_piano_releases([source], self.guide.notes, [self.guide], palette, load)[0]

    def test_resonance_required(self):
        self.assertEqual(self.repair(self.source, self.wave).notes, self.guide.notes)
        self.assertAlmostEqual(self.source.notes[6].end, 3.05)
        self.wave[int(3.05 * 16000):int(3.4 * 16000)] = 0
        self.assertIs(self.repair(self.source, self.wave), self.source)

    def test_protect_expression_and_repeated_attacks(self):
        notes = self.source.notes
        for part in (
            replace(self.source, notes=[replace(n, end=n.start + .05) for n in notes]),
            replace(self.source, notes=notes + [CanonicalNote(69, 3.2, 3.3)]),
            replace(self.source, control_changes=[CanonicalCC(64, 127, 0)]),
            replace(self.source, control_changes=[CanonicalCC(67, 127, 3.1)]),
            replace(self.source, pitch_bends=[(3., 120)]),
            replace(self.source, default_muted=True),
        ):
            self.assertIs(self.repair(part), part)
        self.assertIs(self.repair(self.source, palette=Palette("exact", (0,))), self.source)
