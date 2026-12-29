"""钢琴松键与拖尾校正，保护连续断奏和同键重击。"""

import unittest
from dataclasses import replace

import numpy as np

from core.midi.instrumentation import Palette
from core.midi.piano_release import apply_sustains, prepare_piano_releases, repair_piano_releases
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

    def test_partial_sustain_must_survive_without_a_second_attack(self):
        notes = list(self.source.notes)
        notes[6] = replace(notes[6], end=3.14)
        source = replace(self.source, notes=notes)
        # 单个延续的频率可能来自其他乐器。
        self.assertIs(self.repair(source, self.wave), source)
        wave = self.wave + .5 * np.sin(2 * np.pi * 880 * np.arange(len(self.wave)) / 16000)
        self.assertEqual(self.repair(source, wave).notes, self.guide.notes)
        loud = wave.copy()
        loud[round(3.27 * 16000):round(3.45 * 16000)] *= 3
        self.assertIs(self.repair(source, loud), source)
        notes[7] = replace(notes[7], start=3.23, end=3.32)
        repeated = replace(source, notes=notes)
        self.assertIs(self.repair(repeated), repeated)

    def test_apply_after_balance_respects_later_edits_and_new_attacks(self):
        notes = list(self.source.notes)
        notes[6] = replace(notes[6], end=3.14)
        wave = self.wave + .5 * np.sin(2 * np.pi * 880 * np.arange(len(self.wave)) / 16000)
        source = replace(self.source, notes=notes)
        before, pending = prepare_piano_releases(
            [source], self.guide.notes, [self.guide], Palette(), lambda: wave
        )
        self.assertIs(before[0], source)
        balanced = replace(source, notes=[replace(n, velocity=45) for n in notes])
        fixed = apply_sustains([balanced], pending)
        self.assertEqual(fixed[0].notes[6], replace(self.guide.notes[6], velocity=45))
        panned = replace(balanced, control_changes=[CanonicalCC(10, 53, 0)])
        self.assertEqual(apply_sustains([panned], pending), [replace(panned, notes=fixed[0].notes)])
        for cc in (CanonicalCC(64, 127, 0), CanonicalCC(67, 127, 3.18), CanonicalCC(10, 73, 3.1)):
            controlled = replace(panned, control_changes=[*panned.control_changes, cc])
            self.assertEqual(apply_sustains([controlled], pending), [controlled])
        self.assertEqual(apply_sustains([source, balanced], pending), [source, balanced])
        added = CanonicalTrack("补音", role="piano", notes=[CanonicalNote(69, 3.2, 3.3)])
        self.assertEqual(apply_sustains([source, added], pending), [source, added])
        edited = replace(source, notes=[replace(n, end=n.end + .01) for n in notes])
        self.assertEqual(apply_sustains([edited], pending), [edited])

    def test_moderate_decay_requires_repeated_staccato(self):
        source = replace(self.source, notes=list(self.guide.notes))
        for i in range(16):
            t = i * .5
            source.notes[i] = CanonicalNote(69, t, t + .4, 76)
            self.wave[round((t + .12) * 16000):round((t + .48) * 16000)] *= .32
            if i < 3:
                self.guide.notes[i] = replace(self.guide.notes[i], end=t + .12)
        self.assertIs(self.repair(source, self.wave), source)
        for i in range(3, 12):
            self.guide.notes[i] = replace(self.guide.notes[i], end=i * .5 + .12)
        fixed = self.repair(source, self.wave)
        self.assertEqual(fixed.notes[1:12], self.guide.notes[1:12])
        self.assertEqual(fixed.notes[12:], source.notes[12:])

    def test_shorten_only_when_body_and_tail_have_decayed(self):
        notes = list(self.guide.notes)
        for i in (2, 6, 9):
            notes[i] = replace(notes[i], end=notes[i].start + .46)
        source = replace(self.source, notes=notes)
        for i in (2, 9):
            start = i * 8000
            self.wave[start + 4160:start + 7680] = 0
        self.assertIs(self.repair(source, self.wave), source)
        for start, stop in ((3.26, 3.38), (3.38, 3.48)):
            wave = self.wave.copy()
            wave[round(start * 16000):round(stop * 16000)] = 0
            self.assertIs(self.repair(source, wave), source)
        self.wave[round(3.26 * 16000):round(3.48 * 16000)] = 0
        self.assertEqual(self.repair(source, self.wave).notes, self.guide.notes)
        self.assertEqual(source.notes[6].end, 3.46)

    def test_protect_long_chord_and_pedal_after_suggested_release(self):
        notes = list(self.guide.notes)
        notes[6] = replace(notes[6], end=3.46)
        pedal = replace(self.source, notes=notes, control_changes=[CanonicalCC(67, 127, 3.32)])
        self.assertIs(self.repair(pedal), pedal)
        notes[6] = replace(notes[6], end=3.95)
        long_note = replace(self.source, notes=notes)
        self.assertIs(self.repair(long_note), long_note)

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
