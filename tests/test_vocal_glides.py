"""主唱滑入只影响有独立音高依据的音头。"""

import unittest
from unittest.mock import patch

import numpy as np

from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.vocal_glides import _pitch, onset_bends, restore_vocal_glides


class VocalGlideTests(unittest.TestCase):
    def setUp(self):
        self.note = CanonicalNote(69, 0, .4)
        self.time = np.arange(30) * .016
        self.pitch = 69 - np.maximum(0, 1 - self.time / .15)

    def bends(self, *others, confidence=1.):
        return onset_bends([self.note, *others], self.time, self.pitch,
                           np.full(30, confidence), np.full(30, -12.))

    def test_returns_to_pitch_before_later_harmony(self):
        bends = self.bends(CanonicalNote(65, .25, .4))
        self.assertLess(bends[0][1], -2000)
        self.assertLess(bends[-1][0], .23)
        self.assertEqual(bends[-1][1], 0)

    def test_abstains_on_chord_uncertain_pitch_and_vibrato(self):
        self.assertFalse(self.bends(CanonicalNote(65, .1, .5)))
        self.assertFalse(self.bends(confidence=.5))
        self.pitch = 69 + .9 * np.sin(self.time * 40)
        self.assertFalse(self.bends())

    def test_preserves_existing_automation(self):
        tracks = [CanonicalTrack("Vocals (GAME)", role="vocals",
                                 notes=[self.note], pitch_bends=[(.1, 800)])]
        with patch("soundfile.read") as read:
            self.assertIs(restore_vocal_glides(tracks, {"vocals":"unused"}), tracks)
            read.assert_not_called()

    def test_bundled_model_on_flat_and_rising_pitch(self):
        t = np.arange(16000) / 16000
        for depth in (0, 1.5):
            # 提供前置上下文，避开文件边界的不确定帧。
            note = CanonicalNote(69, .16, .56)
            hz = 440 * 2 ** (-depth * np.clip(1-(t-note.start)/.15, 0, 1) / 12)
            phase = np.cumsum(hz) * (2*np.pi/16000)
            wave = sum(.4/h*np.sin(phase*h) for h in range(1, 6)).astype("float32")
            bends = onset_bends([note], *_pitch(wave))
            self.assertEqual(bool(bends), bool(depth))
