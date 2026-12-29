"""主唱滑入与长音表情只影响有独立音高依据的单音区间。"""

import unittest
from unittest.mock import patch

import numpy as np

from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.vocal_glides import _pitch, onset_bends, performance_bends, restore_vocal_glides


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

    def test_long_note_keeps_onset_and_resets_before_harmony(self):
        t = np.arange(100) * .016
        pitch = 69 - np.maximum(0, 1 - t / .15) + .42 * np.sin(36 * np.maximum(t - .25, 0))
        notes = [CanonicalNote(69, 0, 1.45), CanonicalNote(65, .95, 1.5)]
        data = t, pitch, np.ones_like(t), np.full_like(t, -12.)
        onset = onset_bends(notes, *data)
        bends = performance_bends(notes, *data)
        self.assertTrue(onset)
        self.assertEqual(bends[:len(onset)], onset)
        tail = bends[len(onset):]
        self.assertGreater(len(tail), 12)
        self.assertEqual(tail[0][1], 0)
        self.assertEqual(tail[-1][1], 0)
        self.assertLess(tail[-1][0], .95)
        self.assertTrue(all(x[0] < y[0] for x, y in zip(bends, bends[1:])))

    def test_no_fabricated_motion_or_bridge_across_a_gap(self):
        t = np.arange(40) * .016
        notes = [CanonicalNote(69, 0, .58)]
        for delta in (.01 * np.sin(36 * t), np.full_like(t, .4), .5 * (t > .3)):
            self.assertFalse(performance_bends(
                notes, t, 69 + delta, np.ones_like(t), np.full_like(t, -12.)))
        self.assertFalse(performance_bends(
            notes, t, 69 + .4 * np.sin(36 * t), abs(t - .29) > .1, np.full_like(t, -12.)))

    def test_brief_rise_returns_to_pitch_without_touching_other_notes(self):
        t = np.arange(30) * .016
        note = CanonicalNote(69, 0, .22)
        pitch = 69 + .65 * np.exp(-((t - .08) / .034) ** 2)
        data = t, pitch, np.ones_like(t), np.full_like(t, -12.)
        points = performance_bends([note], *data)
        self.assertGreater(max(v for _, v in points), 1000)
        self.assertEqual(points[0][1], 0)
        self.assertEqual(points[-1][1], 0)
        self.assertLess(points[-1][0], note.end)
        self.assertFalse(performance_bends([note, CanonicalNote(72, .15, .3)], *data))
        self.assertFalse(performance_bends([note], t, pitch, abs(t - .08) > .02, data[-1]))

    def test_slow_scoop_limits_range_and_protects_preceding_release(self):
        t = np.arange(60) * .016
        note = CanonicalNote(69, .2, .54)
        pitch = 69 - 3 * np.clip((.52 - t) / .32, 0, 1)
        data = t, pitch, np.ones_like(t), np.full_like(t, -12.)
        alone = performance_bends([note], *data)
        self.assertEqual(alone[0][0], note.start)
        self.assertTrue(-8192 < alone[0][1] < -7000)
        self.assertEqual(alone[-1][1], 0)
        self.assertLess(alone[-1][0], .56)
        joined = performance_bends([CanonicalNote(66, 0, .2), note], *data)
        self.assertEqual(joined[0][1], 0)
        self.assertGreater(joined[0][0], note.start)
        self.assertGreater(joined[1][1], joined[2][1])
        self.assertGreater(joined[2][1], joined[3][1])
        self.assertLess(joined[4][1], -7000)
        self.assertEqual(joined[-1], alone[-1])
        self.assertFalse(performance_bends([CanonicalNote(66, 0, .3), note], *data))
        self.assertFalse(performance_bends([note, CanonicalNote(72, .35, .9)], *data))
        self.assertFalse(performance_bends([note], t, pitch, abs(t - .4) > .03, data[-1]))

    def test_connected_release_moves_toward_next_note_and_resets(self):
        t = np.arange(40) * .016
        pitch = 69 - np.clip((t - .08) / .12, 0, 1)
        first = CanonicalNote(69, 0., .20)
        data = t, pitch, np.ones_like(t), np.full_like(t, -10.)
        bends = performance_bends([first, CanonicalNote(68, .20, .4)], *data)
        self.assertLess(bends[-2][1], -2500)
        self.assertEqual(bends[-1], (.20, 0))
        for second in (CanonicalNote(70, .20, .4), CanonicalNote(68, .27, .4),
                       CanonicalNote(68, .18, .4)):
            self.assertFalse(performance_bends([first, second], *data))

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
