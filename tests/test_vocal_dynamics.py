"""人声与单声部力度校准的声学门限和转谱入口回归测试。"""

import unittest
from dataclasses import replace

import numpy as np

from core.midi.postprocess import estimate_harmonic_velocities, estimate_harmonic_velocities_grouped
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack
from core.midi.solo_dynamics import balance_sax_repeats, match_bass_dynamics
from core.midi.vocal_dynamics import balance_vocal_velocities, match_solo_dynamics


class SoloDynamicsTests(unittest.TestCase):
    def test_repeated_attacks_follow_recording_without_touching_sustain(self):
        shorts = [CanonicalNote(72, i / 10, i / 10 + .09, 90) for i in range(8)]
        sustain = CanonicalNote(75, .8, 1.6, 60)
        notes = [sustain, *shorts]
        bends = [(1., 1200)]
        wave = np.ones(1600)
        revised = balance_sax_repeats(notes, bends, wave, 1000)
        # 原差值约为 7 dB，只允许降低 6 dB。
        self.assertEqual(revised, [sustain, *(replace(n, velocity=64) for n in shorts)])
        self.assertEqual(balance_sax_repeats(notes, [], wave, 1000), notes)
        chord = notes + [CanonicalNote(65, 0., 1.6)]
        self.assertEqual(balance_sax_repeats(chord, bends, wave, 1000), chord)
        wave[:800] *= 2.25
        self.assertEqual(balance_sax_repeats(notes, bends, wave, 1000), notes)

    def setUp(self):
        self.notes = [CanonicalNote(69, i / 4, i / 4 + .2) for i in range(36)]
        self.values = np.full(36, 80)
        self.wave = np.ones(9000, dtype=np.float32)
        self.wave[:200] *= 2
        self.wave[250:450] *= .5

    def test_bass_calibration_preserves_order_and_ignores_attack_noise(self):
        self.wave[500:700] = 0
        self.wave[750:760] = 20
        for scale in (1., .01):
            result = match_bass_dynamics(self.notes[::-1], self.values, self.wave * scale, 1000, 114)
            np.testing.assert_array_equal(result[::-1], [95, 67] + [80] * 34)
        np.testing.assert_array_equal(self.values, np.full(36, 80))

    def test_bass_leaves_multiple_parts_and_sparse_evidence_alone(self):
        for notes, wave in (
            ([replace(n, end=n.start + .4) for n in self.notes], self.wave),
            (self.notes, self.wave[:7000]),
        ):
            result = match_bass_dynamics(notes, self.values, wave, 1000, 114)
            self.assertIs(result, self.values)

    def test_bass_only_calibrates_a_single_unexpressed_bass_track(self):
        sr = 16000
        wave = np.sin(np.arange(sr * 9) * 440 * 2 * np.pi / sr).astype(np.float32)
        wave[int(sr * .08):int(sr * .2)] *= 4
        bass = CanonicalTrack("贝斯", notes=self.notes, role="bass", program=33)

        def velocities(track):
            result = estimate_harmonic_velocities_grouped([track], wave, sr)[0]
            return [n.velocity for n in result.notes]

        control = velocities(replace(bass, role="other"))
        self.assertNotEqual(velocities(bass), control)
        self.assertEqual(velocities(replace(bass, program=42)), control)
        expressive = replace(bass, control_changes=[CanonicalCC(11, 70, .1)])
        self.assertEqual(velocities(expressive), control)
        self.assertEqual(velocities(replace(bass, has_native_velocity=True)), [80] * 36)

    def test_relative_level_and_limits(self):
        self.wave[500:700] = 0
        self.notes[3] = replace(self.notes[3], end=.81)
        self.wave[750:810] *= 3
        for scale in (1., .01):
            result = match_solo_dynamics(self.notes, self.values, self.wave * scale, 1000, 48, 115)
            np.testing.assert_array_equal(result, [90, 71] + [80] * 34)
        np.testing.assert_array_equal(self.values, np.full(36, 80))
        result = match_solo_dynamics(self.notes, self.values, self.wave, 1000, 75, 85)
        np.testing.assert_array_equal(result[:2], [85, 75])

    def test_too_little_evidence_or_overlapping_parts(self):
        short = self.values[:31]
        self.assertIs(match_solo_dynamics(self.notes[:31], short, self.wave, 1000, 48, 115), short)
        self.notes[-1] = replace(self.notes[-1], start=8.6)
        self.assertIs(match_solo_dynamics(self.notes, self.values, self.wave, 1000, 48, 115), self.values)

    def test_only_single_voice_game_uses_note_body(self):
        sr = 16000
        wave = np.sin(np.arange(sr * 9) * 440 * 2 * np.pi / sr).astype(np.float32)
        wave[int(sr * .12):int(sr * .2)] *= 4
        voice = CanonicalTrack("主唱", notes=self.notes, role="vocals", source_engine="game")

        def first_velocity(track):
            return estimate_harmonic_velocities(track, wave, sr).notes[0].velocity

        control = first_velocity(replace(voice, source_engine="game+dettato"))
        self.assertGreater(first_velocity(voice), control)
        self.assertEqual(first_velocity(replace(voice, role="piano")), control)
        self.assertEqual(first_velocity(replace(voice, has_native_velocity=True)), 80)


class VocalDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.notes = [CanonicalNote(69, t, t + 0.45) for t in (0, 0.5, 1)]
        self.values = np.array([100, 48, 104])
        self.times = np.arange(150) / 100
        self.mag = np.zeros((201, 150))
        self.mag[44] = 1
        self.mag[44, 50:65] = 0.1

    def balance(self):
        return balance_vocal_velocities(self.notes, self.values, self.mag, self.times, 10)

    def test_delayed_vowel_keeps_some_accent_difference(self):
        np.testing.assert_array_equal(self.balance(), [100, 96, 104])
        np.testing.assert_array_equal(self.values, [100, 48, 104])
        self.notes.reverse()
        self.values = self.values[::-1]
        np.testing.assert_array_equal(self.balance(), [104, 96, 100])

    def test_true_soft_note_and_unrelated_energy(self):
        self.mag[44, 50:95] *= 0.2
        np.testing.assert_array_equal(self.balance(), self.values)
        self.mag[44, 50:95] = 0.1
        self.mag[30, 65:95] = 1
        np.testing.assert_array_equal(self.balance(), self.values)

    def test_short_notes_overlap_and_phrase_break(self):
        for onset, end in [(0.5, 0.56), (0.4, 0.92), (0.5, 1.1), (3, 3.4)]:
            self.notes[1] = CanonicalNote(69, onset, end)
            np.testing.assert_array_equal(self.balance(), self.values)

    def test_only_raise_isolated_vocal_dips(self):
        sr = 44100
        wave = np.sin(np.arange(sr * 3 // 2) * 440 * 2 * np.pi / sr).astype(np.float32)
        wave[int(0.46 * sr):int(0.66 * sr)] *= 0.08
        voice = CanonicalTrack("主唱", notes=self.notes, role="vocals")
        piano = replace(voice, role="piano")
        for estimate in (estimate_harmonic_velocities, estimate_harmonic_velocities_grouped):
            def velocities(track):
                if estimate is estimate_harmonic_velocities:
                    result = estimate(track, wave, sr)
                else:
                    result = estimate([track], wave, sr)[0]
                return [n.velocity for n in result.notes]

            original = velocities(piano)
            balanced = velocities(voice)
            self.assertGreater(balanced[1], original[1])
            self.assertEqual(balanced[::2], original[::2])
            self.assertEqual(velocities(replace(voice, has_native_velocity=True)), [80] * 3)
