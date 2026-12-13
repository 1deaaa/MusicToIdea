"""人声复核、乐组音色与鼓件路由的独立回归样本。"""

import unittest

import numpy as np

from core.midi.choir import resolve_vocal_phrases
from core.midi.percussion import combine_kit, kit_coverage
from core.midi.postprocess import _drum_attack_count, assign_section_programs, apply_multistem_mix_intelligence
from core.midi.vocal_timbre import match_vocal_program
from core.midi.schema import CanonicalNote, CanonicalTrack


def note(key, time):
    return CanonicalNote(key, time, time + 0.25, 77)


class EnsembleTests(unittest.TestCase):
    def test_solo_stays_intact_despite_octave_aliases(self):
        mono = [note(60 + i, i) for i in range(6)]
        doubled = mono + [note(72 + i, i) for i in range(6)]
        self.assertEqual(resolve_vocal_phrases(mono, doubled), mono)
        self.assertEqual(resolve_vocal_phrases(mono, mono * 2), mono)

    def test_choir_and_remote_solo(self):
        solo = note(65, 17)
        mono = [note(43, i) for i in range(4)] + [solo]
        choir = [note(p, i) for i in range(4) for p in (57, 64, 69)]
        self.assertEqual(resolve_vocal_phrases(mono, choir), choir + [solo])
        self.assertEqual(resolve_vocal_phrases(mono, choir[:6]), mono)
        self.assertEqual(resolve_vocal_phrases([], []), [])

    def test_vocal_timbre_follows_harmonics_and_polyphony(self):
        track = CanonicalTrack("主唱", notes=[note(69, 0)])
        phase = np.arange(16000) * (440 * 2 * np.pi / 16000)
        soft = np.sin(phase)
        reed = soft + np.sin(3 * phase) + np.sin(5 * phase)
        self.assertEqual(match_vocal_program(track, soft, 16000), 53)
        self.assertEqual(match_vocal_program(track, reed, 16000), 71)
        self.assertEqual(match_vocal_program(track, reed * 0.05, 16000), 71)
        self.assertEqual(match_vocal_program(track, np.zeros(200), 16000), 53)
        track.notes.append(note(64, 0))
        self.assertIn(match_vocal_program(track, reed, 16000), {48, 52, 53, 54, 89})
        self.assertEqual(match_vocal_program(track, np.zeros(16000), 16000), 52)

    def test_vocal_strings_do_not_mute_sax(self):
        tracks = [
            CanonicalTrack(role, program=program, role=role, notes=[note(60, i) for i in range(count)])
            for role, program, count in [("vocals", 48, 90), ("wind", 56, 150), ("wind", 65, 18)]
        ]
        mixed = apply_multistem_mix_intelligence(tracks, prepared_stems=True)
        self.assertFalse(next(t for t in mixed if t.program == 65).default_muted)

    def test_kit_aliases_and_missing_kicks(self):
        primary = [note(35, i) for i in range(9)]
        hits = [(False, i + dt, key, .8) for i in range(9) for dt, key in [(0, 36), (.01, 42)]]
        self.assertEqual(kit_coverage(primary, hits), 1.0)
        self.assertEqual(kit_coverage([], hits), 0.0)
        self.assertEqual(_drum_attack_count([CanonicalTrack("Kit", is_drum=True,
                         notes=[note(k, t) for _, t, k, _ in hits])]), 9)
        fused = combine_kit(primary, [note(36, .02), note(36, .4), note(40, .4)])
        self.assertEqual([n.start for n in fused[:3]], [0, .4, 1])

    def test_section_programs_preserve_single_lines_and_drums(self):
        chords = [note(p, i) for i in range(80) for p in (48, 55, 60, 64)]
        solo = [note(55, i) for i in range(250)]
        tracks = [
            CanonicalTrack("Cello", program=42, role="strings", notes=chords),
            CanonicalTrack("Violin", program=40, role="strings", notes=solo),
            CanonicalTrack("Viola", program=41, role="strings", notes=solo),
            CanonicalTrack("Horn", program=60, role="wind", notes=chords),
            CanonicalTrack("Kit", program=60, role="drums", notes=chords, is_drum=True),
        ]
        assign_section_programs(tracks)
        self.assertEqual([tr.program for tr in tracks], [48, 40, 41, 60, 60])

    def test_remote_peak_does_not_attenuate_intro(self):
        import numpy as np
        from core.midi_pipeline import _prepare_muscriptor_audio_agc

        wave = np.full(96_307, .02, dtype=np.float32)
        original = wave.copy()
        wave[-1] = 3.0
        wave[64_000] = -4.0
        intro = _prepare_muscriptor_audio_agc(original, target_profile="strings")
        result = _prepare_muscriptor_audio_agc(wave, target_profile="strings")
        np.testing.assert_allclose(result[:48_000], intro[:48_000], atol=1e-6)
        self.assertLessEqual(np.max(np.abs(result)), .920001)
        self.assertEqual(wave[-1], 3.0)
