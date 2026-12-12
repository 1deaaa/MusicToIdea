"""管弦复核的证据门槛、重叠保护和原轨完整性。"""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.midi.ensemble import has_ensemble, review_ensemble
from core.midi.mix_evidence import Candidate
from core.midi.schema import CanonicalNote, CanonicalTrack, CanonicalCC
from core.midi.postprocess import apply_multistem_mix_intelligence
from core.midi_pipeline import make_score_reviewer


def phrase(role, program, pitch):
    return CanonicalTrack(
        role,
        program,
        role=role,
        notes=[CanonicalNote(pitch, 0, 0.25, 80), CanonicalNote(pitch, 0.9, 1.1, 100)],
    )


class EnsembleReview(unittest.TestCase):
    def setUp(self):
        self.strings = phrase("strings", 48, 64)
        self.wind = phrase("wind", 73, 69)
        self.tracks = [self.strings, self.wind]
        self.note = Candidate(67, 0.4, 0.78, 0.78)
        self.stems = {"wind": [Candidate(73, 0, 0.2, 0.85)], "strings": [self.note]}

    def test_restore_once_with_tail_limit(self):
        self.strings.notes.append(CanonicalNote(67, 0.66, 0.88, 71))
        result = review_ensemble(self.tracks, [self.note, self.note], self.stems)
        self.assertEqual(len(self.strings.notes), 3)
        self.assertEqual(len(result[0].notes), 4)
        self.assertAlmostEqual(result[0].notes[1].end, 0.65)
        self.assertEqual(result[0].notes[1].velocity, 58)
        self.assertEqual(result[1], self.wind)

    def test_no_guess_on_conflict_missing_or_weak_evidence(self):
        for stems in [
            {},
            dict(self.stems, wind=[self.note]),
            dict(self.stems, strings=[]),
        ]:
            self.assertEqual(
                review_ensemble(self.tracks, [self.note], stems), self.tracks
            )
        for event in [
            self.note._replace(confidence=0.1),
            self.note._replace(end=0.42),
            self.note._replace(start=0.65),
        ]:
            self.assertEqual(
                review_ensemble(self.tracks, [event], self.stems), self.tracks
            )

    def test_sustained_unison_and_expression(self):
        held = CanonicalTrack(
            "长音", notes=[CanonicalNote(67, 0, 0.8), CanonicalNote(67, 0.1, 0.2)]
        )
        tracks = self.tracks + [held]
        self.assertEqual(review_ensemble(tracks, [self.note], self.stems), tracks)
        for kwargs in [
            dict(pitch_bends=[(0, 1200)]),
            dict(control_changes=[CanonicalCC(64, 127, 0)]),
            dict(default_muted=True),
        ]:
            tracks = [replace(self.strings, **kwargs), self.wind]
            self.assertEqual(review_ensemble(tracks, [self.note], self.stems), tracks)
        self.wind.pitch_bends = [(0, 900), (0.22, 0)]
        self.assertEqual(
            apply_multistem_mix_intelligence([self.wind])[0].pitch_bends,
            self.wind.pitch_bends,
        )

    def test_retrigger_preserves_tail_and_avoids_unison(self):
        sustained = replace(self.strings, notes=[CanonicalNote(67, 0, 1, 88)])
        original = Candidate(67, 0, 0.39, 0.82)
        mix = [original, self.note, self.note]
        stems = dict(self.stems, strings=mix)
        revised = review_ensemble([sustained], mix, stems)
        self.assertEqual(
            [(n.start, n.end, n.velocity) for n in revised[0].notes],
            [(0, 0.395, 88), (0.4, 1, 88)],
        )
        self.assertEqual(sustained.notes[0].end, 1)
        for other in [
            phrase("wind", 73, 67),
            replace(sustained, role="wind", program=73),
        ]:
            other.notes = [CanonicalNote(67, 0.2, 0.85)]
            tracks = [sustained, other]
            self.assertEqual(review_ensemble(tracks, mix, stems), tracks)
        for conflicting in [[original._replace(end=0.8), self.note], [self.note]]:
            self.assertEqual(
                review_ensemble([sustained], conflicting, stems), [sustained]
            )
        self.assertEqual(
            review_ensemble([sustained], mix, dict(stems, wind=mix)), [sustained]
        )

    def test_pure_tone_wont_seed_wind(self):
        t = np.arange(32000) / 16000
        sustained = np.sin(2 * np.pi * 440 * t)
        event = self.note._replace(pitch=69)
        stems = {"wind": [event], "strings": [self.note]}
        pure = review_ensemble(self.tracks, [event], stems, sustained)
        self.assertEqual(pure, self.tracks)
        rich = review_ensemble(
            self.tracks, [event], stems, sustained + 0.5 * np.sin(2 * np.pi * 880 * t)
        )
        self.assertEqual(len(rich[1].notes), 3)

    def test_weak_wind_is_retained(self):
        wave = np.sin(np.arange(32000) * 2 * np.pi * 1000 / 16000)
        hit = Candidate(69, 0, 0.2, 0.8)
        output = review_ensemble(self.tracks, [hit], self.stems, wave)
        self.assertEqual(output[1].notes[0].velocity, 80)
        self.assertLess(output[1].notes[1].velocity, 100)
        self.assertEqual(self.wind.notes[1].velocity, 100)

    def test_do_not_extend_outside_range(self):
        event = self.note._replace(pitch=57)
        stems = dict(self.stems, wind=[event])
        self.assertEqual(review_ensemble(self.tracks, [event], stems), self.tracks)

    def test_lazy_routing(self):
        status = SimpleNamespace(is_ready=True, ckpt_path=Path(__file__))
        with (
            patch("core.midi_pipeline.get_model_status", return_value=status),
            patch(
                "core.midi_pipeline.load_audio_resampled", return_value=np.zeros(32000)
            ) as loader,
            patch("core.midi.mix_evidence.detect_candidates", return_value=[self.note]),
        ):
            ref = SimpleNamespace(channels=(np.zeros(32000), None))
            reviewer = make_score_reviewer(Path(__file__), Path("."), reference=ref)
            self.assertEqual(reviewer(self.tracks, self.tracks, {}), self.tracks)
            loader.assert_not_called()
            reviewer([self.wind], [self.wind], {})
            loader.assert_not_called()
            self.wind.notes *= 40
            self.strings.notes *= 30
            self.assertTrue(has_ensemble(self.tracks))
            self.assertFalse(
                has_ensemble([self.strings, replace(self.wind, default_muted=True)])
            )
            reviewer(
                self.tracks + [phrase("other", 0, 44)],
                self.tracks,
                {"wind": Path(__file__), "strings": Path(__file__)},
            )
            self.assertEqual(loader.call_count, 2)
