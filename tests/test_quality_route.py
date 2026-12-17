"""验证人声路由、重叠相加与分轨证据边界。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.midi.choir import audible_candidates
from core.midi.mix_evidence import Candidate
from core.midi.percussion import refine_hats
from core.midi.plucked import align_offsets
from core.midi.schema import CanonicalCC
from core.midi.schema import CanonicalNote as Note
from core.midi.schema import CanonicalTrack as Track
from core.model_catalog import save_preferred_variant, vocal_separator_id
from core.subroformer import _vocals


class QualityRouteTests(unittest.TestCase):
    def test_guitar_offset_blend_protects_bass_and_repluck(self):
        notes = [Note(52, 0, .5, 82), Note(52, .8, .92), Note(52, 1.2, 2.8)]
        candidates = [Candidate(52, 0, .3, .8), Candidate(52, .8, 1.4, .9),
                      Candidate(52, 1.2, 1.6, .85)]
        base = [Track("拨弦", notes=notes)]
        guitar, count = align_offsets(base, candidates, guitar=True)
        bass, _ = align_offsets(base, candidates)
        self.assertEqual(count, 3)
        np.testing.assert_allclose([n.end for n in guitar[0].notes], [.33, 1.2, 1.65])
        np.testing.assert_allclose([n.end for n in bass[0].notes], [.3, 1.2, 1.6])
        self.assertEqual([n.end for n in notes], [.5, .92, 2.8])
        self.assertEqual(guitar[0].notes[0].velocity, 82)

    def test_piano_release_does_not_fill_detached_notes(self):
        from core.midi.postprocess import repair_premature_offsets_from_audio

        sr = 16000
        wave = np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
        piano = Track("钢琴", role="piano", notes=[Note(69, .1, .25), Note(69, .45, .6)])
        revised = repair_premature_offsets_from_audio(piano, wave, sr)
        self.assertEqual(revised.notes, piano.notes)

    def test_residual_filter_scales_with_reference(self):
        notes = [Note(65, 0, 0.1), Note(66, 0.1, 0.2), Note(67, 0.3, 0.4)]
        mix = np.ones(3200)
        vocal = np.repeat([0.001, 0.02], 1600)
        for gain in (1, 0.01):
            self.assertEqual(list(audible_candidates(notes, vocal * gain, mix * gain)), notes[1:])

    def test_route(self):
        ready = set()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "core.model_catalog.get_model_status",
                side_effect=lambda mid, root: SimpleNamespace(is_ready=mid in ready),
            ),
        ):
            self.assertEqual(vocal_separator_id(folder), "subroformer_base")
            ready.add("leap_xe")
            self.assertEqual(vocal_separator_id(folder), "leap_xe")
            ready.add("subroformer_base")
            self.assertEqual(vocal_separator_id(folder), "subroformer_base")
            self.assertEqual(vocal_separator_id(folder, for_midi=True), "leap_xe")
            save_preferred_variant(Path(folder), "leap_xe", "subroformer_base")
            self.assertEqual(vocal_separator_id(folder, for_midi=True), "subroformer_base")
            save_preferred_variant(Path(folder), "leap_xe", "leap_xe")
            self.assertEqual(vocal_separator_id(folder), "leap_xe")

    def test_overlap_and_zero_padding(self):
        for size in (23, 96000, 121239):
            x = np.random.default_rng(0).normal(size=(size, 2)).astype("float32")
            y = _vocals(lambda b: b[:, None], x, 4, "cpu", None, lambda: None, lambda m: None)
            np.testing.assert_allclose(y, x, atol=1e-6)

    def test_repluck_and_unison(self):
        tracks = [
            Track("左", notes=[Note(60, 0, 0.1, 91), Note(60, 0.3, 0.5)]),
            Track("右", notes=[Note(60, 0.01, 0.15)]),
        ]
        result, count = align_offsets(tracks, [Candidate(60, 0, 0.6, 0.93), Candidate(60, 0.3, 0.7, 0.32)])
        self.assertEqual(count, 1)
        self.assertEqual(result[0].notes, [Note(60, 0, 0.3, 91), Note(60, 0.3, 0.5)])
        self.assertEqual(tracks[0].notes[0].end, 0.1)
        self.assertEqual(result[1], tracks[1])

    def test_protected_expression(self):
        tracks = [
            Track("踏板", control_changes=[CanonicalCC(64, 127, 0)]),
            Track("弯音", pitch_bends=[(0.1, 120)]),
            Track("静音", default_muted=True),
            Track("鼓", is_drum=True),
        ]
        for t in tracks:
            t.notes = [Note(60, 0, 0.2)]
        self.assertEqual(align_offsets(tracks, [Candidate(60, 0, 0.8, 0.96)])[1], 0)

    def test_cymbal_alias_and_independent_kick(self):
        first = [Note(42, 0, 0.08, 70), Note(35, 0.2, 0.28), Note(51, 0.4, 0.48), Note(42, 0.6, 0.68)]
        hits = [Note(46, i / 5, i / 5 + 0.1) for i in range(8)] + [Note(42, 0.61, 0.71)]
        actual = refine_hats(first, hits)
        self.assertEqual(actual[0], Note(46, 0, 0.08, 70))
        self.assertEqual([n.pitch for n in actual[:5]], [46, 35, 46, 51, 42])
        self.assertEqual(refine_hats(first, hits[:2]), first)
