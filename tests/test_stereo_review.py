"""立体声候选轨的信号有效性、事件去重与另存保护。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np

from core.m2i.cli import run_cli
from core.midi.exporter import (
    export_canonical_tracks_to_midi,
    read_midi_to_canonical_tracks,
)
from core.midi.mix_evidence import Candidate
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid
from core.midi.stereo import mid_side, stereo_candidates


class StereoReviewTests(unittest.TestCase):
    def setUp(self):
        self.source = CanonicalTrack(
            "Strings", 48, notes=[CanonicalNote(60, 1, 2, 100)]
        )
        self.hit = Candidate(72, 1, 1.4, 0.8)

    def test_channels(self):
        data = np.array([[0.1, 0.5], [-0.3, 0.4], [0.5, 0.5]], dtype=np.float32)
        mid, side = mid_side(data)
        np.testing.assert_allclose(mid + side, data[:, 0], atol=1e-6)
        np.testing.assert_allclose(mid - side, data[:, 1], atol=1e-6)
        for bad in [
            data[:, 0],
            np.zeros_like(data),
            np.ones_like(data),
            np.array([[1.0, -1.0], [2.0, -2.0]]),
        ]:
            with self.assertRaises(ValueError):
                mid_side(bad)

    def test_one_to_one(self):
        hit = self.hit
        alt = hit._replace(start=1.1)
        track, count = stereo_candidates(
            [self.source], [hit, alt], [hit._replace(start=1.056)], end=1.25
        )
        self.assertEqual(len(track.notes), 1)
        self.assertEqual((track.notes[0].start, track.notes[0].end), (1.1, 1.25))
        self.assertEqual(count, 0)
        track, count = stereo_candidates([self.source], [hit, hit], [hit, hit])
        self.assertEqual((len(track.notes), count, track.notes[0].velocity), (1, 1, 50))

    def test_held_or_unconfirmed(self):
        for mid, side in [
            (self.hit, []),
            (self.hit, [self.hit._replace(start=1.2)]),
            (self.hit._replace(pitch=60, start=1.3, end=1.8), None),
            (self.hit._replace(confidence=0.2), None),
        ]:
            notes, _ = stereo_candidates(
                [self.source], [mid], [mid] if side is None else side
            )
            self.assertFalse(notes.notes)

    def test_cli_preserves_source_and_tempo(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "源.mid"
            dest = Path(tmp) / "候选.mid"
            grid = MasterTempoGrid(
                steady=False, tempo_changes=((0.0, 120.0), (0.5, 75.0))
            )
            export_canonical_tracks_to_midi([self.source], src, tempo_grid=grid)
            raw = src.read_bytes()
            args = [
                "stereo-review",
                "--file",
                str(src),
                "--audio",
                "demo.wav",
                "--out",
                str(dest),
            ]
            with patch(
                "core.m2i.commands.stereo_review.analyze",
                return_value=([self.hit], [self.hit]),
            ):
                result = run_cli(args)
                self.assertTrue(result.ok, result.error)
                self.assertFalse(run_cli(args).ok)
                self.assertFalse(run_cli(args[:-1] + [str(src)]).ok)
            self.assertEqual(src.read_bytes(), raw)
            old, new = mido.MidiFile(src), mido.MidiFile(dest)
            self.assertEqual(new.tracks[:-1], old.tracks)
            self.assertEqual(new.tracks[-1].name, "Stereo support")
            self.assertEqual(
                next(x.channel for x in new.tracks[-1] if x.type == "note_on"), 1
            )
            self.assertAlmostEqual(
                read_midi_to_canonical_tracks(dest)[-1].notes[0].start, 1, places=3
            )
