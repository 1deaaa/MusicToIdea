"""评测器的事件配对、时间偏移和独立参考读取。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.m2i.cli import run_cli
from core.m2i.reference import _alignment_path, compare_scores
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalNote, CanonicalTrack


def line(pitch, start, **kwargs):
    return CanonicalTrack(
        "Line", notes=[CanonicalNote(pitch, start, start + 0.25)], **kwargs
    )


class ReferenceTests(unittest.TestCase):
    def test_unison_and_one_to_one(self):
        ref = [line(60, 1), line(60, 1.02), line(60, 1.08)]
        report = compare_scores(
            ref, [line(60, 1.01), line(60, 1.08, default_muted=True)]
        )
        self.assertEqual(report["pitched"]["100"]["matched"], 1)
        self.assertEqual(report["unique_pitch"]["100"]["reference"], 2)
        self.assertIsNone(report["percussion"]["100"]["f1"])

    def test_timpani_and_drum_hits(self):
        ref = [line(48, 1, program=47), line(38, 1.01, is_drum=True)]
        report = compare_scores(ref, [line(36, 1.3, is_drum=True)], lambda t: t + 0.3)
        self.assertEqual(report["percussion"]["50"]["f1"], 100)
        self.assertEqual(report["pitched"]["50"]["f1"], 0)

    def test_alignment_with_leading_and_trailing_silence(self):
        score = np.eye(24, dtype=np.float32)
        spectrum = np.pad(score, ((0, 0), (7, 4)))
        np.testing.assert_allclose(_alignment_path(score, spectrum), np.arange(24) + 7)
        with self.assertRaises(ValueError):
            _alignment_path(score, spectrum[:, :5])

    def test_cli_reads_two_different_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.mid", Path(tmp) / "b.mid"
            export_canonical_tracks_to_midi([line(60, 1)], a)
            export_canonical_tracks_to_midi([line(60, 1.08)], b)
            result = run_cli(
                ["evaluate", "--file", str(a), "--reference", str(b), "--json"]
            )
            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.data["pitched"]["50"]["f1"], 0)
            self.assertEqual(result.data["pitched"]["100"]["f1"], 100)

    def test_sustains_entering_region(self):
        ref = [line(60, 0, program=60), line(60, 0.2, program=60)]
        estimated = [
            line(60, 0.85, program=60),
            line(62, 0.9),
            line(61, 0.9, is_drum=True),
        ]
        result = compare_scores(
            ref, estimated, lambda t: t + 0.8, start=1.0, end=1.2, program=60
        )
        self.assertEqual(
            result["pitch_activity"],
            dict(
                frame_ms=50,
                reference=4,
                estimate=2,
                matched=2,
                precision=100.0,
                recall=50.0,
                f1=66.67,
            ),
        )
        self.assertEqual(result["pitched"]["100"]["estimate"], 0)
        for args in [
            dict(start=-1),
            dict(start=1, end=1),
            dict(end=float("nan")),
            dict(program=128),
        ]:
            with self.assertRaises(ValueError):
                compare_scores(ref, estimated, **args)
