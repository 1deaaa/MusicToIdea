"""原声批量复核与离线模型实验的回归用例。"""

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from core.m2i.commands import support
from core.m2i.document import LoadedScore
from core.m2i.registry import CommandContext
from core.m2i.views import note_index
from core.midi.note_support import measure_notes
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid
from review.note_model.evidence import VERSION
from review.note_model.model import octave_flags, predict
from review.note_model.prepare import sounding, targets
from review.note_model.preview import preview, weak
from review.note_model.score import family, rows


class FakeDetector:
    hop = 0.02
    calls = 0

    def run(self, y):
        self.calls += 1
        a = np.zeros((len(y) // 320, 88))
        a[:, 60 - 21] = 0.8
        return {"frame": a, "onset": a * 0, "frame2": a * 0.5, "onset2": a * 0}, None


class NoteSupportTests(unittest.TestCase):
    def test_windows_and_unavailable_octaves(self):
        m = FakeDetector()
        values = measure_notes(
            np.ones(16000 * 28),
            m,
            [(24, 60), (0.5, 72), (23.99, 48), (24, 21), (28, 60), (1, 108)],
        )
        self.assertEqual(m.calls, 2)
        np.testing.assert_allclose(values[0, 0], [0, 0.8, 0.8, 0.8, 0, 0.4])
        self.assertAlmostEqual(values[1, 1, 1], 0.8)
        self.assertAlmostEqual(values[2, 2, 1], 0.8)
        self.assertTrue(np.isnan(values[3, 1]).all())
        self.assertTrue(np.isnan(values[4]).all())
        self.assertTrue(np.isnan(values[5, 2]).all())

    def test_selection_preserves_short_ids_and_skips_drums(self):
        n = CanonicalNote(60, 0.1, 0.6)
        score = LoadedScore(
            "live",
            None,
            "片段",
            [
                CanonicalTrack("鼓", is_drum=True, notes=[n]),
                CanonicalTrack("弦", 48, notes=[n, n]),
            ],
            MasterTempoGrid(),
            {(0, 0): "a", (1, 0): "b", (1, 1): "c"},
            {"selected_note_ids": ["a", "c"]},
        )
        args = Namespace(selection=True, track=None, bars=None, limit=1, audio=None)
        with (
            patch.object(support, "load_score", return_value=score),
            patch.object(support, "analyze", return_value=np.zeros((1, 3, 6))),
        ):
            result = support.handle(CommandContext(Path.cwd(), Path.cwd()), args)
        self.assertEqual(result.data["view"], note_index(score)[0])
        self.assertEqual(result.data["rows"][0][0], "n3")
        self.assertIsNone(result.data["rows"][0][5])
        score.ui_context = {}
        with self.assertRaises(ValueError):
            list(support.selected_notes(score, args))
        args.selection = False
        args.bars = "1-2"
        self.assertEqual(len(list(support.selected_notes(score, args))), 2)

    def test_reference_multilabel_and_hold(self):
        notes = np.array([[1.0, 1.4, 60], [1.5, 1.8, 60]])
        labels = [[1.0, 2.0, 60, 0], [1.02, 1.4, 60, 1], [1.0, 1.4, 72, 2]]
        y = targets(notes, labels)
        self.assertEqual(y[0, 0].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(y[0, 2, 3], 1)
        self.assertEqual(y[1, 0, 0], 0)
        self.assertEqual(sounding(notes, labels)[1, 0].tolist(), [1, 1, 0, 0, 0])
        self.assertEqual(family(CanonicalTrack("Violins (section)", 0)), 0)
        self.assertEqual(family(CanonicalTrack("Harp", 0)), -1)

    def test_octave_conflicts_and_checkpoint_version(self):
        notes = np.array([[1, 2, 60], [1, 2, 72], [3, 4, 60], [5, 6, 60]], float)
        pitch = np.tile([0.1, 0.1, 0.9], (4, 1))
        active = pitch.copy()
        active[3, 0] = 0.7
        self.assertEqual(octave_flags(notes, pitch, active).tolist(), [0, 2, 2, 0])
        with self.assertRaises(ValueError):
            predict({"version": VERSION}, {"version": -1})

    def test_preview_requires_all_six_and_protects_long_notes(self):
        notes = np.array(
            [
                [1, 1.5, 60, 1],
                [2, 2.4, 60, 0],
                [3, 5, 60, 1],
                [6, 6.2, 60, 3],
                [0.01, 0.3, 60, 2],
            ]
        )
        features = np.zeros((len(notes), 6))
        features[1, 5] = 0.8
        self.assertEqual(
            weak(notes, features).tolist(), [True, False, False, False, False]
        )

    def test_preview_preserves_events_and_refuses_stale_cache(self):
        import mido

        from core.midi.exporter import read_midi_score

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.mid"
            dest = Path(tmp) / "preview.mid"
            cache = Path(tmp) / "notes.npz"
            midi = mido.MidiFile()
            tr = midi.add_track("Horn")
            tr.extend(
                [
                    mido.Message("program_change", program=60),
                    mido.Message("pitchwheel", pitch=65),
                    mido.Message("note_on", note=60, velocity=80, time=480),
                    mido.Message("note_off", note=60, time=240),
                ]
            )
            midi.save(source)
            old = source.read_bytes()
            notes = rows(read_midi_score(source)[0])
            np.savez(cache, notes=notes, version=VERSION, x=np.zeros((1, 3, 6)))
            self.assertEqual(preview(source, cache, dest), 1)
            self.assertEqual(old, source.read_bytes())
            before = mido.MidiFile(source).tracks[0]
            after = mido.MidiFile(dest).tracks[0]
            before[3].velocity = 36
            self.assertEqual(before, after)
            with self.assertRaises(ValueError):
                preview(source, cache, dest)
            with self.assertRaises(ValueError):
                preview(dest, cache, Path(tmp) / "other.mid")
