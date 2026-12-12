"""管弦归属和不发声的复核记录。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mido
import numpy as np

from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.ownership import resolve_brass, _song_margin
from core.midi.review import pack_review, unpack_review
from core.midi.schema import CanonicalNote as Note, CanonicalTrack as Track
from core.midi_editor_service import load_midi_document, save_midi_document


class OwnershipTest(unittest.TestCase):
    def setUp(self):
        self.s = Track(
            "弦乐",
            48,
            role="strings",
            notes=[Note(60, 0.3, 0.6, 61), Note(64, 1.5, 1.8, 63)],
        )
        self.hit = Note(62, 1, 1.3, 95)
        self.w = Track("圆号", 60, role="wind", notes=[self.hit])
        self.stems = {"wind": [Note(72, 0.1, 0.2)], "strings": [self.hit]}

    def run_song(self):
        t = np.arange(32000) / 16000
        wave = np.sin(2 * np.pi * 293.66 * t)
        with patch(
            "core.midi.ownership._song_margin",
            side_effect=lambda w, *_: np.ones(len(w)),
        ):
            return resolve_brass(
                [self.s, self.w], wave * 0.08, wave, self.stems, [self.hit]
            )

    def test_calibration(self):
        mask = np.arange(60) < 30
        w = np.repeat(np.where(mask[:, None], 10.0, 1.0), 3, axis=1)
        s = w[::-1]
        self.assertTrue(
            np.allclose(_song_margin(w, s, mask, ~mask), np.where(mask, -0.5, 0.5))
        )
        self.assertFalse(_song_margin(w, w, mask, ~mask).any())
        self.assertFalse(_song_margin(w, s, mask, mask).any())

    def test_move_and_roundtrip(self):
        result, changes = self.run_song()
        self.assertEqual(len(result[1].notes), 0)
        self.assertEqual(result[0].notes[1].velocity, 62)
        self.assertEqual(changes[0]["target"], self.s.name)
        self.assertEqual(self.w.notes[0].velocity, 95)
        review = dict(
            notes=[dict(pitch=57, start=0.2, end=0.5, velocity=40, octave=True)],
            changes=changes,
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "复核.mid"
            export_canonical_tracks_to_midi(result, path, review=review)
            doc = load_midi_document(path)
            self.assertEqual(doc["review"], review)
            save_midi_document(doc, path)
            self.assertEqual(load_midi_document(path)["review"], review)
            self.assertEqual(
                sum(
                    m.type == "note_on" and m.velocity > 0 for m in mido.MidiFile(path)
                ),
                3,
            )

    def test_unison_and_brass_continuity(self):
        self.s.notes.append(Note(62, 0.9, 1.4))
        result, changes = self.run_song()
        self.assertEqual(len(result[0].notes), 3)
        self.assertIsNone(changes[0]["target"])
        self.assertLess(result[1].notes[0].velocity, 95)
        self.w.notes.extend([Note(61, 0.6, 0.8), Note(63, 1.4, 1.6)])
        self.stems["wind"] = self.w.notes
        self.assertEqual(self.run_song()[0][1].notes[0], self.hit)
        self.w.pitch_bends = [(1, 400)]
        self.assertFalse(self.run_song()[1])

    def test_reject_corrupt_record(self):
        row = dict(pitch=61, start=0.1, end=0.3, velocity=52, octave=False)
        blob = next(
            pack_review(
                dict(notes=[row, dict(row, velocity=200), dict(row, end=float("nan"))])
            )
        )
        track = [
            mido.MetaMessage("sequencer_specific", data=data)
            for data in (blob[:-2], blob)
        ]
        self.assertEqual(unpack_review(track), dict(notes=[row]))
