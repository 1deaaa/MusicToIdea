"""验证越界复核的触发范围、声部保护与乐句归并。"""

import unittest
from unittest.mock import Mock

from core.midi.postprocess import _recurring_lines
from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.wind_register import review_register


class WindRegisterTest(unittest.TestCase):
    def setUp(self):
        self.notes = [CanonicalNote(79 + i, i, i + 0.7) for i in range(5)]
        self.horn = CanonicalTrack("圆号", 60, notes=self.notes.copy())
        self.flute = CanonicalTrack("长笛", 73, notes=[CanonicalNote(84, 8, 9)])
        self.tracks = {(60, False): self.horn, (73, False): self.flute}
        self.hits = [(n.start, n.pitch, 73) for n in self.notes]

    def test_phrase_keeps_original_events_and_avoids_collision(self):
        self.flute.notes.append(CanonicalNote(79, 0, 0.5))
        self.assertEqual(review_register(self.tracks, lambda _: self.hits), 4)
        self.assertEqual(self.horn.notes, self.notes[:1])
        self.assertEqual(self.flute.notes[2:], self.notes[1:])
        self.assertEqual(
            review_register(self.tracks, Mock(side_effect=AssertionError)), 0
        )

    def test_nearby_native_brass_or_ambiguous_votes(self):
        self.tracks[56, False] = CanonicalTrack(
            "小号", 56, notes=[CanonicalNote(72, 1, 2)]
        )
        self.assertEqual(
            review_register(self.tracks, Mock(side_effect=AssertionError)), 0
        )
        self.tracks.pop((56, False))
        mixed = self.hits + [(t, p, 56) for t, p, _ in self.hits]
        for hits in ([], mixed, self.hits[:2], self.hits[:1] * 10):
            self.assertEqual(review_register(self.tracks, lambda _, hits=hits: hits), 0)

    def test_multiple_substantial_phrases_are_not_fragments(self):
        line = [CanonicalNote(63 + i % 4, i / 4, i / 4 + 0.2) for i in range(12)]
        self.assertFalse(_recurring_lines(line))
        repeat = [CanonicalNote(n.pitch, n.start + 12, n.end + 12) for n in line]
        self.assertTrue(_recurring_lines(line + repeat))
        self.assertFalse(_recurring_lines(line + repeat[:5]))
