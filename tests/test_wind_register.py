"""验证越界复核的触发范围、声部保护与乐句归并。"""

import unittest
from unittest.mock import Mock

import numpy as np

from core.midi.postprocess import _recurring_lines, consolidate_voice_leading_hops
from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.wind_register import review_register


class WindRegisterTest(unittest.TestCase):
    def test_high_brass_needs_a_clear_fundamental_and_no_in_range_target(self):
        time = np.arange(16000) / 16000

        def sound(pitch):
            phase = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * time
            return sum(np.sin(h * phase) / h for h in range(1, 7))

        high = CanonicalNote(89, .1, .8)
        lead = CanonicalTrack("小号", 56, notes=[high])
        for wave in (None, np.zeros_like(time), sound(77), sound(65)):
            self.assertFalse(consolidate_voice_leading_hops([lead], stem_role="wind", wave_16k=wave))
        result = consolidate_voice_leading_hops([lead], stem_role="wind", wave_16k=sound(89))
        self.assertEqual(result[0].notes, [high])
        # 同族音域能容纳时，仍按原有规则转交。
        horn = CanonicalTrack("圆号", 60, notes=[CanonicalNote(79, .1, .8)])
        result = consolidate_voice_leading_hops([horn, lead], stem_role="wind", wave_16k=sound(79))
        self.assertEqual([(t.program, [n.pitch for n in t.notes]) for t in result], [(56, [79])])
        self.assertEqual(lead.notes, [high])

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

    def test_shifted_majority_requires_distinct_notes_and_positions(self):
        from core.midi.wind_register import shifted_assignments, apply_shifted

        self.tracks[56, False] = CanonicalTrack("小号", 56, notes=[CanonicalNote(67, 12, 13)])
        def mixed(starts, phase):
            return [(t, p, 56 if phase == 2.5 else 73) for t, p, _ in self.hits]
        self.assertFalse(shifted_assignments(self.tracks, lambda starts, phase: self.hits[:1]*8))
        self.assertFalse(shifted_assignments(self.tracks, lambda starts, phase: self.hits if phase == 2.5 else []))
        plan = shifted_assignments(self.tracks, mixed)
        trumpet = self.tracks[56, False]
        trumpet.notes.extend(self.notes)
        apply_shifted([trumpet, self.flute], plan)
        self.assertEqual([n.pitch for n in trumpet.notes], [67])
        self.assertEqual(len(self.flute.notes), 6)

    def test_low_flute_requires_unanimous_horn_and_free_destination(self):
        from core.midi.wind_register import shifted_assignments, apply_shifted

        low = [CanonicalNote(55 + i, i, i + .7) for i in range(12)]
        self.horn.notes = [CanonicalNote(60, 17, 18)]
        self.flute.notes = low.copy()
        def listen(starts, phase):
            return [(n.start, n.pitch, 60) for n in low]
        plans = shifted_assignments(self.tracks, listen)
        tracks = [self.horn, self.flute]
        self.assertEqual(apply_shifted(tracks, plans), 12)
        self.assertEqual(tracks, [self.horn])
        self.flute.notes = low.copy()
        self.assertFalse(shifted_assignments(self.tracks, Mock(side_effect=AssertionError)))

    def test_ambiguous_destination_and_unrelated_empty_track(self):
        from core.midi.wind_register import apply_shifted

        empty = CanonicalTrack("保留", 71)
        extra = CanonicalTrack("第二长笛", 73, notes=[CanonicalNote(77, 10, 11)])
        tracks = [self.horn, self.flute, extra, empty]
        plans = [(60, self.notes, [73])]
        self.assertEqual(apply_shifted(tracks, plans), 0)
        tracks.remove(extra)
        self.assertEqual(apply_shifted(tracks, plans), 5)
        self.assertEqual(tracks, [self.flute, empty])

    def test_sparse_votes_need_independent_melodic_context(self):
        from core.midi.wind_register import shifted_assignments

        self.tracks[56, False] = CanonicalTrack("小号", 56, notes=[CanonicalNote(67, 12, 13)])
        def listen(starts, phase):
            k = 0 if phase < 2 else 3
            return [self.hits[k]] + [(i * .4, 77 + i % 2, 73) for i in range(8)]
        self.assertTrue(shifted_assignments(self.tracks, listen))
        self.assertFalse(shifted_assignments(self.tracks, lambda starts, phase: listen(starts, 1)))
        self.assertFalse(shifted_assignments(self.tracks, lambda starts, phase:
                                           listen(starts, phase) + [(1.5, 80, 56)]))
