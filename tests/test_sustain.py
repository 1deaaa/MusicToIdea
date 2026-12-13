"""交叉确认持续音、复奏与高音加倍时保护真实演奏。"""

import unittest
from dataclasses import replace

from core.midi.mix_evidence import Candidate
from core.midi.ownership import _upper_doubles
from core.midi.schema import CanonicalNote as Note, CanonicalTrack as Track
from core.midi.sustain import reconcile_sustains


class SustainTest(unittest.TestCase):
    def setUp(self):
        self.horn = Track(
            "圆号",
            60,
            role="wind",
            notes=[
                Note(64, 0.05, 0.78, 83),
                Note(64, 0.79, 1.47, 96),
                Note(64, 1.48, 1.95, 91),
            ],
        )
        self.mid = [Candidate(64, 0, 2.1, 0.9), Candidate(64, 2.1, 2.7, 0.8)]
        self.side = [Candidate(64, 0.01, 2.7, 0.84)]
        self.stems = {"wind": [Candidate(64, 0, 0.8, 0.75)], "strings": []}

    def process(self, track=None):
        return reconcile_sustains(
            [track or self.horn], self.mid, self.side, self.stems
        )[0]

    def test_contiguous_fragments_with_continuous_side(self):
        restored = self.process()
        self.assertEqual(restored.notes, [Note(64, 0.05, 2.7, 83)])
        self.assertEqual(len(self.horn.notes), 3)
        self.assertEqual(self.process(restored), restored)
        self.assertEqual(
            self.process(replace(self.horn, pitch_bends=[(0.2, 200)])).notes,
            self.horn.notes,
        )

    def test_protect_repeated_attacks_and_gaps(self):
        hit = Candidate(64, 0.8, 1.5, 0.9)
        self.stems["wind"].append(hit)
        self.assertEqual(self.process(), self.horn)
        self.stems["wind"].pop()
        self.mid.append(hit)
        self.side.append(hit)
        self.assertEqual(self.process(), self.horn)
        self.side.pop()
        gap = replace(self.horn, notes=self.horn.notes[::2])
        self.assertEqual(self.process(gap), gap)
        repeated = replace(
            self.horn, notes=[Note(64, t * 0.4, t * 0.4 + 0.39) for t in range(6)]
        )
        self.assertEqual(self.process(repeated), repeated)
        self.side.clear()
        self.assertEqual(self.process(), self.horn)

    def test_repeated_chord_is_protected(self):
        played = replace(
            self.horn,
            notes=self.horn.notes + [Note(60, 0.79, 1.1), Note(67, 0.82, 1.2)],
        )
        self.assertCountEqual(self.process(played).notes, played.notes)
        self.mid.append(Candidate(64, 1.48, 1.9, 0.8))
        self.assertEqual(self.process(), self.horn)

    def test_inner_chord_needs_separate_sources(self):
        notes = [Candidate(p, 0, 2, 0.9) for p in (57, 60, 64)]
        track = replace(self.horn, notes=[Note(64, 0, 2, 80), Note(60, 1.4, 1.9, 61)])
        self.mid = self.side = notes
        self.assertEqual(self.process(track), track)
        self.stems["strings"] = notes
        result = self.process(track)
        self.assertEqual(len(result.notes), 4)
        self.assertLess(
            next(n.end for n in result.notes if n.pitch == 60 and n.start == 0), 1.4
        )
        self.assertTrue(
            all(n.velocity < 60 for n in result.notes if n not in track.notes)
        )
        self.assertEqual(
            self.process(replace(track, default_muted=True)).notes, track.notes
        )
        self.stems["wind"] = []
        self.assertEqual(self.process(track), track)

    def test_upper_shadow_requires_a_phrase_and_other_voices(self):
        high = Track(
            "小号", 56, role="wind", notes=[Note(79, t, t + 0.7) for t in range(5)]
        )
        low = Track("弦", 48, role="strings", notes=[Note(67, 0, 5)])
        entries = [(0, n) for n in high.notes]
        self.assertFalse(_upper_doubles([high], entries, [False] * 5))
        self.assertFalse(_upper_doubles([high, low], entries, [True] * 5))
        self.assertFalse(_upper_doubles([high, low], entries[:2], [False] * 2))
        self.assertEqual(len(_upper_doubles([high, low], entries, [False] * 5)), 5)
