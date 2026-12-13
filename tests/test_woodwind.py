"""木管和弦中的连续内声部与独奏保护。"""

import unittest

from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi.woodwind import separate_inner_voice


class InnerVoiceTests(unittest.TestCase):
    def setUp(self):
        self.flute = CanonicalTrack("长笛", 73, role="wind")
        self.reed = CanonicalTrack("单簧管", 71, role="wind")
        for i in range(6):
            for pitch in (60 + i, 75, 81):
                self.flute.notes.append(CanonicalNote(pitch, .35*i, .35*i+.3))
        self.reed.notes.append(CanonicalNote(55, 2.2, 3))
        self.tracks = [self.flute, self.reed]

    def test_preserve_top_and_total(self):
        flute, reed = separate_inner_voice(self.tracks)
        self.assertEqual([n.pitch for n in reed.notes], [60, 61, 62, 63, 64, 65, 55])
        self.assertEqual(len(flute.notes), 12)
        self.assertEqual(len(self.flute.notes), 18)
        self.assertEqual({id(n) for n in flute.notes + reed.notes},
                         {id(n) for t in self.tracks for n in t.notes})

    def test_control_and_solo(self):
        self.reed.pitch_bends.append((.2, 1))
        self.assertEqual(separate_inner_voice(self.tracks), self.tracks)
        self.reed.pitch_bends.clear()
        self.flute.notes = [n for n in self.flute.notes if n.pitch < 80]
        self.assertEqual(separate_inner_voice(self.tracks), self.tracks)

    def test_unison(self):
        self.reed.notes.insert(0, CanonicalNote(62, .65, .98))
        self.assertEqual(separate_inner_voice(self.tracks), self.tracks)

    def test_no_new_instrument(self):
        self.reed.default_muted = True
        self.assertEqual(separate_inner_voice(self.tracks), self.tracks)
