"""交响模式速写互证的触发、保护和去重。"""
import unittest
from unittest.mock import Mock

from core.midi.instrumentation import Palette
from core.midi.schema import CanonicalNote as Note, CanonicalTrack as Track
from core.midi.score_fusion import fuse_score


class ScoreFusionTests(unittest.TestCase):
    def setUp(self):
        self.chords = [Note(p, t, t + 2) for t in (0, 3) for p in (48, 64)]
        self.piano = Track("钢琴", notes=[Note(72, i / 4, i / 4 + .2) for i in range(8)])
        self.pad = Track("铺底", 89, notes=[Note(72, i / 4, i / 4 + .2) for i in range(8)])

    def test_no_inference_for_isolated_chord_or_locked_wind(self):
        guide = Mock()
        fuse_score([self.piano], self.chords[:2], guide, Palette())
        fuse_score([self.piano, self.pad], self.chords, guide, Palette("exact", (60,)))
        guide.assert_not_called()

    def test_shared_guide_and_no_duplicate_unison(self):
        strings = Track("弦乐", 50, notes=self.chords)
        guide = Mock(return_value=[strings, strings, self.piano])
        result = fuse_score([self.piano, self.pad], self.chords, guide, Palette())
        guide.assert_called_once_with()
        self.assertEqual([t.program for t in result], [0, 0, 48])
        self.assertEqual(len(result[-1].notes), 4)
        self.assertEqual([n.velocity for n in result[1].notes], [48] * 8)
        self.assertEqual(self.pad.notes[0].velocity, 80)
        self.assertEqual(self.pad.program, 89)

    def test_preserve_automation_and_reject_wrong_instrument(self):
        self.pad.pitch_bends = [(.1, 50)]
        guide = Mock(return_value=[self.piano, Track("圆号", 60, notes=self.chords)])
        tracks = [self.piano, self.pad]
        self.assertEqual(fuse_score(tracks, self.chords, guide, Palette()), tracks)

    def test_occupied_pitch_prevents_chord_completion(self):
        guide = Mock()
        bass = Track("低音", 43, notes=[Note(48, 0, 5)])
        self.assertEqual(fuse_score([bass], self.chords, guide, Palette()), [bass])
        guide.assert_not_called()

    def test_fast_phrase_requires_keyboard_advantage(self):
        horn = Track("圆号", 60, notes=list(self.piano.notes))
        base = [self.piano, horn]
        for support in ([horn], [self.piano, horn], []):
            self.assertEqual(fuse_score(base, [], lambda: support, Palette()), base)
        moved = fuse_score(base, [], lambda: [self.piano], Palette())
        self.assertEqual(moved[-1].program, 0)
        self.assertEqual(len(moved[-1].notes), 8)
        self.assertEqual(horn.program, 60)

    def test_preserve_slow_unison_block_chords_and_guitar_stem(self):
        for program, times in [(46, [i * .5 for i in range(8)]),
                               (60, [0] * 4 + [.25] * 4), (24, [i / 4 for i in range(8)])]:
            notes = [Note(60 + i, t, t + .2) for i, t in enumerate(times)]
            tracks = [Track("钢琴", notes=notes), Track("原声", program, notes=notes)]
            self.assertEqual(fuse_score(tracks, [], lambda: tracks[:1], Palette()), tracks)

    def test_move_pad_only_with_sustained_guide(self):
        note = Note(57, 0, 1.9)
        pad = Track("铺底", 89, notes=[note])
        guide = Mock(return_value=[Track("弦乐", 48, notes=self.chords + [note])])
        out = fuse_score([pad], self.chords, guide, Palette())
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].notes.count(note), 1)
        self.assertEqual(len(out[0].notes), 5)

    def test_accordion_only_takes_supported_chord_tones(self):
        line = [Note(60 + i, i / 4, i / 4 + .2) for i in range(5)]
        organ = Track("补音", 16, notes=line, role="recovered")
        short = Note(65, .5, .7)
        held = Note(67, .5, 1.4)
        strings = Track("弦乐", 48, notes=[short, held], role="strings")
        guide = Track("手风琴", 21, notes=line + [short, held])
        base = [organ, strings]
        out = fuse_score(base, [], lambda: [guide], Palette())
        self.assertEqual([t.program for t in out], [48, 21])
        self.assertEqual(out[0].notes, [held])
        self.assertIn(short, out[1].notes)
        self.assertCountEqual([id(n) for t in base for n in t.notes],
                              [id(n) for t in out for n in t.notes])
        self.assertEqual(fuse_score(base, [], lambda: [guide, organ], Palette()), base)
        self.assertEqual(fuse_score(base, [], lambda: [guide], Palette("exact", (16, 48))), base)
        organ.role = "other"
        self.assertEqual(fuse_score(base, [], lambda: [guide], Palette()), base)
