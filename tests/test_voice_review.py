"""联合声部复核的乐器归属与齐奏保护。"""

import unittest
from unittest.mock import Mock

import numpy as np
import torch

from core.midi.recovery import PitchTimeline
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack
from core.midi.voice_review.orchestral import _duet_keyboard, _guide_gaps, _piano_strings
from core.midi.voice_review.refine import _additions, _resolve_programs, refine


class WindProgramTests(unittest.TestCase):
    def test_abstention_conflict_and_unison(self):
        phrase = [CanonicalNote(60, i, i + .2) for i in range(16)]
        sax = CanonicalTrack("萨克斯", 64, notes=phrase)
        trumpet = CanonicalTrack("小号", 56, notes=[CanonicalNote(67, 0., .1)])
        guide = CanonicalTrack("小号", 56, notes=phrase[:10])
        tracks = [sax, trumpet]
        votes = {0: {56, None}}
        self.assertEqual(_resolve_programs(votes, tracks, [guide]), {0: 56})
        self.assertFalse(_resolve_programs({0: {56, 57}}, tracks, [guide]))
        self.assertFalse(_resolve_programs(votes, tracks, [guide, sax]))
        self.assertFalse(_resolve_programs(votes, [sax], [guide]))
        trumpet.notes.append(phrase[0])
        self.assertFalse(_resolve_programs(votes, tracks, [guide]))


class BassUnisonTests(unittest.TestCase):
    def test_weak_doubles_keep_pedal_long_notes_and_confirmed_unisons(self):
        from unittest.mock import Mock, patch

        piano = CanonicalTrack("琴", role="piano", control_changes=[
            CanonicalCC(67, 127, 31.), CanonicalCC(67, 0, 31.8)])
        bass = CanonicalTrack("贝斯", program=32, role="bass")
        for i in range(8):
            t = 30. + i
            piano.notes.append(CanonicalNote(40, t, t + (.5 if i == 2 else .1), 45))
            bass.notes.append(CanonicalNote(40, t, t + .6, 60))
        guide = [bass, CanonicalTrack("同奏", notes=[piano.notes[3]])]

        def acoustic(v, paths, offset):
            v["a"] = np.zeros((len(v["b"]), 5, 15, 32))
            v["a"][:, 3] = 2.

        def block(v, *args):
            return v["b"].copy(), np.zeros(len(v["b"]), bool), {}, []

        module = "core.midi.voice_review.refine"
        with patch(module + ".acoustic", acoustic), patch(module + "._block", block):
            kept, low, muted = refine([piano, bass], [], guide, [], Mock(), lambda _: None, None)
        self.assertEqual([n.start for n in kept.notes], [31., 32., 33.])
        self.assertEqual(kept.control_changes, piano.control_changes)
        self.assertTrue(muted.default_muted)
        self.assertEqual(len(muted.notes), 5)
        self.assertEqual([n.velocity for n in low.notes], [64, 60, 60, 60, 64, 64, 64, 64])
        self.assertEqual(bass.notes[0].velocity, 60)


class BrassAdditionTests(unittest.TestCase):
    def target(self, program, *, protect=True):
        # 补音恰好与长号同拍，窗口里另有两条小号。
        parts = np.array([[1., 50, 1.2, 57, 0, 80],
                          [2., 67, 2.2, 56, 1, 80],
                          [4., 72, 4.2, 56, 2, 80]])
        extra = np.array([[1., 70, 1.2, program, 3, 80]])
        note, = _additions(parts, extra, np.array([.8]), np.zeros(1), False,
                           protect_lines=protect)
        return note[3]

    def test_nearest_same_instrument_or_family_fallback(self):
        self.assertEqual(self.target(56), 1)
        self.assertEqual(self.target(58), 0)
        self.assertEqual(self.target(56, protect=False), 0)


class OrchestraGapTests(unittest.TestCase):
    def test_conflicts_long_tails_and_repeated_partials(self):
        # 第一个候选紧接已由钢琴承接的乐句，第二个已有跨窗延音。
        pitches = [60, 61, 64, 64, 64, 64, 67, 69, 71]
        candidates = np.array([[2. * i, p, 2. * i + .3, 40, 1, 80]
                               for i, p in enumerate(pitches)])
        line = np.vstack(([0.4, 62, .6, 40, 1, 80], candidates))
        main = np.array([[0.4, 62, .6, 0, 0, 80]])
        scores = np.zeros((len(pitches), 16))
        scores[:, 5] = .9
        scores[-1, 5] = .2
        occupied = PitchTimeline([CanonicalNote(61, .1, 2.1)])
        extra = list(_guide_gaps(main, line, candidates, scores, occupied))
        self.assertEqual([(f, n.pitch) for f, n in extra], [(5, 67), (5, 69)])
        self.assertTrue(all(n.velocity < 80 for _, n in extra))
        scores[:, 8] = .95
        self.assertEqual(list(_guide_gaps(main, line, candidates, scores, occupied)), [])


class KeyboardViolinTests(unittest.TestCase):
    def test_mixed_track_preserves_keyboard_and_existing_unison(self):
        notes = np.array([[i * .2, 60 + i % 5, i * .2 + .15, 0, 0, 80]
                          for i in range(40)])
        guide = notes.copy()
        guide[:20, 3] = 40
        guide[20:, 3] = 7
        self.assertEqual(_duet_keyboard(notes, guide), 0)
        guide[20:, 3] = 6
        self.assertEqual(_duet_keyboard(notes, guide), 6)
        notes = np.vstack((notes, [0, 60, .15, 40, 1, 80]))
        net = Mock()
        logits = torch.full((len(notes), 16), -5.)
        logits[:20, 5] = 5.
        logits[2, 0] = 4.
        net.tag.return_value = logits
        selected, doubled = _piano_strings(net, notes, guide, None)
        self.assertEqual(selected, dict.fromkeys(range(1, 20), 40))
        self.assertEqual(doubled, {2})
        logits[:, 0] = 5.
        self.assertEqual(_piano_strings(net, notes, guide, None), ({}, set()))
