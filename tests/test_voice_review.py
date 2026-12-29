"""联合声部复核的乐器归属与齐奏保护。"""

import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from core.midi.recovery import PitchTimeline
from core.midi.mix_evidence import Candidate
from core.midi.voice_review.repeats import repeated_brass
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack
from core.midi.voice_review import review
from core.midi.voice_review.continuity import connect_wind_chords
from core.midi.voice_review.phrases import phrase_programs, protect_wind_lines
from core.midi.voice_review.orchestral import _duet_keyboard, _guide_gaps, _piano_strings
from core.midi.voice_review.refine import (
    _Addition, _additions, _align_slow_attacks, _balance_guitar_additions, _extend_piano, _fill_gaps,
    _events, _expressive, _missing_winds, _resolve_programs, _unsupported_layers, refine,
)
from core.midi.voice_review.strings import complete_strings, reconnect_strings


class UnweightedReviewTests(unittest.TestCase):
    def review(self, tracks, guide):
        with tempfile.TemporaryDirectory() as models:
            return review(tracks, [], guide, None, {}, models, Mock())

    def test_only_existing_unambiguous_wind_part_can_claim_another_track(self):
        notes = [CanonicalNote(62 + i % 3, i, i + .3) for i in range(16)]
        sax = CanonicalTrack("萨克斯", 64, notes=notes)
        trumpet = CanonicalTrack("小号", 56, notes=[CanonicalNote(67, 0., .1)])
        guide = CanonicalTrack("小号", 56, notes=notes[:9])
        tracks = [sax, trumpet]
        result = self.review(tracks, [guide])
        self.assertEqual(result[0].program, 56)
        self.assertEqual(result[0].notes, notes)
        self.assertEqual(sax.program, 64)
        self.assertEqual(self.review([sax], [guide]), [sax])
        self.assertEqual(self.review(tracks, [guide, sax]), tracks)
        partner = CanonicalTrack("长号", 57, notes=[CanonicalNote(50, 0., .1)])
        trombone = CanonicalTrack("长号", 57, notes=notes[:10])
        self.assertEqual(self.review([*tracks, partner], [guide, trombone]), [*tracks, partner])
        sax.control_changes = [CanonicalCC(11, 90, .1)]
        self.assertEqual(self.review(tracks, [guide]), tracks)


class StringCompletionTests(unittest.TestCase):
    def test_bowed_phrase_keeps_one_color_and_respects_real_winds(self):
        notes = [CanonicalNote(60 + j % 4, j * .2, j * .2 + .15, 80) for j in range(20)]
        piano = CanonicalTrack("钢琴", 0, notes=[CanonicalNote(48, 0., 2., 80)], role="piano")
        guide = [piano, CanonicalTrack("大提琴", 42, notes=notes[:8] + notes[9:]),
                 CanonicalTrack("小提琴", 40, notes=notes[8:9])]
        winds = CanonicalTrack("萨克斯", 65, notes=notes)
        tracks = [piano, winds]
        self.assertEqual(reconnect_strings(tracks, _events(guide + [winds]), _expressive, None), 0)
        self.assertEqual(reconnect_strings(tracks, _events(guide), _expressive, None), 20)
        self.assertIs(tracks[0], piano)
        self.assertEqual(tracks[1].program, 42)
        self.assertEqual(tracks[1].notes, notes)
        self.assertEqual(winds.program, 65)

    def test_two_guides_respect_held_notes_muted_notes_and_velocity(self):
        source = [CanonicalNote(62 + j % 5, 30 + j * .25, 30.2 + j * .25, 100) for j in range(23)]
        guide = _events([CanonicalTrack("弦乐", 40, notes=source)] * 2)
        raw = np.array([(n.start, n.pitch, n.end, .9) for n in source[:-1]])
        active = [CanonicalNote(n.pitch, n.start, n.end, 70) for n in source[10:]]
        original = CanonicalTrack("提琴", 40, notes=active)
        tracks = [original, CanonicalTrack("长音", 0, notes=[CanonicalNote(62, 29., 30.2, 65)]),
                  CanonicalTrack("待复核", 40, notes=[source[1]], default_muted=True)]
        raw[2, 3] = .15
        self.assertEqual(complete_strings(tracks, guide, raw, _expressive, None), 7)
        self.assertEqual(len(original.notes), 13)
        self.assertEqual([n.start for n in tracks[0].notes], [n.start for n in source[3:]])
        self.assertEqual({n.velocity for n in tracks[0].notes[:7]}, {62})
        self.assertEqual({n.velocity for n in tracks[0].notes[7:]}, {70})

    def test_abstain_for_different_instrument_or_bent_track(self):
        notes = [CanonicalNote(66 + j % 4, j * .3, j * .3 + .2, 90) for j in range(20)]
        guide = _events([CanonicalTrack("弦乐", 40, notes=notes)])
        raw = np.array([(n.start, n.pitch, n.end, .8) for n in notes])
        for program, bends in ((42, []), (40, [(0., 500)])):
            track = CanonicalTrack("提琴", program, notes=notes[:12], pitch_bends=bends)
            self.assertEqual(complete_strings([track], guide, raw, _expressive, None), 0)


class SlowAttackTests(unittest.TestCase):
    def test_move_chords_together_without_crossing_previous_window_release(self):
        notes = [CanonicalNote(60, 29.8, 30.01, 76)]
        notes.extend(CanonicalNote(60, t, t + .2, 71) for t in (30.02, 31., 32., 33.))
        notes.append(CanonicalNote(64, 31.01, 31.5, 58))
        track = CanonicalTrack("合奏弦乐", program=48, notes=notes)
        offsets = {(n.pitch, n.start): -.06 for n in notes}
        result = _align_slow_attacks(track, offsets)
        self.assertAlmostEqual(result.notes[0].start, 29.8)
        self.assertAlmostEqual(result.notes[1].start, 30.015)
        self.assertAlmostEqual(result.notes[2].start, 31. - .0225)
        self.assertAlmostEqual(result.notes[3].start - result.notes[2].start, .01)
        self.assertEqual(sorted((n.pitch, n.end, n.velocity) for n in notes),
                         sorted((n.pitch, n.end, n.velocity) for n in result.notes))

    def test_one_chord_cannot_authorize_an_entire_window(self):
        notes = [CanonicalNote(p, 1., 1.6, 70) for p in (60, 64, 67, 72)]
        track = CanonicalTrack("合奏弦乐", program=48, notes=notes)
        offsets = {(n.pitch, n.start): -.04 for n in notes}
        self.assertIs(_align_slow_attacks(track, offsets), track)


class PianoTailTests(unittest.TestCase):
    def test_extension_needs_audible_piano_and_respects_pedals_and_window(self):
        wave = np.sin(2 * np.pi * 440 * np.arange(32000) / 16000)
        notes = np.array([
            [.10, 69, .20, 0, 2, 75],  # 唯一可延长的专轨音
            [.10, 69, .20, 0, 3, 75],  # 其他轨的钢琴音色
            [.50, 69, .60, 0, 2, 75],  # 延长部分撞上弱音踏板
            [1.0, 69, 1.4, 0, 2, 75],  # 模型建议提前收尾
            [1.8, 69, 1.9, 0, 2, 75],  # 跨出当前采样窗口
        ])
        ends = np.array([.4, .4, .9, 1.1, 2.2])
        piano = (2, [(30.7, 30.8)])
        result = notes.copy()
        _extend_piano(result, ends, np.zeros_like(wave), piano, 30)
        np.testing.assert_array_equal(result, notes)
        _extend_piano(result, ends, wave, piano, 30)
        notes[0, 2] = .4
        np.testing.assert_array_equal(result, notes)


class GuideGapTests(unittest.TestCase):
    def test_guitar_additions_keep_relative_accents_and_never_boost(self):
        anchor = CanonicalTrack("吉他", 26, role="guitar", notes=[
            CanonicalNote(60, i, i + .2, 40) for i in range(12)
        ])
        guide = CanonicalTrack("吉他", 24, notes=[
            CanonicalNote(60, i, i + .2, 80) for i in range(12)
        ])
        notes = [CanonicalNote(64, i, i + .2, v)
                 for i, v in enumerate([60, 80, 100] * 2)]
        self.assertIs(_balance_guitar_additions(anchor, notes, []), notes)
        adjusted = _balance_guitar_additions(anchor, notes, [guide])
        self.assertEqual([n.velocity for n in adjusted], [30, 40, 50] * 2)
        self.assertEqual(notes[0].velocity, 60)
        self.assertIs(_balance_guitar_additions(anchor, adjusted, [guide]), adjusted)
        self.assertIs(_balance_guitar_additions(anchor, notes, [anchor]), notes)
        anchor.program = 0
        self.assertIs(_balance_guitar_additions(anchor, notes, [guide]), notes)

    def test_remote_entry_requires_same_program_and_confirmation(self):
        base = np.array([[.1, 65, .4, 26, 2, 80]])
        candidates = np.array([[4., 61, 4.3, 26, 0, 76], [5., 63, 5.3, 27, 0, 78]])
        args = base, candidates, np.array([.9, .95]), np.zeros(2), True
        self.assertFalse(list(_additions(*args)))
        note, = _additions(*args, confirmed={0, 1}, offset=30)
        self.assertTrue(note.distant)
        self.assertEqual(note.track, 2)
        self.assertEqual(note.note, CanonicalNote(61, 34., 34.3, 76))

    def test_gap_between_windows_keeps_held_notes_and_next_attack(self):
        kept = {0: [CanonicalNote(60, 29., 30.2)]}
        extra = {1: [CanonicalNote(61, 30.4, 30.6)]}
        pending = [_Addition(1, CanonicalNote(p, 30.1, 30.5), True, True)
                   for p in (60, 61, 62, 62)]
        _fill_gaps(pending, kept, extra, [CanonicalTrack("钢琴"), CanonicalTrack("吉他", 26)])
        self.assertEqual([n.pitch for n in extra[1]], [61, 62])
        self.assertLess(extra[1][1].velocity, pending[2].note.velocity)


class RepeatedPitchTests(unittest.TestCase):
    def test_repeated_upper_line_joins_existing_track_without_taking_unisons(self):
        guide = [CanonicalNote(p, t, t + .1, 85)
                 for offset in (0., 5.) for j in range(6)
                 for t in [offset + j * .2] for p in (60, 64, 76)]
        high = [n for n in guide if n.start >= 5 and n.pitch == 76]
        low = [CanonicalNote(55, 9 + j * .3, 9.1 + j * .3, 68) for j in range(18)]
        brass = CanonicalTrack("小号", 56, notes=[n for n in guide if n not in high])
        reed = CanonicalTrack("萨克斯", 65, notes=high + low)
        doubled = CanonicalTrack("同音", 0, notes=[high[0]])
        sketch = [CanonicalTrack("小号", 56, notes=guide), CanonicalTrack("簧管", 66, notes=[high[1]])]
        mix = [Candidate(n.pitch, n.start, n.end, .95) for n in high]
        out = repeated_brass([brass, reed, doubled], mix, sketch, None)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[1].notes, high[:2] + low)
        self.assertEqual(len(out[0].notes), len(brass.notes) + 4)
        self.assertIs(out[0].notes[-1], high[-1])
        self.assertEqual(reed.notes, high + low)

    def test_repeated_chords_require_another_pass_and_clear_neighboring_notes(self):
        notes = [CanonicalNote(p, t, t + .12, 80)
                 for offset in (0, 5) for j in range(6)
                 for t in [offset + j * .2] for p in (60, 64, 67)]
        guide = CanonicalTrack("小号", 56, notes=notes)
        missing = [n for n in notes if n.pitch == 67 and 5.2 <= n.start <= 5.6]
        kept = [n for n in notes if n not in missing]
        tracks = [CanonicalTrack("小号", 56, notes=kept)]
        mix = [Candidate(n.pitch, n.start, n.end, .9) for n in missing]
        self.assertIs(repeated_brass(tracks, mix[:-1], [guide], None), tracks)
        repaired = repeated_brass(tracks, mix, [guide], None)
        self.assertEqual(len(repaired[0].notes), len(notes))
        self.assertEqual(len(tracks[0].notes), len(kept))
        conflict = CanonicalNote(66, 5.41, 5.55, 76)
        tracks.append(CanonicalTrack("萨克斯", 65, notes=[conflict]))
        guide.notes.append(conflict)
        self.assertIs(repeated_brass(tracks, mix, [guide], None), tracks)

    def test_repeated_key_does_not_recolor_interleaved_guitar(self):
        # 钢琴连续重复同一键，漏掉最后一次。中间的拨弦没有键盘证据。
        notes = np.array([
            (i * 0.10, pitch, i * 0.10 + 0.09, 24, 0, 84)
            for i, pitch in enumerate([42, 42, 42, 50, 53, 50, 53, 42])
        ])
        guide = notes[:3].copy()
        guide[:, 3] = 0
        confidence = np.zeros((len(notes), 16))
        confidence[:, 0] = 0.35
        confidence[:, 3] = 0.65
        confidence[:3, 0] = 0.85
        confidence[:3, 3] = 0.15
        result = phrase_programs(notes, guide, confidence, confidence, confidence)
        np.testing.assert_array_equal(result, [0, 0, 0, 24, 24, 24, 24, 0])


class WindProgramTests(unittest.TestCase):
    def test_protect_detached_register_without_breaking_a_run(self):
        notes = [CanonicalNote(p, i * .1, i * .1 + .2)
                 for i, p in enumerate((36, 84, 86, 87, 89, 36))]
        source = CanonicalTrack("萨克斯", 64, notes=notes)
        result = [CanonicalTrack("小号", 56, notes=notes)]
        protect_wind_lines(result, [source], [0])
        self.assertEqual(result[0].notes, notes[1:-1])
        self.assertEqual(result[1].notes, [notes[0], notes[-1]])
        self.assertEqual(result[1].program, 64)

    def test_conservative_vote_needs_independent_support_even_with_unanimity(self):
        notes = [CanonicalNote(60, i, i + .2) for i in range(16)]
        sax = CanonicalTrack("萨克斯", 64, notes=notes)
        trumpet = CanonicalTrack("小号", 56, notes=[CanonicalNote(67, 0., .1)])
        guide = CanonicalTrack("小号", 56, notes=notes[:9])

        def vote(*guides):
            return _resolve_programs({0: {56}}, [sax, trumpet], guides, conservative=True)

        self.assertEqual(vote(guide), {0: 56})
        self.assertFalse(vote(guide, sax))
        self.assertFalse(vote())
        sax.pitch_bends = [(0., 500)]
        self.assertFalse(vote(guide))
        sax.pitch_bends = []
        sax.control_changes = [CanonicalCC(11, 90, .1)]
        self.assertFalse(vote(guide))
        sax.control_changes = []
        sax.role = "vocals"
        self.assertFalse(vote(guide))

    def test_octave_line_stops_at_unpaired_note_and_rests(self):
        times = [i / 5 for i in range(10)] + [4., 4.2, 4.4]
        upper = [CanonicalNote(60 + i % 3, t, t + .1) for i, t in enumerate(times)]
        lower = [CanonicalNote(n.pitch - 12, n.start, n.end)
                 for i, n in enumerate(upper) if i != 6]
        source = CanonicalTrack("高音萨克斯", 64, notes=upper)
        partner = CanonicalTrack("次中音萨克斯", 66, notes=lower)
        result = [CanonicalTrack("小号", 56, notes=upper), partner]
        protect_wind_lines(result, [source, partner], [0])
        self.assertEqual(result[0].notes, upper[6:])
        self.assertEqual(result[2].notes, upper[:6])
        self.assertEqual(result[2].program, 64)
        self.assertEqual(len(source.notes), 13)

    def test_wind_chord_keeps_distant_notes_and_dedicated_parts(self):
        wind = CanonicalTrack("小号", 56, role="recovered", notes=[CanonicalNote(67, 2., 2.2)])
        other = CanonicalTrack("伴奏", 16, notes=[
            CanonicalNote(63, 2., 2.2), CanonicalNote(40, 2., 2.2),
            CanonicalNote(65, 3., 3.2)])
        keys = CanonicalTrack("钢琴", 0, role="piano", notes=[CanonicalNote(70, 2., 2.2)])
        tracks = [wind, other, keys]
        guide = np.array([[n.start, n.pitch, n.end, 56, 0, 80]
                          for n in other.notes + keys.notes])
        self.assertEqual(connect_wind_chords(tracks, guide, [wind]), 1)
        self.assertEqual([n.pitch for n in tracks[1].notes], [40, 65])
        self.assertEqual(tracks[-1].program, 56)
        self.assertEqual(tracks[-1].notes, [other.notes[0]])

    def test_missing_section_respects_held_pitch_and_mix_evidence(self):
        # 上一窗的长音仍在响，另一路没有确认最后一个起音。
        held = CanonicalTrack("弦乐", 48, notes=[CanonicalNote(60, 29., 30.7)])
        guide = np.array([[i * .2, 60 + i, i * .2 + .1, 56, 1, 90]
                          for i in range(8)])
        mix = guide[:, :4].copy()
        mix[:, 3] = .8
        mix[-1, 3] = .1
        block = (30, guide, np.full(8, .6), mix)
        added, = _missing_winds([held], [block, block])
        self.assertEqual(added.program, 56)
        self.assertEqual([n.pitch for n in added.notes], list(range(61, 67)))
        self.assertTrue(all(n.start > 30. and n.velocity < 90 for n in added.notes))
        mix[1, 3] = .1
        self.assertFalse(_missing_winds([held], [block]))

    def test_flute_requires_a_playable_register_and_limits_loud_chord_tones(self):
        def restore(program, start_pitch):
            line = np.array([[i * .2, start_pitch + i, i * .2 + .15, program, 1, 100]
                             for i in range(8)])
            mix = line[:, :4].copy()
            mix[:, 3] = .8
            return _missing_winds([], [(0, line, np.full(8, .7), mix)])

        self.assertFalse(restore(72, 82))
        self.assertFalse(restore(73, 98))
        flute, = restore(73, 78)
        self.assertEqual(flute.program, 73)
        other = CanonicalTrack("弦乐", 48, role="other", notes=[
            CanonicalNote(82, 0., .1, 102), CanonicalNote(83, .2, .3, 32)])
        tracks = [flute, other]
        guide = np.array([[n.start, n.pitch, n.end, 73, 1, 90] for n in other.notes])
        self.assertEqual(connect_wind_chords(tracks, guide, [flute]), 2)
        self.assertEqual([n.velocity for n in tracks[1].notes], [flute.notes[0].velocity, 32])
        self.assertEqual(other.notes[0].velocity, 102)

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


class LayerTests(unittest.TestCase):
    def test_keeps_solo_held_notes_unisons_and_repeated_tone(self):
        # 第一个音独奏，第二个已在原声延续，第三个有速写同音。
        b = np.array([[i, 60 + i, i + .3, 52, 0, 90] for i in range(9)]
                     + [[.5, 48, 10, 32, 1, 70]])
        weak = b[:, 4] == 0
        v = dict(b=b, raw=np.array([[.1, 61, 1.2, .7]]),
                 g=np.array([[2, 62, 2.4, 24, 0, 70]]))
        self.assertEqual(list(_unsupported_layers(v, weak, [0])), list(range(3, 9)))
        self.assertFalse(list(_unsupported_layers(v, weak, [1])))
        v["g"][0, 3] = 52
        self.assertFalse(list(_unsupported_layers(v, weak, [0])))
        v["g"][0, 3] = 24
        b[3:7, 1] = 63
        self.assertFalse(list(_unsupported_layers(v, weak, [0])))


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
            n = len(v["b"])
            return v["b"].copy(), np.zeros(n, bool), {}, [], np.zeros(len(v["c"])), np.zeros((n, 39))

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
        return note.track

    def test_nearest_same_instrument_or_family_fallback(self):
        self.assertEqual(self.target(56), 1)
        self.assertEqual(self.target(58), 0)
        self.assertEqual(self.target(56, protect=False), 0)

    def test_conservative_brass_needs_a_clear_line(self):
        def targets(program=56, source=56, confidence=.8, reed=50, protect=True, onset=1.):
            parts = np.array([[onset, 65, onset + .1, source, 0, 80],
                              [2., reed, 2.2, 65, 1, 80]])
            extra = np.array([[2., 70, 2.2, program, 2, 80]])
            return [row.track for row in _additions(
                parts, extra, np.array([confidence]), np.zeros(1), True,
                protect_lines=protect)]

        self.assertEqual(targets(), [0])
        self.assertEqual(targets(57, 57), [0])
        self.assertEqual(targets(60, 60), [])
        self.assertEqual(targets(source=57), [])
        self.assertEqual(targets(reed=67), [])
        self.assertEqual(targets(confidence=.5), [])
        self.assertEqual(targets(protect=False), [])
        self.assertEqual(targets(onset=5.), [])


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
