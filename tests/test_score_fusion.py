"""交响模式速写互证的触发、保护和去重。"""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from core.midi.instrumentation import Palette
from core.midi.schema import CanonicalCC
from core.midi.schema import CanonicalNote as Note
from core.midi.schema import CanonicalTrack as Track
from core.midi.score_fusion import _keyboard_phrases, fuse_score, restore_string_line, restore_string_unisons
from core.midi.wind_fusion import (
    _split_sax_line,
    complete_brass,
    extend_alto_solo,
    recover_missing_woodwinds,
    restore_brass_chords,
    restore_sax_descent,
    restore_woodwind_phrases,
)


class OctaveRunTests(unittest.TestCase):
    def setUp(self):
        self.piano = Track("钢琴", 0, role="piano", notes=[Note(48, 0, 1)])
        self.notes = [Note(65 + i % 4, 2 + i / 8, 2.1 + i / 8) for i in range(16)]
        self.wind = Track("补音", 73, role="recovered", notes=self.notes[:8])
        self.voice = Track("补音", 52, role="recovered", notes=self.notes[8:])
        upper = [replace(n, pitch=n.pitch + 12) for n in self.notes]
        self.keys = Track("键盘", 0, notes=self.notes + upper)

    def test_merge_consecutive_octave_phrases_only(self):
        tracks = [self.piano, self.voice, self.wind]
        piano, part = _keyboard_phrases(tracks, lambda: [self.keys])
        self.assertIs(piano, self.piano)
        self.assertEqual((part.program, part.notes), (0, self.notes))
        simultaneous = replace(self.voice, notes=self.wind.notes)
        self.assertEqual(len(_keyboard_phrases([piano, self.wind, simultaneous], lambda: [self.keys])), 3)

    def test_require_doubling_and_preserve_original_parts(self):
        for source, guide in (
            (self.voice, [replace(self.keys, notes=self.notes)]),
            (self.voice, [self.keys, self.voice]),
            (replace(self.wind, role="wind"), [self.keys]),
            (replace(self.voice, role="vocals"), [self.keys]),
            (replace(self.wind, pitch_bends=[(2., 500)]), [self.keys]),
        ):
            tracks = [self.piano, source]
            self.assertEqual(_keyboard_phrases(tracks, lambda: guide), tracks)


class StringLineTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        anchors = [Note(65 + i % 3, i / 4, i / 4 + .2) for i in range(12)]
        self.tracks = [Track("弦乐组", 48, notes=anchors)]
        self.missing = [Note(72 + i % 3, 4 + i, 4.8 + i, 88) for i in range(6)]
        self.guide = [Track("速写", 50, notes=anchors + self.missing)]
        self.wave = np.zeros(11 * 16000)
        for n in self.missing:
            phase = 2 * np.pi * 440 * 2 ** ((n.pitch - 69) / 12) * np.arange(12800) / 16000
            start = int(n.start * 16000)
            self.wave[start:start + len(phase)] = .1 * sum(np.sin(j * phase) for j in (1, 2, 3))

    def test_returns_only_when_the_stem_covers_repeated_gaps(self):
        piano = Track("钢琴", 0, notes=[replace(n, end=n.start + .2) for n in self.missing])
        tracks = self.tracks + [piano]
        after = restore_string_line(tracks, self.missing, self.guide, lambda: self.wave)
        self.assertIs(after[1], piano)
        self.assertEqual(after[0].notes[12:], [replace(n, velocity=50) for n in self.missing])
        for before, wave in ((after, self.wave), (tracks, self.wave * 0),
                             (self.tracks + [replace(piano, notes=self.missing)], self.wave)):
            self.assertIs(restore_string_line(before, self.missing, self.guide, lambda: wave), before)

    def test_skip_without_consensus_or_when_part_is_protected(self):
        load = Mock()
        for target, mix, guide in (
            (self.tracks, [], self.guide),
            (self.tracks, self.missing, [replace(self.guide[0], program=40)]),
            ([replace(self.tracks[0], pitch_bends=[(0, 1)])], self.missing, self.guide),
            (self.tracks + [Track("静音", 48, notes=self.missing, default_muted=True)],
             self.missing, self.guide),
        ):
            self.assertIs(restore_string_line(target, mix, guide, load), target)
        load.assert_not_called()


class StringUnisonTests(unittest.TestCase):
    def setUp(self):
        self.n = Note(67, 1, 1.7, 88)
        self.strings = Track("弦乐", 48, notes=[Note(62, 0, .6)])
        self.raw = replace(self.strings, notes=[*self.strings.notes, self.n])
        self.piano = Track("钢琴", 0, notes=[Note(67, 1.02, 1.4)], role="piano")
        self.guide = Track("小提琴", 40, notes=[Note(67, .98, 1.74)])

    def test_restore_only_once_and_keep_keyboard_unchanged(self):
        before = [self.piano, self.strings]
        after = restore_string_unisons(before, [self.raw], before, [self.guide])
        self.assertIs(after[0], self.piano)
        self.assertEqual(len(after), 2)
        self.assertEqual(after[1].notes, [*self.strings.notes, replace(self.n, velocity=50)])
        self.assertEqual(len(self.strings.notes), 1)
        self.assertIs(restore_string_unisons(after, [self.raw], before, [self.guide]), after)

    def test_only_dedicated_guitar_can_confirm_a_lost_string_unison(self):
        guitar = replace(self.piano, name="木吉他", role="guitar", program=24)
        before = [guitar, self.strings]
        after = restore_string_unisons(before, [self.raw], before, [self.guide])
        self.assertIs(after[0], guitar)
        self.assertEqual(len(after[1].notes), 2)
        for other in (replace(guitar, role="other"), replace(guitar, program=32),
                      replace(guitar, default_muted=True)):
            tracks = [other, self.strings]
            self.assertIs(restore_string_unisons(tracks, [self.raw], tracks, [self.guide]), tracks)

    def test_keep_expression_muting_and_later_edits(self):
        for track, raw, piano, guide in (
            (self.strings, self.raw, self.piano, replace(self.guide, program=52)),
            (self.strings, self.raw, replace(self.piano, role="other"), self.guide),
            (self.strings, replace(self.raw, default_muted=True), self.piano, self.guide),
            (self.strings, replace(self.raw, name="另一轨"), self.piano, self.guide),
            (replace(self.strings, pitch_bends=[(0, 200)]), self.raw, self.piano, self.guide),
            (replace(self.strings, default_muted=True), self.raw, self.piano, self.guide),
        ):
            current = [piano, track]
            self.assertIs(restore_string_unisons(current, [raw], current, [guide]), current)
        current = [self.piano, self.strings]
        for earlier in ([self.raw], [Track("长音", 41, notes=[Note(67, .8, 1.21)])]):
            self.assertIs(restore_string_unisons(current, [self.raw], earlier, [self.guide]), current)

    def test_uncertain_release_needs_another_string_in_the_chord(self):
        guide = [replace(self.guide, notes=[Note(67, 1, 2.5)])]
        current = [self.piano, self.strings]
        self.assertIs(restore_string_unisons(current, [self.raw], current, guide), current)
        current[1] = replace(self.strings, notes=[Note(62, 1, 1.72)])
        result = restore_string_unisons(current, [self.raw], current, guide)
        self.assertEqual(len(result[1].notes), 2)


class BrassChordTests(unittest.TestCase):
    def setUp(self):
        self.brass = [
            Track(name, program, notes=[Note(pitch, i, i + .2, vel) for i in range(8, 16)])
            for name, program, pitch, vel in (("小号", 56, 72, 90), ("长号", 57, 55, 70))
        ]
        self.notes = [Note(pitch, i, i + .2, 100) for i in range(4) for pitch in (72, 55)]
        self.keys = Track("键盘", 0, notes=self.notes)
        self.guide = [replace(t, notes=self.notes[i::2] + t.notes) for i, t in enumerate(self.brass)]

    def test_return_both_parts_without_new_tracks_or_duplicate_notes(self):
        muted = replace(self.keys, default_muted=True)
        before = [self.keys, *self.brass, muted]
        after = restore_brass_chords(before, before, self.guide, ())
        self.assertEqual(len(after), 3)
        self.assertIs(after[-1], muted)
        for i, t in enumerate(self.brass):
            moved = [replace(n, velocity=t.notes[0].velocity) for n in self.notes[i::2]]
            self.assertEqual(after[i], replace(t, notes=moved + t.notes))
        self.assertIs(restore_brass_chords(after, before, self.guide, ()), after)

    def test_leave_entire_phrase_when_either_part_is_uncertain(self):
        high, low = self.brass
        lead, bass = self.guide
        for target, keys, guide, held in (
            (low, self.keys, [lead, bass, self.keys], ()),
            (low, self.keys, [lead, replace(bass, notes=bass.notes[1:])], ()),
            (low, self.keys, [lead, replace(bass, notes=bass.notes[:-1])], ()),
            (low, self.keys, [lead, replace(bass, notes=bass.notes + self.notes[:1])], ()),
            (low, self.keys, self.guide, [{"source": self.keys.name, "program": 0}]),
            (low, replace(self.keys, role="piano"), self.guide, ()),
            (low, replace(self.keys, pitch_bends=[(0, 50)]), self.guide, ()),
            (replace(low, default_muted=True), self.keys, self.guide, ()),
            (replace(low, control_changes=[CanonicalCC(11, 80, 0)]), self.keys, self.guide, ()),
            (replace(low, notes=[Note(55, .1, .3)] + low.notes), self.keys, self.guide, ()),
        ):
            tracks = [high, target, keys]
            self.assertIs(restore_brass_chords(tracks, self.brass, guide, held), tracks)


class BrassTests(unittest.TestCase):
    def setUp(self):
        anchors = [Note(60 + i % 3, i, i + .4, 72) for i in range(8)]
        self.brass = Track("小号", 56, notes=anchors)
        self.guitar = Track("吉他", 26, notes=[Note(65, 2.5, 2.9, 95)])
        self.line = [replace(n, velocity=80) for n in anchors]
        self.line.extend([Note(65, 2.5, 2.9), Note(62, 2.1, 2.4), Note(65, 16, 16.3), Note(69, 3, 5)])
        self.guide = Track("铜管组", 61, notes=self.line)

    def test_keep_both_voices_and_avoid_collisions(self):
        tracks = [self.brass, self.guitar]
        result = complete_brass(tracks, self.line, [self.guide], Palette())
        self.assertIs(result[1], self.guitar)
        self.assertEqual(result[0].program, 56)
        self.assertEqual(len(self.brass.notes), 8)
        self.assertEqual(len(result[0].notes), 9)
        self.assertEqual(result[0].notes[3], Note(65, 2.5, 2.9, 61))
        self.assertIs(complete_brass(result, self.line, [self.guide], Palette()), result)

    def test_ambiguous_or_protected_brass(self):
        for target in (replace(self.brass, default_muted=True), replace(self.brass, pitch_bends=[(0, 20)]),
                       replace(self.brass, control_changes=[CanonicalCC(11, 80, 0)])):
            tracks = [target]
            self.assertIs(complete_brass(tracks, self.line, [self.guide], Palette()), tracks)
        tracks = [self.brass]
        for guide, mix, palette in (([self.guide] * 2, self.line, Palette()),
                                    ([self.guide], self.brass.notes, Palette()),
                                    ([self.guide], self.line, Palette("exact", (56,)))):
            self.assertIs(complete_brass(tracks, mix, guide, palette), tracks)


class AcousticBassTests(unittest.TestCase):
    def test_change_timbre_only_for_consistent_double_bass(self):
        notes = [Note(33 + i % 8, i / 2, i / 2 + .4, 60 + i) for i in range(48)]
        bass = Track("电贝斯", 33, role="bass", notes=notes)
        guide = Track("低音提琴", 32, notes=notes)
        result = fuse_score([bass], notes, lambda: [guide], Palette())
        self.assertEqual(result[0].program, 32)
        self.assertEqual(result[0].notes, notes)
        self.assertEqual(bass.program, 33)

        for source, sketch, mix, palette in (
            (bass, [guide], notes, Palette("exact", (33,))),
            (bass, [guide], notes, Palette("family", ("贝斯",))),
            (bass, [guide], notes[:12], Palette()),
            (bass, [guide, Track("钢琴", 0, notes=notes)], notes, Palette()),
            (bass, [guide, replace(guide, program=33)], notes, Palette()),
            (bass, [replace(guide, notes=notes[:15])], notes, Palette()),
            (replace(bass, notes=notes[:20]), [guide], notes, Palette()),
            (replace(bass, pitch_bends=[(0, 300)]), [guide], notes, Palette()),
        ):
            self.assertEqual(fuse_score([source], mix, lambda: sketch, palette), [source])


class FragmentedSaxTests(unittest.TestCase):
    def setUp(self):
        self.notes = [Note(60 + i % 7, i / 4, i / 4 + .2, 60 + i) for i in range(60)]
        self.sax = Track("独奏", 66, notes=self.notes)
        self.parts = [Track("高音萨克斯", 64, notes=self.notes[:20] + self.notes[40:]),
                      Track("单簧管", 71, notes=self.notes[20:40])]

    def test_reconnects_window_changes_without_moving_chord_or_retiming(self):
        held = Note(45, 6, 8)
        self.parts[1].notes = [*self.parts[1].notes, held]
        guide = replace(self.sax, notes=[n for i, n in enumerate(self.notes) if i != 26])
        chord, solo = restore_woodwind_phrases(self.parts, self.notes, [guide], Palette())
        self.assertEqual(chord.notes, [held])
        self.assertEqual(solo.program, 66)
        self.assertEqual(solo.notes, self.notes)

    def test_protects_answering_parts_competing_guides_and_instrument_locks(self):
        answers = [replace(self.parts[0], notes=self.notes[:30]),
                   replace(self.parts[1], notes=self.notes[30:])]
        for parts, guide, palette in (
            (answers, [self.sax], Palette()),
            (self.parts, [self.sax, Track("同度", 0, notes=self.notes)], Palette()),
            (self.parts, [self.sax, Track("合奏", 56, notes=self.notes)], Palette()),
            (self.parts, [self.sax], Palette("exact", (64, 71))),
            (self.parts, [self.sax], Palette("family", ("管乐",))),
        ):
            self.assertIs(restore_woodwind_phrases(parts, self.notes, guide, palette), parts)


class SaxAndTrumpetTests(unittest.TestCase):
    def test_descent_requires_one_continuous_solo_with_no_synth_support(self):
        earlier = [Note(64 + i % 5, i / 5, i / 5 + .16) for i in range(32)]
        head = [Note(82, 8.8, 9.1), Note(85, 9.1, 10.)]
        tail = [Note(84 - i * 3, 10 + i / 5, 10.18 + i / 5) for i in range(9)]
        alto = Track("中音", 65, notes=earlier)
        brass = Track("铜管", 56, notes=head)
        lead = Track("主奏", 80, notes=tail)
        guide = Track("速写", 66, notes=earlier + head + tail)
        mix = head + tail
        joined = restore_sax_descent([alto, brass, lead], mix, [guide])
        self.assertEqual(joined, [replace(alto, notes=guide.notes)])
        for source, sketch, raw in (
            (lead, [guide, lead], mix),
            (lead, [replace(guide, notes=earlier + tail)], mix),
            (lead, [guide], []),
            (replace(lead, pitch_bends=[(10., 500)]), [guide], mix),
            (replace(lead, notes=tail + [Note(65, 10., 10.1)]), [guide], mix),
            (replace(lead, notes=tail + [Note(65, 18., 19.)]), [guide], mix),
        ):
            parts = [alto, brass, source]
            self.assertIs(restore_sax_descent(parts, raw, sketch), parts)

    def split(self, pitches, guide, solo=()):
        notes = [Note(p, 1, 1.2, 80) for p in pitches]
        sax = Track("萨克斯", 66, notes=[Note(p, 1, 1.2, 84) for p in solo])
        brass = Track("小号", 56, notes=[Note(p, 1.02, 1.2, 84) for p in guide])
        return _split_sax_line(
            [(64, n) for n in notes], {0: 64}, sax, [sax, brass], Track("小号", 56)
        )

    def test_dense_trumpet_needs_distinct_chord_tones(self):
        guide = [60, 61, 64, 65, 67, 72]
        line, chord = self.split([60, 64, 67, 70], guide)
        self.assertEqual([n.pitch for n in chord], [60, 64, 67])
        self.assertEqual([n.pitch for n in line], [70])
        for notes in ([60], [60, 64], [60, 64, 72], [60, 61, 64]):
            self.assertFalse(self.split(notes, guide)[1])
        self.assertFalse(self.split([60, 64, 67], guide, solo=[67])[1])


class AltoContinuationTests(unittest.TestCase):
    def setUp(self):
        from core.midi.mix_evidence import Candidate

        self.line = [Note(60 + i % 8, i / 5, i / 5 + .16) for i in range(64)]
        self.mix = [Candidate(n.pitch, n.start, n.end, .8) for n in self.line]
        self.guide = Track("速写", 66, notes=self.line)
        self.alto = Track("中音", 65, notes=self.line[:32])
        self.trumpet = Track("小号", 56, notes=self.line[40:52])
        self.sax = Track("萨克斯组", 64, notes=self.line[52:])

    def test_rejoins_single_line_but_leaves_brass_and_its_doubles(self):
        chord = [Note(p, 6.4, 6.6) for p in (59, 68)]
        trumpet = replace(self.trumpet, notes=chord + self.trumpet.notes)
        doubled = self.line[45]
        backing = replace(trumpet, notes=chord + [doubled])
        brass, alto = extend_alto_solo([self.alto, trumpet, self.sax], self.mix,
                                       [self.guide, backing], Palette())
        self.assertEqual(brass.notes, chord + [doubled])
        self.assertEqual(alto.program, 65)
        self.assertEqual([n.start for n in alto.notes], [n.start for n in self.line if n != doubled])
        self.assertEqual(alto.notes[-12:], self.sax.notes)
        self.assertTrue(all(n.velocity < 80 for n in alto.notes[32:40]))

    def test_does_not_extend_into_new_solo_controls_or_locked_parts(self):
        for source, sketch, palette in (
            (self.sax, [self.guide, self.sax], Palette()),
            (replace(self.sax, pitch_bends=[(11., 64)]), [self.guide], Palette()),
            (self.sax, [self.guide], Palette("exact", (64, 65))),
            (self.sax, [replace(self.guide, notes=self.line[:32] + self.line[42:])], Palette()),
        ):
            tracks = [self.alto, source]
            self.assertIs(extend_alto_solo(tracks, self.mix, sketch, palette), tracks)


class MissingWoodwindTests(unittest.TestCase):
    def setUp(self):
        from core.midi.mix_evidence import Candidate

        self.line = [Note(67 + i % 5, i / 4, i / 4 + .2) for i in range(24)]
        self.mix = [Candidate(n.pitch, n.start, n.end, .8) for n in self.line]
        self.wind = Track("长笛", 73, notes=self.line)

    def test_bridges_a_missing_line_without_taking_unisons_or_dedicated_notes(self):
        solo, doubled, fixed = self.line[4:7]
        source = Track("弦乐", 48, notes=[solo, doubled])
        guitar = Track("吉他", 26, role="guitar", notes=[fixed])
        choir = Track("合唱", 52, notes=[doubled])
        kept, dedicated, wind = recover_missing_woodwinds(
            [source, guitar], self.mix, [self.wind, choir], Palette())
        self.assertEqual(kept.notes, [doubled])
        self.assertIs(dedicated, guitar)
        self.assertEqual((wind.program, wind.role, len(wind.notes)), (73, "recovered", 22))
        self.assertIs(wind.notes[4], solo)
        self.assertLess(wind.notes[0].velocity, self.line[0].velocity)
        self.assertEqual(source.notes, [solo, doubled])

    def test_keeps_the_choir_intact_and_extends_the_existing_flute(self):
        n = self.line[3]
        voice = Track("人声", 52, notes=[n, replace(n, start=n.end + .08, end=n.end + .3)])
        sparse = Track("原笛", 73, notes=self.line[:1])
        kept, wind = recover_missing_woodwinds([voice, sparse], self.mix, [self.wind], Palette())
        self.assertIs(kept, voice)
        self.assertEqual((wind.name, len(wind.notes)), ("原笛", 23))
        self.assertIs(wind.notes[0], self.line[0])

    def test_requires_independent_evidence_and_an_unlocked_missing_part(self):
        for parts, mix, guide, palette in (
            ([], self.mix[:17], [self.wind], Palette()),
            ([], [m._replace(confidence=.3) for m in self.mix], [self.wind], Palette()),
            ([], self.mix, [self.wind, replace(self.wind, program=56)], Palette()),
            ([], self.mix, [self.wind], Palette("family", ("管乐",))),
            ([], self.mix, [self.wind], Palette("exact", (73,))),
            ([replace(self.wind, notes=self.line[:1], default_muted=True)], self.mix, [self.wind], Palette()),
            ([replace(self.wind, notes=self.line[:5])], self.mix, [self.wind], Palette()),
        ):
            self.assertIs(recover_missing_woodwinds(parts, mix, guide, palette), parts)


class WoodwindPhraseTests(unittest.TestCase):
    def setUp(self):
        self.line = [Note(63 + i % 7, i * .25, i * .25 + .2) for i in range(24)]
        self.guide = Track("长笛", 73, notes=self.line)
        self.chord = Note(55, 3., 3.2)
        self.parts = [Track("小提琴", 40, notes=self.line[:12]),
                      Track("合唱", 52, notes=[self.chord, *self.line[12:]])]

    def test_rejoins_whole_phrases_but_keeps_an_independent_chord_note(self):
        chord, flute = restore_woodwind_phrases(self.parts, self.line, [self.guide], Palette())
        self.assertEqual((chord.program, chord.notes), (52, [self.chord]))
        self.assertEqual((flute.program, flute.notes), (73, self.line))
        self.assertEqual(len(self.parts[1].notes), 13)

    def test_preserves_confirmed_choir_in_a_mixed_part(self):
        harmony = [replace(n, pitch=n.pitch - 3) for n in self.line]
        mixed = Track("合唱", 52, notes=self.line + harmony)
        choir = Track("合唱", 52, notes=harmony)
        kept, wind = restore_woodwind_phrases([mixed], self.line, [self.guide, choir], Palette())
        self.assertEqual(kept.notes, harmony)
        self.assertEqual((wind.program, wind.notes), (73, self.line))

    def test_rejoins_fragmented_unison_only_with_mix_and_stem_evidence(self):
        # 三种音色轮流接力，合谱时两音被吉他覆盖。补音轨上的木管不能阻止复核。
        sources = [Track(str(i), p, notes=self.line[i::3]) for i, p in enumerate((0, 16, 52))]
        unison = self.line[6:8]
        guitar = Track("吉他", 24, notes=unison, role="guitar")
        restored = Track("补音", 73, notes=self.line[-1:], role="recovered", source_engine="consensus")
        parts = [replace(t, notes=[n for n in t.notes if n not in unison + restored.notes])
                 for t in sources] + [restored, guitar]
        for mix, count in ((self.line, 24), (self.line[:6] + self.line[8:], 22)):
            backing, solo = restore_woodwind_phrases(parts, mix, [self.guide], Palette(), original=sources)
            self.assertIs(backing, guitar)
            self.assertEqual((solo.program, len(solo.notes)), (73, count))
            if count == 24:
                self.assertEqual([n.start for n in solo.notes], [n.start for n in self.line])
                self.assertLess(solo.notes[6].velocity, unison[0].velocity)
        locked = Palette("exact", (0, 16, 24, 52, 73))
        self.assertIs(restore_woodwind_phrases(parts, self.line, [self.guide], locked,
                                              original=sources), parts)

    def test_abstains_on_ambiguous_parts_controls_and_conflicting_repeats(self):
        violin, choir = self.parts
        for parts, sketch in (
            (self.parts, [self.guide, replace(self.guide, program=56)]),
            (self.parts, [self.guide, replace(self.guide, program=0)]),
            ([replace(violin, default_muted=True), choir], [self.guide]),
            ([replace(violin, control_changes=[CanonicalCC(11, 95, .2)]), choir], [self.guide]),
            ([replace(violin, notes=[*violin.notes, Note(self.line[12].pitch, 2.96, 3.02)]),
              choir], [self.guide]),
        ):
            self.assertIs(restore_woodwind_phrases(parts, self.line, sketch, Palette()), parts)

    def test_respects_instrument_lock_and_requires_original_attacks(self):
        for palette, mix in ((Palette("exact", (40, 52, 73)), self.line),
                             (Palette("family", ("弦乐",)), self.line),
                             (Palette(), self.line[:5])):
            self.assertIs(restore_woodwind_phrases(self.parts, mix, [self.guide], palette), self.parts)


class ScoreFusionTests(unittest.TestCase):
    def test_solo_moves_adjacent_attacks_together_and_reserves_the_next_attack(self):
        from core.midi.recovery import index_onsets
        from core.midi.wind_fusion import _align_solo

        line = [Note(60 + i, i * .1, (i + 1) * .1) for i in range(5)]
        # 两个音都要推后 80 ms，第三个音有原声支持，不可挤掉。
        guide = {i: replace(line[i], start=line[i].start + .08) for i in (1, 2)}
        raw = index_onsets((n.pitch, n.start) for n in [*guide.values(), line[3]])
        result = _align_solo(line, guide, raw)
        self.assertAlmostEqual(result[1].start, .18)
        self.assertAlmostEqual(result[2].start, .25)
        self.assertEqual(result[3:], line[3:])
        self.assertTrue(all(a.end == b.start for a, b in zip(result[1:], result[2:])))

    def test_solo_interpolates_only_between_anchors_in_the_same_phrase(self):
        from core.midi.recovery import index_onsets
        from core.midi.wind_fusion import _align_solo

        line = [Note(60 + i, t, t + .2) for i, t in enumerate((0, .3, .6, .9, 1.2, 2.2, 2.5))]
        guide = {i: replace(line[i], start=line[i].start - .1) for i in (1, 3, 5, 6)}
        raw = index_onsets((n.pitch, n.start) for n in guide.values())
        self.assertEqual(_align_solo(line, guide, raw)[2], line[2])
        guide[0] = replace(line[0], start=.1)
        guide[4] = replace(line[4], start=1.1)
        raw = index_onsets((n.pitch, n.start) for n in guide.values())
        result = _align_solo(line, guide, raw)
        self.assertAlmostEqual(result[2].start, .5)
        self.assertEqual(result[0].start, line[0].start)
        self.assertEqual(result[5].start, line[5].start)

    def test_solo_keeps_room_for_an_independent_short_attack(self):
        from core.midi.recovery import index_onsets
        from core.midi.wind_fusion import _align_solo, _fill_solo_gaps

        line = [Note(60, 0, .2), Note(62, .2, .37), Note(64, .6, .8)]
        guide = [Note(62, .28, .38), Note(63, .38, .55)]
        raw = index_onsets((n.pitch, n.start) for n in guide)
        pairs = {1: guide[0]}
        aligned = _align_solo(line, pairs, raw)
        result = _fill_solo_gaps(aligned, guide, pairs, raw, {})
        self.assertEqual([n.pitch for n in result], [60, 62, 63, 64])
        self.assertEqual(result[1].end, line[1].end)

    def test_solo_phrase_uses_neighboring_attacks_without_crushing_grace_notes(self):
        from core.midi.recovery import index_onsets
        from core.midi.wind_fusion import _align_solo

        line = [Note(60 + i, i / 4, (i + 1) / 4, 75) for i in range(15)]
        guide = {i: replace(n, start=n.start + .14, end=n.end + .14) for i, n in enumerate(line)}
        # 速写给出整句，原声未能分辨其中三个音，另一个起音明确支持分轨。
        raw = index_onsets([(n.pitch, n.start) for i, n in guide.items() if i not in (0, 5, 9)]
                           + [(line[10].pitch, line[10].start)])
        result = _align_solo(line, guide, raw)
        self.assertEqual(result[0], line[0])
        self.assertEqual(result[5].start, guide[5].start)
        self.assertEqual(result[5].end, result[6].start)
        self.assertEqual(result[9:11], line[9:11])
        self.assertTrue(all(a.end <= b.start for a, b in zip(result, result[1:])))
        self.assertEqual(_align_solo(line, guide, {}), line)

    def test_single_wind_line_recovers_window_changes_without_replacing_attacks(self):
        notes = [Note(60 + i % 8, i * .5, i * .5 + .35, 68) for i in range(60)]
        parts = [Track("分窗", p, notes=[n for i, n in enumerate(notes) if i // 10 % 2 == j])
                 for j, p in enumerate((52, 68))]
        shifted = [replace(n, start=n.start + .12, end=n.end + .12) for n in notes]
        guide = Track("独奏", 66, notes=shifted)
        raw = [notes[20], *shifted]
        result = fuse_score(parts, raw, lambda: [guide], Palette())
        self.assertEqual([(t.program, len(t.notes)) for t in result], [(66, 60)])
        self.assertEqual(result[0].notes[20], notes[20])
        self.assertEqual(result[0].notes[21].start, shifted[21].start)
        self.assertEqual([(n.pitch, n.velocity) for n in result[0].notes],
                         [(n.pitch, 68) for n in notes])
        self.assertEqual(parts[0].notes[11].start, 10.5)
        for tracks, mix, guides, palette in (
            (parts, raw, [guide], Palette("exact", (66,))),
            (parts, raw, [guide], Palette("family", ("弦乐",))),
            (parts, raw[:10], [guide], Palette()),
            (parts, raw, [guide, replace(guide, program=56)], Palette()),
            (parts, raw, [replace(guide, notes=shifted[:35])], Palette()),
            ([replace(parts[0], role="vocals"), parts[1]], raw, [guide], Palette()),
            ([parts[0], replace(parts[1], pitch_bends=[(0., 0)])], raw, [guide], Palette()),
            (parts + [Track("齐奏", 56, notes=notes[:20])], raw, [guide], Palette()),
            (parts + [Track("同度", 56, notes=notes[:1])], raw, [guide], Palette()),
        ):
            self.assertEqual(fuse_score(tracks, mix, lambda: guides, palette), tracks)

    def setUp(self):
        self.chords = [Note(p, t, t + 2) for t in (0, 3) for p in (48, 64)]
        self.piano = Track("钢琴", notes=[Note(72, i / 4, i / 4 + .2) for i in range(8)])
        self.pad = Track("铺底", 89, notes=[Note(72, i / 4, i / 4 + .2) for i in range(8)])

    def test_no_inference_for_isolated_chord_or_locked_wind(self):
        guide = Mock()
        fuse_score([self.piano], self.chords[:2], guide, Palette())
        fuse_score([self.piano, self.pad], self.chords, guide, Palette("exact", (60,)))
        guide.assert_not_called()

    def test_benchmark_uses_only_paired_stems(self):
        from scripts.score_fusion import paired_inputs

        with TemporaryDirectory() as folder:
            source = Path(folder)
            score = source / "Full_Score.mid"
            piano = source / "曲_(Piano).mid"
            for path in (score, piano, source / "曲_(Instrumental).wav"):
                path.touch()
            with self.assertRaises(FileNotFoundError):
                paired_inputs(source, score)
            audio = piano.with_suffix(".wav")
            audio.touch()
            self.assertEqual(paired_inputs(source, score), ([("piano", piano)], {"piano": audio.resolve()}))
            (source / "重复_(Piano).mid").touch()
            (source / "重复_(Piano).wav").touch()
            with self.assertRaises(ValueError):
                paired_inputs(source, score)

    def test_keyboard_gap_preserves_other_voices_and_velocity_scale(self):
        main = [Note(64, i, i + .25, 60) for i in range(16)]
        source = Track("钢琴", notes=main, role="piano")
        absent = [Note(67, i, i + .25, 100) for i in range(8)]
        guide = Track("电钢琴", 4, notes=[Note(64, i, i + .25, 80) for i in range(16)] + absent * 2)
        strings = Track("齐奏", 48, notes=[Note(67, 0, 1.5)])
        tracks = [source, strings]
        result = fuse_score(tracks, absent[:-1], lambda: [guide], Palette())
        self.assertEqual([n for n in result[0].notes if n.pitch == 64], main)
        self.assertEqual([(n.start, n.velocity) for n in result[0].notes if n.pitch == 67],
                         [(i, 75) for i in range(2, 7)])
        self.assertIs(result[1], strings)
        self.assertEqual(len(source.notes), 16)
        for evidence, mix, palette in (
            ([guide, guide], absent, Palette()),
            ([guide], absent[:4], Palette()),
            ([guide], absent, Palette("exact", (0,))),
            ([Track("不符", notes=absent * 4)], absent, Palette()),
        ):
            self.assertEqual(fuse_score(tracks, mix, lambda: evidence, palette), tracks)
        source.control_changes = [CanonicalCC(64, 127, 1)]
        self.assertEqual(fuse_score(tracks, absent, lambda: [guide], Palette()), tracks)

    def test_missing_guitar_keeps_keyboard_unison_pedals_and_dynamics(self):
        keys = [Note(72, i, i + .4) for i in range(20)]
        line = [Note(52, i / 2, i / 2 + .3, 55 + i) for i in range(40)]
        pedal = CanonicalCC(64, 127, 1)
        piano = Track("钢琴", role="piano", notes=keys + line, control_changes=[pedal])
        guitar = Track("清音", 26, notes=line)
        guide = [Track("电钢琴", 4, notes=keys + line[:2]), guitar]
        result = fuse_score([piano], [], lambda: guide, Palette())
        self.assertEqual(result[0].notes, keys + line[:2])
        self.assertEqual(result[0].control_changes, [pedal])
        self.assertEqual(result[1].program, 26)
        self.assertEqual(result[1].notes, line[2:])
        self.assertFalse(result[1].control_changes)
        self.assertEqual(piano.notes, keys + line)
        for base, evidence, palette in (
            ([piano], guide, Palette("exact", (0,))),
            ([piano, guitar], guide, Palette()),
            ([piano], [guitar], Palette()),
            ([piano], [*guide, guitar], Palette()),
            ([piano], [guide[0], Track("清音", 26, notes=line * 2)], Palette()),
        ):
            self.assertEqual(fuse_score(base, [], lambda: evidence, palette), base)
        piano.pitch_bends = [(1, 20)]
        self.assertEqual(fuse_score([piano], [], lambda: guide, Palette()), [piano])

    def test_electric_piano_reconnects_only_between_independent_entries(self):
        line = [Note(50 + i % 8, i / 4, i / 4 + .18, 60 + i) for i in range(32)]
        tail = [replace(n, start=n.start + 9, end=n.end + 9) for n in line]
        clean = Track("净音", 26, role="guitar", notes=line[:16] + tail)
        wood = Track("木吉他", 24, role="guitar", notes=line[16:])
        keys = Track("电钢琴", 4, notes=line + tail)
        strings = Track("独立吉他", 26, notes=tail)
        tracks = [clean, wood]
        guide = [keys, strings]
        result = fuse_score(tracks, line + tail, lambda: guide, Palette())
        self.assertEqual([(t.program, t.notes) for t in result], [(26, tail), (4, line)])
        self.assertEqual(clean.notes, line[:16] + tail)
        for palette in (Palette("exact", (4, 24, 26)), Palette("family", ("吉他",), True)):
            self.assertEqual(fuse_score(tracks, line + tail, lambda: guide, palette), tracks)
        for source, evidence, mix in (
            ([replace(clean, pitch_bends=[(1., 100)]), wood], guide, line),
            ([clean, replace(wood, notes=[replace(line[2], pitch=70)] + wood.notes)], guide, line),
            (tracks, [keys, replace(strings, notes=line + tail)], line),
            (tracks, guide, line[:20]),
            (tracks + [Track("钢琴", 0, role="piano", notes=line)], guide, line),
        ):
            self.assertEqual(fuse_score(source, mix, lambda: evidence, Palette()), source)

    def test_keyboard_edges_follow_attacks_but_respect_an_independent_repluck(self):
        from core.midi.mix_evidence import Candidate

        line = [Note(50 + i % 8, 3 + i / 4, 3.18 + i / 4) for i in range(36)]
        clean = Track("净音", 26, role="guitar", notes=line[:18])
        wood = Track("木吉他", 24, role="guitar", notes=line[18:])
        piano = Track("钢琴", 0, role="piano", notes=[
            Note(70 + i, i / 8, 3.4) for i in range(16)])
        guide = Track("电钢琴", 4, notes=[*line, Note(67, 10.8, 11.7)])
        entry = [Note(72, 12.5 + i / 4, 12.7 + i / 4) for i in range(16)]
        strings = Track("吉他", 26, notes=[Note(67, 11.12, 11.3), *entry])

        def restored(confidence):
            mix = [*line, Candidate(67, 11.12, 11.3, confidence)]
            result = fuse_score([clean, wood, piano], mix, lambda: [guide, strings], Palette())
            return result[-1].notes

        self.assertEqual(restored(.3), line)
        self.assertEqual(restored(.8), line[:33])
        strings.notes.append(Note(69, 11.3, 11.5))
        self.assertEqual(restored(.3), line[:33])

    def test_keyboard_inside_guitar_requires_independent_guitar_and_no_unison(self):
        line = [Note(67, i / 2, i / 2 + .25, 60 + i) for i in range(20)]
        lead = Track("清音", 26, role="guitar", notes=[Note(72, i, i + .4) for i in range(20)])
        source = Track("木吉他", 24, role="guitar", notes=line)
        keys = Track("钢琴", role="piano", notes=[Note(60, i, i + .3) for i in range(20)])
        guide = Track("电钢琴", 4, notes=line)
        tracks = [lead, source, keys]
        result = fuse_score(tracks, line, lambda: [guide, lead], Palette())
        self.assertEqual([t.program for t in result], [26, 0, 0])
        self.assertEqual(result[1].notes, line)
        self.assertEqual(source.program, 24)
        unison = Track("齐奏", 27, notes=line[:1])
        for evidence, mix, palette in (
            ([guide], line, Palette()),
            ([guide, lead, unison], line, Palette()),
            ([guide, lead], line[:10], Palette()),
            ([guide, lead], line, Palette("exact", (0, 24, 26))),
        ):
            self.assertEqual(fuse_score(tracks, mix, lambda: evidence, palette), tracks)
        keys.notes.append(line[-1])
        self.assertEqual(fuse_score(tracks, line, lambda: [guide, lead], Palette()), tracks)

    def test_keyboard_returns_after_guitar_rest_without_splitting_unison(self):
        intro = [Note(65, i / 8, i / 8 + .1) for i in range(48)]
        line = [Note(62, 7 + i / 4, 7.2 + i / 4) for i in range(20)]
        tail = [Note(67, 12 + i / 4, 12.2 + i / 4, 50 + i) for i in range(40)]
        lead = Track("清音", 26, role="guitar", notes=intro + tail)
        acoustic = Track("木吉他", 24, role="guitar", notes=line)
        piano = Track("主钢琴", role="piano", notes=intro[:20])
        guide = Track("键盘", 4, notes=line + tail)
        guitar = Track("吉他", 26, notes=intro[:6] + tail[:1])
        tracks = [piano, acoustic, lead]

        def run():
            return fuse_score(tracks, line + tail, lambda: [guide, guitar], Palette())

        result = run()
        self.assertEqual(result[1].notes, line + tail)
        self.assertEqual(result[2].notes, intro)
        self.assertEqual(lead.notes, intro + tail)
        self.assertIs(result[0], piano)
        guitar.notes.append(tail[2])
        self.assertEqual(run()[2].notes, lead.notes)
        guitar.notes.pop()
        piano.notes.append(Note(71, 15, 16))
        self.assertEqual(run()[2].notes, lead.notes)
        piano.notes.pop()
        lead.pitch_bends = [(14, 80)]
        self.assertEqual(run()[2].notes, lead.notes)
        lead.pitch_bends = []
        guide.notes = line + tail[:20]
        self.assertEqual(run()[2].notes, lead.notes)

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

    def test_keyboard_chord_counts_once_in_long_phrase(self):
        line = [Note(70, i * .2, i * .2 + .15) for i in range(40)]
        doubles = [Note(62, n.start, n.end) for n in line[:10]]
        base = [Track("钢琴", notes=line), Track("圆号", 60, notes=line + doubles)]
        guide = Track("电钢琴", 4, notes=line[:10])
        self.assertEqual(fuse_score(base, [], lambda: [guide], Palette())[-1].program, 0)
        guide.notes = line[:5] + doubles[:5]
        self.assertEqual(fuse_score(base, [], lambda: [guide], Palette()), base)

    def test_accordion_octave_pickup_requires_unique_unsupported_brass(self):
        line = [Note(pitch, i * .3, (i + 1) * .3) for i, pitch in enumerate((70, 68, 67, 65))]
        horn = Track("圆号", 60, role="wind", notes=line[:1])
        organ = Track("风琴", 16, role="recovered", notes=line[1:])
        octaves = [Note(n.pitch + 12, n.start, n.end) for n in line]
        guide = Track("手风琴", 21, notes=line + octaves)
        base = [horn, organ]
        result = fuse_score(base, [], lambda: [guide], Palette())
        self.assertEqual([(t.program, t.notes) for t in result], [(21, line)])
        for evidence in ([guide, horn], [Track("手风琴", 21, notes=line + octaves[1:])]):
            self.assertEqual(fuse_score(base, [], lambda: evidence, Palette()), base)
        horn.notes.append(Note(70, .05, .3))
        self.assertEqual(fuse_score(base, [], lambda: [guide], Palette()), base)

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
