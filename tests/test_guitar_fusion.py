"""联合转谱中电吉他误归的正例与保护条件。"""

import unittest
from dataclasses import replace

import numpy as np

from core.midi.guitar_fusion import (
    complete_guitar_chords,
    reconnect_guitar,
    recover_short_chords,
    restore_high_guitar,
    restore_short_guitar,
    restore_upper_guitar,
    tighten_short_strums,
)
from core.midi.instrumentation import Palette
from core.midi.mix_evidence import Candidate
from core.midi.schema import CanonicalCC, CanonicalNote as Note, CanonicalTrack as Track
from core.midi.voice_review.refine import _events, _guitar_support, _protect_guitar_phrase


class GuitarEvidenceTests(unittest.TestCase):
    def test_upper_line_needs_independent_attacks_and_a_known_pitch(self):
        line = [Note(p, i / 4, i / 4 + .18) for i in range(14) for p in (55, 60, 72)]
        played = [n for n in line if n.pitch != 72 or n.start < .5]
        source = Track("过载", 29, notes=played, role="guitar")
        guide = Track("速写", 26, notes=line)
        cues = [Candidate(72, i / 4, i / 4 + .15, .85) for i in range(2, 8)]
        keys = Track("钢琴", 0, notes=[Note(72, .48, .90)])
        track, kept = restore_upper_guitar([source, keys], [guide], cues)
        self.assertIs(kept, keys)
        self.assertEqual(track.program, 29)
        self.assertEqual(source.notes, played)
        added = [n for n in track.notes if n not in played]
        self.assertEqual([n.start for n in added], [1., 1.25, 1.5, 1.75])
        self.assertTrue(all(n.velocity < 50 and n.end == n.start + .15 for n in added))
        for tr, evidence in (
            (source, cues[:3]),
            (replace(source, notes=[n for n in played if n.pitch != 72]), cues),
            (replace(source, pitch_bends=[(.1, 512)]), cues),
            (replace(source, control_changes=[CanonicalCC(64, 127, 0.)]), cues),
        ):
            tracks = [tr]
            self.assertIs(restore_upper_guitar(tracks, [guide], evidence), tracks)

    def test_same_track_requires_distinct_pitches(self):
        rows = np.array([[i, p, i + .2, 29, tr, 80] for i, (p, tr) in enumerate(
            [(60, 0), (60, 0), (62, 0), (64, 1), (64, 0)]
        )])
        hidden = np.ones(5, dtype=bool)
        supported = np.array([True, True, True, True, False])
        _protect_guitar_phrase(rows, hidden, supported)
        self.assertTrue(hidden.all())
        supported[-1] = True
        _protect_guitar_phrase(rows, hidden, supported)
        self.assertEqual(hidden.tolist(), [False, False, False, True, False])

    def test_one_attack_across_windows_and_no_other_stem(self):
        guitar = Track("吉他", 29, role="guitar", notes=[
            Note(60, 29.97, 30.), Note(60, 30.01, 30.1), Note(64, 31., 31.2),
        ])
        other = Track("伴奏", 29, role="other", notes=[Note(67, 32., 32.2)])
        tracks = [guitar, other]
        cues = [Candidate(60, 30., 30.1, .9), Candidate(64, 31., 31.2, .3),
                Candidate(67, 32., 32.2, .9)]
        support = _guitar_support(_events(tracks), tracks, cues)
        self.assertEqual(support.tolist(), [False, True, False, False])


class GuitarFusionTests(unittest.TestCase):
    def setUp(self):
        self.notes = [Note(48 + i % 6, i / 4, i / 4 + .2) for i in range(48)]
        self.guide = Track("电吉他", 26, notes=self.notes)
        self.bass = Track("贝斯", 33, notes=self.notes, role="bass")
        self.pad = Track("合成器", 89, notes=self.notes[:16] + [Note(70, 6., 7.)])

    def test_reclaims_repeated_plucks_only_during_uncontested_passages(self):
        line = [replace(n, end=n.start + .06) for n in self.notes]
        upper = [replace(n, pitch=n.pitch + 24) for n in self.notes]
        piano = Track("钢琴", 0, notes=line + upper, role="piano")
        sketch = [replace(self.guide, notes=line), replace(piano, notes=upper)]
        acoustic = Track("木吉他", 24, role="guitar", notes=[Note(48, 15., 16.)])
        kept, original, recovered = restore_short_guitar([piano, acoustic], line, sketch, Palette())
        self.assertEqual(kept.notes, upper)
        self.assertIs(original, acoustic)
        self.assertEqual(recovered.notes, line)
        self.assertEqual(recovered.program, 26)
        pedal = replace(piano, control_changes=[CanonicalCC(64, 127, 0.)])
        for tracks, guide, palette in (
            ([pedal], sketch, Palette()),
            ([piano, replace(acoustic, notes=[Note(45, 0., 13.)])], sketch, Palette()),
            ([piano], [*sketch, Track("另一声部", 4, notes=line)], Palette()),
            ([piano], sketch, Palette("exact", (0, 26))),
            ([piano], sketch, Palette("family", ("钢琴与电钢", "吉他"))),
        ):
            self.assertIs(restore_short_guitar(tracks, line, guide, palette), tracks)

    def test_repeated_plucks_need_a_majority_and_separate_keyboard_register(self):
        line = [replace(n, end=n.start + .06) for n in self.notes]
        # 48 有 8/14 次得到三方支持，49 只有 8/16 次。未获支持的触键都应保留。
        rest = [Note(p, 16. + i, 16.2 + i) for p, count in ((48, 6), (49, 8)) for i in range(count)]
        upper = [replace(n, pitch=72) for n in self.notes]
        piano = Track("钢琴", 0, notes=line + rest + upper, role="piano")

        def recover(low):
            sketch = [replace(self.guide, notes=line), replace(piano, notes=upper + low)]
            return restore_short_guitar([piano], line, sketch, Palette())

        kept, guitar = recover([Note(39, 5.125, 5.2)])
        self.assertEqual(guitar.notes, [n for n in line if n.pitch != 49])
        self.assertTrue(all(n in kept.notes for n in rest))
        # 相邻半音与同音即使只偶尔出现，也不能视为分开的声部。
        for pitch in (47, 48):
            kept, guitar = recover([Note(pitch, 5.125, 5.2)])
            self.assertNotIn(line[24], guitar.notes)
            self.assertIn(line[24], kept.notes)
            self.assertIn(line[26], guitar.notes)
        self.assertEqual(recover([replace(n, pitch=39) for n in upper]), [piano])

    def test_marginal_pluck_majority_moves_notes_without_guessing_missing_attacks(self):
        line = [replace(n, end=n.start + .06) for n in self.notes]
        rest = [Note(48, 16. + i, 16.2 + i) for i in range(6)]
        upper = [replace(n, pitch=72) for n in self.notes]
        piano = Track("钢琴", 0, notes=line + rest + upper, role="piano")
        missing = [Note(p, 3.125, 3.2, 80) for p in (48, 49)]
        guide = replace(self.guide, notes=sorted(line + missing, key=lambda n: n.start))
        _, guitar = restore_short_guitar([piano], guide.notes, [guide], Palette())
        self.assertIn(line[0], guitar.notes)
        self.assertEqual([n.pitch for n in guitar.notes if n.start == 3.125], [49])

    def test_sparse_short_guitar_cannot_validate_its_own_recovery(self):
        notes = [replace(n, end=n.start + .08) for n in self.notes]
        guide = replace(self.guide, notes=notes)
        played = replace(self.guide, notes=notes[:12], role="guitar")
        other = replace(self.pad, notes=notes[12:14])
        updated, kept = recover_short_chords([played, other], notes, [guide], Palette())
        self.assertIs(kept, other)
        self.assertEqual(updated.notes[:12], played.notes)
        self.assertEqual([n.start for n in updated.notes[12:]], [n.start for n in notes[14:]])
        self.assertTrue(all(n.velocity < 80 for n in updated.notes[12:]))
        for track, evidence, palette in (
            (replace(played, source_engine="consensus"), notes, Palette()),
            (replace(played, default_muted=True), notes, Palette()),
            (played, notes[:16], Palette()),
            (played, notes, Palette("exact", (26,))),
        ):
            tracks = [track]
            self.assertIs(recover_short_chords(tracks, evidence, [guide], palette), tracks)

    def test_short_articulation_preserves_sustains_and_original_attacks(self):
        guide = replace(self.guide, notes=[replace(n, end=n.start + .07) for n in self.notes])
        mix = [Candidate(n.pitch, n.start, n.end, .8) for n in guide.notes]
        mix[1] = Candidate(self.notes[1].pitch, self.notes[1].start, self.notes[1].end, .9)
        sustain = replace(self.notes[0], end=1.25)
        source = replace(self.guide, notes=[sustain] + self.notes[1:], role="guitar")
        backing = replace(self.pad, notes=[self.notes[2]])
        updated, = tighten_short_strums([source], mix, [guide, backing], Palette())
        self.assertEqual(updated.notes[:3], source.notes[:3])
        self.assertEqual(updated.notes[3:], guide.notes[3:])
        self.assertEqual(source.notes[3:], self.notes[3:])
        # 另一把吉他既可能和短音同起，也可能在之前就已经按住同一个音。
        sustained = Track("民谣", 25, notes=[Note(48, 1., 8.)])
        protected, = tighten_short_strums([source], mix, [guide, sustained], Palette())
        self.assertEqual(protected.notes[6], source.notes[6])
        self.assertEqual(protected.notes[7], guide.notes[7])
        for track, evidence, palette in (
            (source, mix, Palette("exact", (26,))),
            (source, mix, Palette("family", ("吉他",))),
            (source, mix[:24], Palette()),
            (replace(source, notes=source.notes + [Note(82, 15 + i, 15.2 + i) for i in range(50)]),
             mix, Palette()),
            (replace(source, pitch_bends=[(.1, 12)]), mix, Palette()),
        ):
            tracks = [track]
            self.assertIs(tighten_short_strums(tracks, evidence, [guide], palette), tracks)

    def test_complete_recurrent_strum_keeps_program_and_playing(self):
        line = [Note(p, i / 4, i / 4 + .18) for i in range(14) for p in (55, 60, 64)]
        played = [n for n in line if n.pitch != 55 or n.start < 1.]
        source = Track("过载", 29, notes=played, role="guitar")
        guide = replace(self.guide, notes=line)
        mix = [Candidate(n.pitch, n.start, n.end, .8) for n in line]
        bass = replace(self.bass, notes=[Note(55, 1., 1.18)])
        track, kept = complete_guitar_chords([source, bass], mix, [guide], Palette())
        self.assertIs(kept, bass)
        self.assertEqual(track.program, 29)
        self.assertEqual([n for n in track.notes if n in played], played)
        added = [n for n in track.notes if n not in played]
        self.assertEqual([n.start for n in added], [i / 4 for i in range(5, 13)])
        self.assertTrue(all(n.pitch == 55 and n.velocity < 80 for n in added))
        ts = [source]
        for raw, sketch, palette in (
            (mix, [guide], Palette("exact", (29,))),
            (mix, [guide], Palette("family", ("吉他",))),
            (mix, [guide, replace(bass, notes=line)], Palette()),
            ([Candidate(n.pitch, n.start, n.end, .3) for n in line], [guide], Palette()),
        ):
            self.assertIs(complete_guitar_chords(ts, raw, sketch, palette), ts)

    def test_weak_strum_needs_both_local_and_repeated_evidence(self):
        line = [Note(p, i / 4, i / 4 + .18) for i in range(20) for p in (55, 60, 64)]
        played = [n for n in line if n.pitch != 55 or n.start < 3.]
        source = Track("过载", 29, notes=played, role="guitar")
        guide = replace(self.guide, notes=line)
        mix = [Candidate(n.pitch, n.start, n.end, .45) for n in line]
        result, = complete_guitar_chords([source], mix, [guide], Palette())
        added = [n.start for n in result.notes if n not in played]
        self.assertEqual(added, [i / 4 for i in range(12, 19)])

        # 远处弹过同一个和弦，但当前乐句附近没有低音的独立依据。
        distant = [replace(n, start=n.start + 10, end=n.end + 10) for n in line[36:]]
        track = replace(source, notes=line[:36] + [n for n in distant if n.pitch != 55])
        sketch = replace(guide, notes=line[:36] + distant)
        raw = [Candidate(n.pitch, n.start, n.end, .45) for n in sketch.notes]
        self.assertEqual(complete_guitar_chords([track], raw, [sketch], Palette()), [track])

    def test_preserves_independent_layer_and_parks_only_doubles(self):
        guide = [self.guide, Track("铺底", 89, notes=self.notes[:2])]
        (guitar, pad), held = restore_high_guitar(
            [self.bass, self.pad], self.notes, guide, Palette())
        self.assertEqual((guitar.program, guitar.notes), (26, self.notes))
        self.assertEqual(pad.notes, self.notes[:2] + self.pad.notes[-1:])
        self.assertEqual([n["start"] for n in held], [n.start for n in self.notes[2:16]])
        self.assertTrue(all(n["reason"] == "guitar_double" for n in held))

    def test_real_bass_controls_and_ambiguous_evidence_block_reassignment(self):
        low = replace(self.bass, notes=[*self.notes, Note(38, 12, 13)])
        for bass, pad, guide, palette in (
            (low, self.pad, [self.guide], Palette()),
            (self.bass, self.pad, [self.guide, self.bass], Palette()),
            (self.bass, self.pad, [self.guide], Palette("family", ("吉他", "贝斯"))),
            (self.bass, self.pad, [self.guide], Palette("exact", (26, 33))),
            (self.bass, replace(self.pad, pitch_bends=[(.1, 12)]), [self.guide], Palette()),
            (self.bass, replace(self.pad, notes=self.notes[:16]), [self.guide], Palette()),
        ):
            ts = [bass, pad]
            self.assertEqual(restore_high_guitar(ts, self.notes, guide, palette), (ts, []))

    def test_independent_strum_protects_unison(self):
        chord = Track("木吉他", 25, notes=[Note(p, 0., .2) for p in (60, 64)], role="guitar")
        mixed = self.notes + self.notes[:2]
        (_, pad, kept), held = restore_high_guitar(
            [self.bass, self.pad, chord], mixed, [self.guide], Palette())
        self.assertIs(kept, chord)
        self.assertEqual(pad.notes, [self.notes[0], self.pad.notes[-1]])
        self.assertEqual(len(held), 15)

    def test_short_plucks_need_local_evidence_and_protect_keyboard(self):
        short = [replace(n, end=n.start + .035) for n in self.notes[:32]]
        piano = [replace(n, pitch=72) for n in self.notes[32:]] + [Note(48, 18., 18.035)]
        keys = Track("钢琴", 0, notes=short + piano, role="piano")
        chords = [Note(p, i / 2, i / 2 + .1, 80) for i in range(26, 36) for p in (57, 60, 64)]
        guide = replace(self.guide, notes=[replace(n, end=n.start + .08) for n in short] + chords)
        ts = [keys]
        kept, guitar = restore_short_guitar(ts, guide.notes, [guide], Palette())
        self.assertEqual(kept.notes, piano)
        self.assertEqual(guitar.notes[:32], short)
        self.assertEqual(len(guitar.notes), 62)
        self.assertEqual(guitar.program, 26)
        # 有独立钢琴证据时只补齐缺失和弦，不重分钢琴上的短音。
        keyboard = replace(keys, notes=piano)
        kept, guitar = restore_short_guitar(ts, guide.notes, [guide, keyboard], Palette())
        self.assertIs(kept, keys)
        self.assertEqual(len(guitar.notes), 30)
        for raw, palette in (
            (guide.notes[:32], Palette()),
            (guide.notes, Palette("family", ("吉他", "钢琴与电钢"))),
            (guide.notes, Palette("exact", (0, 26))),
        ):
            self.assertIs(restore_short_guitar(ts, raw, [guide], palette), ts)

    def test_boundary_keeps_overlapping_note_and_unrelated_phrase(self):
        first = replace(self.guide, notes=self.notes[:23] + [Note(48, 5.75, 6.1)])
        other = Note(70, 15., 16.)
        key = Track("电钢琴", 2, notes=self.notes[24:] + [other])
        merged, kept = reconnect_guitar([first, key], self.notes, [self.guide], Palette())
        self.assertEqual(merged.notes, first.notes + self.notes[25:])
        self.assertEqual(kept.notes, [self.notes[24], other])

    def test_rejoin_only_across_verified_boundary(self):
        first = replace(self.guide, notes=self.notes[:24])
        second = Track("电钢琴", 2, notes=self.notes[24:])
        acoustic = Track("木吉他", 24, role="guitar", notes=[Note(52, .3, .8)])
        ts = [first, second, acoustic]
        merged, kept = reconnect_guitar(ts, self.notes, [self.guide], Palette())
        self.assertEqual(merged, self.guide)
        self.assertIs(kept, acoustic)
        for tracks, guide in (
            (ts, [self.guide, second]),
            ([first, replace(second, role="piano")], [self.guide]),
            ([first, replace(second, notes=self.notes[18:])], [self.guide]),
        ):
            self.assertIs(reconnect_guitar(tracks, self.notes, guide, Palette()), tracks)
