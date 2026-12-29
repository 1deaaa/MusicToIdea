"""验证人声路由、重叠相加与分轨证据边界。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.midi.choir import audible_candidates
from core.midi.mix_evidence import Candidate
from core.midi.percussion import refine_hats
from core.midi.plucked import align_offsets, join_bass_ties, restore_bass_gaps, restore_guitar_repeats
from core.midi.schema import CanonicalCC
from core.midi.schema import CanonicalNote as Note
from core.midi.schema import CanonicalTrack as Track
from core.model_catalog import save_preferred_variant, vocal_separator_id
from core.subroformer import _vocals


class QualityRouteTests(unittest.TestCase):
    def test_bass_split_needs_continuous_cycles_and_one_confirmed_attack(self):
        wave = np.sin(2 * np.pi * 55 * np.arange(16000) / 16000)
        line = Track("贝斯", 33, notes=[Note(33, .1, .49, 73), Note(33, .5, .9, 80)])
        held = Candidate(33, .1, .91, .9)
        revised, count = join_bass_ties([line], [held], wave)
        self.assertEqual(count, 1)
        self.assertEqual(revised[0].notes, [Note(33, .1, .9, 73)])
        self.assertEqual(len(line.notes), 2)
        for cues in ([], [Candidate(33, .1, .48, .9)], [held, Candidate(33, .5, .9, .1)]):
            self.assertEqual(join_bass_ties([line], cues, wave), ([line], 0))
        for audio in (np.zeros_like(wave), wave[:8000], np.r_[wave[:8000], -wave[8000:]],
                      np.r_[wave[:8000], 1.5 * wave[8000:]]):
            self.assertEqual(join_bass_ties([line], [held], audio), ([line], 0))
        chord = Track("贝斯", 33, notes=[Note(40, .05, .6), *line.notes])
        self.assertEqual(join_bass_ties([chord], [held], wave), ([chord], 0))
        line.pitch_bends = [(.3, 120)]
        self.assertEqual(join_bass_ties([line], [held], wave), ([line], 0))

    def test_bass_boundary_needs_anchors_and_an_empty_gap(self):
        line = Track("贝斯", 33, notes=[Note(40, 4.75, 5., 70), Note(40, 5.25, 5.5, 90)])
        cue = Candidate(45, 4.99, 5.27, .8)
        anchor = Candidate(40, 4.76, 5., .8)
        cues = [cue, anchor]
        revised, count = restore_bass_gaps([line], cues, chunk_sec=5.)
        self.assertEqual(count, 1)
        self.assertEqual(revised[0].notes[1], Note(45, 5., 5.25, 80))
        self.assertEqual(len(line.notes), 2)
        held = Track("贝斯", 33, notes=[Note(42, 4.5, 5.2), *line.notes])
        for tracks, candidates in ((revised, cues), ([held], cues), ([line], [cue]),
                                   ([line], [*cues, Candidate(33, 5., 5.25, .7)])):
            self.assertEqual(restore_bass_gaps(tracks, candidates, chunk_sec=5.), (tracks, 0))
        self.assertEqual(restore_bass_gaps([line], cues, chunk_sec=6.), ([line], 0))

    def test_guitar_entry_needs_a_rest_and_every_string(self):
        keys = [40, 47, 52, 56, 59, 64]
        chord = [Note(p, 5.2, 5.6, 70 + i) for i, p in enumerate(keys)]
        guitar = Track("吉他", 24, notes=chord)
        hits = [Candidate(p, 4.7 + i * .03, 5.4, .7) for i, p in enumerate(keys)]
        # 两个检测窗对第一根弦的起音报告不一致，保留最先响起的一次。
        cues = [Candidate(40, 4.81, 5.4, .8), *hits]
        updated, count = restore_guitar_repeats([guitar], cues)
        self.assertEqual(count, 6)
        self.assertEqual(updated[0].notes[:6], [
            Note(c.pitch, c.start, 5.2, 70 + i) for i, c in enumerate(hits)
        ])
        self.assertEqual(updated[0].notes[6:], chord)
        self.assertEqual(restore_guitar_repeats(updated, cues), (updated, 0))
        self.assertEqual(guitar.notes, chord)
        # 和弦不全、别的音在响、上一句还没收住或其间已有另一拍，都不能整组补入。
        sustain = Track("另一把吉他", 26, notes=[Note(55, 3., 4.9)])
        for tracks, evidence in (
            ([guitar], hits[:-1]),
            ([guitar], [*hits, Candidate(60, 4.78, 5.2, .75)]),
            ([guitar, sustain], hits),
            ([guitar], [*hits, Candidate(40, 4.2, 4.6, .7)]),
        ):
            self.assertEqual(restore_guitar_repeats(tracks, evidence), (tracks, 0))

    def test_guitar_strum_needs_two_original_voicings_and_one_missing_note(self):
        def chord(t, keys):
            return [Note(p, t, t + .3, 70 + i * 10) for i, p in enumerate(keys)]

        full = chord(0, [48, 52, 55]) + chord(1, [48, 52, 55])
        partial = chord(2, [48, 55])
        track = Track("吉他", 26, notes=partial + full)
        cue = Candidate(52, 2.01, 2.32, .8)
        updated, count = restore_guitar_repeats([track], [cue])
        self.assertEqual(count, 1)
        self.assertIn(Note(52, 2.01, 2.32, 75), updated[0].notes)
        self.assertEqual(track.notes, partial + full)
        self.assertEqual(restore_guitar_repeats(updated, [cue]), (updated, 0))

        # 只听过一次完整和弦，或两个不同的缺音都能凑出常用指法，均不猜。
        once = Track("净音", 26, notes=full[:3] + partial)
        alternatives = chord(.5, [48, 51, 55]) + chord(1.5, [48, 51, 55])
        ambiguous = Track("净音", 26, notes=track.notes + alternatives)
        self.assertEqual(restore_guitar_repeats([once], [cue]), ([once], 0))
        other = Candidate(51, 2, 2.3, .9)
        self.assertEqual(restore_guitar_repeats([ambiguous], [cue, other]), ([ambiguous], 0))

    def test_guitar_strum_protects_melody_expression_and_other_parts(self):
        full = [Note(p, t, t + .3) for t in [0, 1] for p in [48, 52, 55]]
        partial = [Note(48, 2, 2.3), Note(55, 2, 2.3)]
        guitar = Track("净音", 26, notes=full + partial)
        cue = Candidate(52, 2, 2.3, .9)
        for tracks, candidate in (
            ([guitar], Candidate(52, 2, 2.47, .9)),
            ([guitar], Candidate(52, 2, 2.3, .4)),
            ([Track("旋律", 26, notes=full + [partial[0], Note(52, 2, 2.3)])],
             Candidate(55, 2, 2.3, .9)),
            ([Track("带表情", 26, notes=guitar.notes, control_changes=[CanonicalCC(11, 92, 1)])], cue),
            ([guitar, Track("持续音", 29, notes=[Note(52, 1.7, 2.2)])], cue),
            ([Track("净音", 26, notes=full + partial[:1]), Track("失真", 30, notes=partial[1:])], cue),
        ):
            with self.subTest(tracks=tracks, candidate=candidate):
                self.assertEqual(restore_guitar_repeats(tracks, [candidate]), (tracks, 0))

    def test_guitar_repeat_uses_two_confirmed_attacks_and_ignores_echoes(self):
        track = Track("净音", 26, notes=[Note(52, 0, .32, 70), Note(52, .6, .86, 90)])
        cues = [Candidate(52, t, t + .34, .85) for t in (0, .3, .31, .6)]
        result, count = restore_guitar_repeats([track], cues)
        self.assertEqual(count, 1)
        self.assertEqual(result[0].notes[1], Note(52, .32, .6, 80))
        self.assertEqual(len(track.notes), 2)
        self.assertEqual(restore_guitar_repeats([track], cues[:-1])[1], 0)

    def test_offbeat_repeat_requires_another_confirmed_string(self):
        track = Track("原声", 25, notes=[Note(52, 0, .1), Note(52, .6, .8), Note(59, .2, .4)])
        cues = [Candidate(52, t, t + .18, .85) for t in (0, .2, .6)]
        self.assertEqual(restore_guitar_repeats([track], cues)[1], 0)
        cues.append(Candidate(59, .2, .4, .85))
        self.assertEqual(restore_guitar_repeats([track], cues)[1], 1)

    def test_guitar_repeat_protects_unison_switch_and_expression(self):
        a, b = Note(52, 0, .2), Note(52, .6, .8)
        cues = [Candidate(52, t, t + .2, .85) for t in (0, .3, .6)]
        track = Track("净音", 26, notes=[a, b])
        for tracks in (
            [track, Track("齐奏", 24, notes=[Note(52, -.1, .55)])],
            [Track("净音", 26, notes=[a]), Track("过载", 29, notes=[b])],
            [Track("延音", 26, notes=[Note(52, 0, .54), b])],
            [Track("推弦", 26, notes=[a, b], pitch_bends=[(.2, 300)])],
            [Track("静音", 26, notes=[a, b], default_muted=True)],
            [Track("贝斯", 33, notes=[a, b])],
        ):
            with self.subTest(tracks=tracks):
                self.assertEqual(restore_guitar_repeats(tracks, cues), (tracks, 0))

    def test_guitar_offset_blend_protects_bass_and_repluck(self):
        notes = [Note(52, 0, .5, 82), Note(52, .8, .92), Note(52, 1.2, 2.8)]
        candidates = [Candidate(52, 0, .3, .8), Candidate(52, .8, 1.4, .9),
                      Candidate(52, 1.2, 1.6, .85)]
        base = [Track("拨弦", notes=notes)]
        guitar, count = align_offsets(base, candidates, guitar=True)
        bass, _ = align_offsets(base, candidates)
        self.assertEqual(count, 3)
        np.testing.assert_allclose([n.end for n in guitar[0].notes], [.33, 1.2, 1.65])
        np.testing.assert_allclose([n.end for n in bass[0].notes], [.3, 1.2, 1.6])
        self.assertEqual([n.end for n in notes], [.5, .92, 2.8])
        self.assertEqual(guitar[0].notes[0].velocity, 82)

    def test_piano_release_does_not_fill_detached_notes(self):
        from core.midi.postprocess import repair_premature_offsets_from_audio

        sr = 16000
        wave = np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
        piano = Track("钢琴", role="piano", notes=[Note(69, .1, .25), Note(69, .45, .6)])
        revised = repair_premature_offsets_from_audio(piano, wave, sr)
        self.assertEqual(revised.notes, piano.notes)

    def test_residual_filter_scales_with_reference(self):
        notes = [Note(65, 0, 0.1), Note(66, 0.1, 0.2), Note(67, 0.3, 0.4)]
        mix = np.ones(3200)
        vocal = np.repeat([0.001, 0.02], 1600)
        for gain in (1, 0.01):
            self.assertEqual(list(audible_candidates(notes, vocal * gain, mix * gain)), notes[1:])

    def test_route(self):
        ready = set()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "core.model_catalog.get_model_status",
                side_effect=lambda mid, root: SimpleNamespace(is_ready=mid in ready),
            ),
        ):
            self.assertEqual(vocal_separator_id(folder), "subroformer_base")
            ready.add("leap_xe")
            self.assertEqual(vocal_separator_id(folder), "leap_xe")
            ready.add("subroformer_base")
            self.assertEqual(vocal_separator_id(folder), "subroformer_base")
            self.assertEqual(vocal_separator_id(folder, for_midi=True), "leap_xe")
            save_preferred_variant(Path(folder), "leap_xe", "subroformer_base")
            self.assertEqual(vocal_separator_id(folder, for_midi=True), "subroformer_base")
            save_preferred_variant(Path(folder), "leap_xe", "leap_xe")
            self.assertEqual(vocal_separator_id(folder), "leap_xe")

    def test_overlap_and_zero_padding(self):
        for size in (23, 96000, 121239):
            x = np.random.default_rng(0).normal(size=(size, 2)).astype("float32")
            y = _vocals(lambda b: b[:, None], x, 4, "cpu", None, lambda: None, lambda m: None)
            np.testing.assert_allclose(y, x, atol=1e-6)

    def test_repluck_and_unison(self):
        tracks = [
            Track("左", notes=[Note(60, 0, 0.1, 91), Note(60, 0.3, 0.5)]),
            Track("右", notes=[Note(60, 0.01, 0.15)]),
        ]
        result, count = align_offsets(tracks, [Candidate(60, 0, 0.6, 0.93), Candidate(60, 0.3, 0.7, 0.32)])
        self.assertEqual(count, 1)
        self.assertEqual(result[0].notes, [Note(60, 0, 0.3, 91), Note(60, 0.3, 0.5)])
        self.assertEqual(tracks[0].notes[0].end, 0.1)
        self.assertEqual(result[1], tracks[1])

    def test_protected_expression(self):
        tracks = [
            Track("踏板", control_changes=[CanonicalCC(64, 127, 0)]),
            Track("弯音", pitch_bends=[(0.1, 120)]),
            Track("静音", default_muted=True),
            Track("鼓", is_drum=True),
        ]
        for t in tracks:
            t.notes = [Note(60, 0, 0.2)]
        self.assertEqual(align_offsets(tracks, [Candidate(60, 0, 0.8, 0.96)])[1], 0)

    def test_cymbal_alias_and_independent_kick(self):
        first = [Note(42, 0, 0.08, 70), Note(35, 0.2, 0.28), Note(51, 0.4, 0.48), Note(42, 0.6, 0.68)]
        hits = [Note(46, i / 5, i / 5 + 0.1) for i in range(8)] + [Note(42, 0.61, 0.71)]
        actual = refine_hats(first, hits)
        self.assertEqual(actual[0], Note(46, 0, 0.08, 70))
        self.assertEqual([n.pitch for n in actual[:5]], [46, 35, 46, 51, 42])
        self.assertEqual(refine_hats(first, hits[:2]), first)

    def test_hat_velocity_requires_unique_stick_hit_in_both_directions(self):
        first = [Note(42, t, t + .08, 110) for t in (0, .2, .4, .45, .6)]
        hits = [Note(42, i / 5, i / 5 + .1, 50) for i in range(4)]
        hits[1] = Note(44, .2, .3, 30)
        hits[2] = Note(42, .42, .52, 60)
        hits.append(Note(46, .61, .71, 90))
        for i in range(1, 8):
            first.append(Note(42, i, i + .08, 110))
            hits.append(Note(42, i, i + .1, 74))
        actual = refine_hats(first, hits)
        self.assertEqual(actual[:5], [Note(42, 0, .08, 96), *first[1:5]])
        self.assertEqual([n.velocity for n in actual[5:]], [112] * 7)
        self.assertEqual(sum(n.velocity for n in actual), sum(n.velocity for n in first))
