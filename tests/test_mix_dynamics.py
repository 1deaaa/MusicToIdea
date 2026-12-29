"""自动合奏力度复核的适用范围、原声读法和事件保护。"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from core.midi import mix_dynamics as mix
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


class MixDynamicsTests(unittest.TestCase):
    def test_bass_volume_requires_both_references_over_time(self):
        bass = CanonicalTrack("贝斯", 33, role="bass",
                              notes=[CanonicalNote(40, i / 2, i / 2 + .3, 80) for i in range(80)])
        kit = replace(bass, is_drum=True, role="drums", program=0)
        tracks = [bass, kit, replace(bass, role="piano", program=0)]
        frames = 40 * mix._FPS
        low, drums, total = (mix._score_power(group, frames) for group in ([bass], [kit], tracks))
        stems = {"bass": Path("bass.wav"), "drums": Path("drums.wav")}

        def balance(b, d, m):
            with patch.object(mix, "_recording_power", side_effect=[b, d]):
                return mix._balance_bass_level(tracks, m, stems)

        for b, d, m in [
            (low, drums, total), (low * 2, drums, total * 2), (low * 2, drums * 2, total),
            (low * np.repeat([1, 3], frames // 2), drums, total),
            (low, drums * 0, total), (low[:100], drums, total),
        ]:
            self.assertIs(balance(b, d, m), tracks)
        after = balance(low * 3, drums, total)
        self.assertEqual(after[0].control_changes, [CanonicalCC(7, 115, 0.)])
        self.assertIs(after[0].notes, bass.notes)
        self.assertEqual(after[1:], tracks[1:])
        self.assertFalse(bass.control_changes)
        self.assertIs(mix._balance_bass_level(after, total, stems), after)

    def test_score_power_includes_static_channel_volume_only_once(self):
        voice = CanonicalTrack("主唱", 65, notes=[CanonicalNote(64, 0., 1., 80)])
        kit = CanonicalTrack("鼓组", 0, is_drum=True, notes=[CanonicalNote(36, 0., .1, 80)])
        a = mix._score_power([voice], 50)
        b = mix._score_power([kit], 50)
        up = replace(voice, control_changes=[CanonicalCC(7, 115, 0.)])
        down = replace(kit, control_changes=[CanonicalCC(7, 87, 0.)])
        np.testing.assert_allclose(mix._score_power([up, down], 50), 1.15**4 * a + .87**4 * b)
        curve = replace(up, control_changes=[*up.control_changes, CanonicalCC(7, 90, .6)])
        np.testing.assert_array_equal(mix._score_power([curve], 50), a)

    def test_quiet_phrase_protects_a_note_that_extends_past_the_excess(self):
        audio = np.ones(1000)
        audio[400:700] = 0.01
        score = np.ones_like(audio)
        score[400:700] = 0.1
        phrase = mix._quiet_phrase_gain(audio, score, np.ones_like(audio))
        self.assertLess(phrase[500:525].max(), 0.9)
        self.assertEqual(phrase[500:900].max(), 1)
        np.testing.assert_allclose(
            phrase, mix._quiet_phrase_gain(audio * 0.25, score, np.ones_like(audio))
        )

    def test_ending_follows_final_decay_but_not_a_quiet_break(self):
        tone = CanonicalTrack("电吉他", program=29, notes=[CanonicalNote(60, 9, 14, 90)])
        piano = replace(tone, program=0)
        manual = replace(tone, control_changes=[CanonicalCC(11, 88, 0)])
        tracks = [tone, piano, manual]
        audio = np.ones(750)
        score = np.ones_like(audio)
        audio[550:] = 1e-8
        faded = mix._fade_ending(tracks, audio, score)
        curve = faded[0].control_changes
        self.assertIs(faded[0].notes, tone.notes)
        self.assertFalse(tone.control_changes)
        self.assertEqual(faded[1:], tracks[1:])
        self.assertEqual(curve[0], CanonicalCC(11, 127, 0))
        self.assertLess(curve[-1].value, 20)
        self.assertLessEqual(curve[-1].time, 14)
        self.assertTrue(all(a.value > b.value for a, b in zip(curve, curve[1:])))
        audio[680:] = 1
        self.assertIs(mix._fade_ending(tracks, audio, score), tracks)

    def test_fade_reaches_a_layer_that_stops_before_the_last_piano_note(self):
        piano = CanonicalTrack("钢琴", 0, notes=[CanonicalNote(60, 12., 16., 60)])
        pad = CanonicalTrack("铺底", 48, notes=[CanonicalNote(55, 9., 13., 80)])
        early = replace(pad, notes=[CanonicalNote(55, 8., 9., 80)])
        tracks = [piano, pad, early]
        audio = np.ones(850)
        score = np.ones_like(audio)
        audio[550:] = 1.e-3
        ringing = mix._fade_ending(tracks, audio, score)
        audio[700:] = 1.e-8
        faded = mix._fade_ending(tracks, audio, score)
        self.assertIs(faded[0], piano)
        self.assertIs(faded[2], early)
        self.assertIs(faded[1].notes, pad.notes)
        self.assertLessEqual(faded[1].control_changes[-1].time, 13.)
        self.assertLess(faded[1].control_changes[-1].value, ringing[1].control_changes[-1].value)

    def test_pan_needs_agreement_and_preserves_existing_controls(self):
        from core.midi.mix_pan import position_ensemble

        notes = [CanonicalNote(60, i, i + 0.9, 90) for i in range(15)]
        piano = CanonicalTrack("钢琴", notes=notes)
        bass = CanonicalTrack("低音", program=32, notes=notes[::4])
        voice = CanonicalTrack("主唱", program=52, role="vocals", notes=notes)
        muted = replace(piano, default_muted=True)
        tracks = [piano, bass, voice, muted]
        with tempfile.TemporaryDirectory() as folder:
            mix_path = Path(folder) / "原曲.wav"
            stem = Path(folder) / "钢琴.wav"
            paths = {"piano": stem}
            wave = np.tile([0.1, 0.2], (8000 * 15, 1))
            sf.write(stem, wave, 8000)
            sf.write(mix_path, wave, 8000)
            moved = position_ensemble(tracks, mix_path, paths)
            self.assertGreater(moved[0].control_changes[0].value, 64)
            self.assertEqual(moved[0].control_changes[0].number, 10)
            self.assertIs(moved[0].notes, piano.notes)
            self.assertEqual(moved[1:], tracks[1:])
            self.assertIs(position_ensemble(moved, mix_path, paths), moved)
            self.assertFalse(piano.control_changes)
            for other in (wave[:, ::-1], wave[:, 0]):
                sf.write(mix_path, other, 8000)
                self.assertIs(position_ensemble(tracks, mix_path, paths), tracks)

    def test_merge_only_balances_fresh_scores_without_review_changes(self):
        from core.midi.exporter import export_canonical_tracks_to_midi, merge_midi_files
        from core.midi.review import ReviewedScore

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            track = CanonicalTrack("钢琴", notes=[CanonicalNote(60, 0.1, 0.9, 90)])
            stem = root / "piano.mid"
            export_canonical_tracks_to_midi([track], stem)
            with patch.object(
                mix, "balance_mix_dynamics", wraps=mix.balance_mix_dynamics
            ) as balance:
                for prepared, changes in [
                    (False, []),
                    (True, [{"pitch": 60}]),
                    (True, []),
                ]:

                    def reviewer(original, tracks, paths, changes=changes):
                        return ReviewedScore(tracks, {"changes": changes})

                    merge_midi_files(
                        [("piano", stem)],
                        root / "full.mid",
                        prepared_stems=prepared,
                        mix_audio_path=root / "mix.wav",
                        score_reviewer=reviewer,
                    )
                    self.assertEqual(balance.call_count, int(prepared and not changes))
                    balance.reset_mock()

    def test_opposite_stereo_channels_and_partial_block(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mix.wav"
            x = np.full(48000 * 11 + 12, 0.25)
            sf.write(path, np.column_stack([x, -x]), 48000)
            np.testing.assert_allclose(mix._recording_power(path), np.full(550, 0.0625))

    def test_vocal_fade_resets_before_next_note_and_ignores_recovering_dip(self):
        power = np.ones(500)
        power[10:20] = 0.01
        power[30:51] = 0.01
        voice = CanonicalTrack(
            "主唱", role="vocals", control_changes=[CanonicalCC(7, 96, 0)],
            notes=[CanonicalNote(60, 0, 1, 90), CanonicalNote(62, 1.2, 2, 90)],
        )
        with patch.object(mix, "_recording_power", return_value=power):
            result = mix.shape_vocal_releases([voice], Path("voice.wav"))
        self.assertIs(result[0].notes, voice.notes)
        volume, *curve = result[0].control_changes
        self.assertEqual(voice.control_changes, [volume])
        self.assertEqual(curve[-1], CanonicalCC(11, 127, 1.18))
        self.assertGreater(curve[0].time, 0.5)
        values = [127] + [cc.value for cc in curve if cc.time < 1]
        self.assertGreater(len(values), 1)
        self.assertTrue(all(0 < a - b <= 12 for a, b in zip(values, values[1:])))
        reset = [values[-1]] + [cc.value for cc in curve if cc.time > 1]
        self.assertTrue(all(0 < b - a <= 12 for a, b in zip(reset, reset[1:])))
        self.assertIs(mix.shape_vocal_releases(result, Path("voice.wav")), result)

    def test_vocal_dip_resets_before_legato_without_following_vibrato(self):
        power = np.ones(500)
        voice = CanonicalTrack("主唱", role="vocals", notes=[
            CanonicalNote(60, 0, 1, 90), CanonicalNote(62, 1, 2, 80),
        ])
        power[17:31] = .02
        power[67:70] = .02
        with patch.object(mix, "_recording_power", return_value=power):
            result = mix.shape_vocal_releases([voice], Path("voice.wav"))
        curve = result[0].control_changes
        self.assertTrue(curve)
        self.assertIs(result[0].notes, voice.notes)
        self.assertFalse(voice.control_changes)
        self.assertTrue(all(c.number == 11 and .05 < c.time <= .92 for c in curve))
        self.assertEqual(curve[-1].value, 127)
        values = [127] + [c.value for c in curve]
        self.assertLess(min(values), 105)
        self.assertLessEqual(max(abs(np.diff(values))), 8)

    def test_vocal_fade_protects_shared_channels_and_performance(self):
        note = CanonicalNote(60, 0, 1, 90)
        voice = CanonicalTrack("主唱", role="vocals", notes=[note])
        power = np.ones(500)
        power[25:51] = 0.01
        with patch.object(mix, "_recording_power", return_value=power):
            for tracks in (
                [voice, voice],
                [replace(voice, notes=[note, CanonicalNote(55, 0.3, 0.8, 60)])],
                [replace(voice, notes=[note, CanonicalNote(62, 1.05, 1.4, 80)])],
                [replace(voice, pitch_bends=[(0.5, 100)])],
                [replace(voice, control_changes=[CanonicalCC(7, 64, 0.5)])],
                [replace(voice, default_muted=True)],
            ):
                self.assertIs(mix.shape_vocal_releases(tracks, Path("v.wav")), tracks)

    def test_exported_fade_only_targets_prepared_vocals(self):
        from core.midi.exporter import (
            export_canonical_tracks_to_midi, merge_midi_files, read_midi_score,
        )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stem, merged = root / "vocals.mid", root / "merged.mid"
            track = CanonicalTrack("主唱", program=65, notes=[CanonicalNote(60, 0, 1, 90)])
            export_canonical_tracks_to_midi([track], stem)
            source = stem.read_bytes()
            power = np.ones(500)
            power[25:51] = 0.01
            for prepared in (False, True):
                with patch.object(mix, "_recording_power", return_value=power):
                    merge_midi_files(
                        [("vocals", stem)], merged, prepared_stems=prepared,
                        mix_audio_path=root / "mix.wav",
                        stem_audio_paths={"vocals": root / "vocals.wav"},
                    )
                result = read_midi_score(merged)[0][0]
                curve = [cc.value for cc in result.control_changes if cc.number == 11]
                self.assertEqual(bool(curve), prepared)
                if prepared:
                    self.assertEqual(curve[-1], 127)
                self.assertEqual(stem.read_bytes(), source)

    def test_power_estimate_distinguishes_bass_and_drum_hits(self):
        note = CanonicalNote(49, 0, 0.2, 100)
        track = CanonicalTrack("弦乐", program=48, notes=[note])
        kit = replace(track, is_drum=True, program=0)
        kick = replace(kit, notes=[replace(note, pitch=36)])
        bass = replace(track, program=33)
        piano = replace(track, program=0)
        tracks = [track, kit, kick, bass, piano]
        self.assertEqual(mix._score_power(tracks, 10)[0], 1 + 1 + 6 + 4 + 1.5)
        self.assertEqual(mix._score_power([kit], 10)[0], 1)

    def test_only_relative_differences_in_aligned_recordings(self):
        score = np.repeat([0.2, 1.0, 0.2, 1.0], 100)
        audio = score * np.repeat([0.25, 4.0, 1.0, 1.0], 100)
        gains = mix._relative_gains(audio, score)
        long, short = gains
        self.assertLess(short[50], long[50])
        self.assertLess(long[50], 1)
        self.assertGreater(short[150], long[150])
        self.assertGreater(long[150], 1)
        self.assertLessEqual(np.max(abs(40 * np.log10(gains))), 3.601)
        burst = audio.copy()
        burst[140:170] *= 30
        np.testing.assert_allclose(40 * np.log10(mix._relative_gains(burst, score)[:, 155]), 3.6)
        np.testing.assert_allclose(gains, mix._relative_gains(audio * 0.1, score))
        self.assertIsNone(mix._relative_gains(audio[::-1], score))
        self.assertIsNone(mix._relative_gains(np.ones_like(audio), score))

    def test_brief_notes_follow_sounding_frames_and_held_notes_keep_the_attack(self):
        gains = np.ones((2, 800))
        gains[:, :5] = 1.1
        notes = [CanonicalNote(60, 0, end, 100) for end in (.01, .1, .2, 1.)]
        piano = CanonicalTrack("钢琴", notes=notes)
        hits = [CanonicalNote(36, i / 5, i / 5 + .1, 80) for i in range(64)]
        drums = CanonicalTrack("鼓", is_drum=True, notes=hits)
        with (
            patch.object(mix, "_recording_power", return_value=np.ones(800)),
            patch.object(mix, "_relative_gains", return_value=gains),
            patch.object(mix, "_quiet_phrase_gain", return_value=np.ones(800)),
        ):
            after = mix.balance_mix_dynamics([piano, replace(piano, program=24), drums], Path("mix.wav"))
        self.assertEqual([n.velocity for n in after[0].notes], [110, 110, 105, 110])

    def test_preserve_performance_and_protected_parts(self):
        notes = [CanonicalNote(60, i / 5, i / 5 + 0.15, 90) for i in range(80)]
        piano = CanonicalTrack("钢琴", notes=notes)
        kit = CanonicalTrack(
            "鼓",
            is_drum=True,
            notes=[replace(n, pitch=36 if i % 2 else 49) for i, n in enumerate(notes)],
        )
        protected = [
            replace(piano, program=33),
            replace(piano, pitch_bends=[(1.0, 500)]),
            replace(piano, control_changes=[CanonicalCC(11, 80, 0.3)]),
            replace(piano, default_muted=True),
        ]
        tracks = [piano, kit, *protected]
        with (
            patch.object(mix, "_recording_power", return_value=np.ones(800)),
            patch.object(mix, "_relative_gains", return_value=np.repeat([[1.], [1.1]], 800, axis=1)),
        ):
            after = mix.balance_mix_dynamics(tracks, Path("mix.wav"))
            held = replace(piano, notes=[CanonicalNote(60, 0, end, 100) for end in (.4, .6, .8)])
            result = mix.balance_mix_dynamics([held, *tracks], Path("mix.wav"))
            self.assertEqual([n.velocity for n in result[0].notes], [110, 105, 100])
            solo = [piano]
            self.assertIs(mix.balance_mix_dynamics(solo, Path("mix.wav")), solo)
        self.assertEqual(after[2:], protected)
        self.assertEqual(after[0].notes, [replace(n, velocity=99) for n in notes])
        self.assertEqual([n.velocity for n in after[1].notes[:2]], [90, 99])
        self.assertEqual([n.velocity for n in piano.notes], [90] * len(notes))
