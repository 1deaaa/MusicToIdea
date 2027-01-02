"""整曲速写、同度声部及拍点网格回归。"""

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pretty_midi
import torch

from core.m2i.commands.transcribe import handle_transcribe
from core.midi.dettato import _canonical_tracks, transcribe_mix
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.tempo import estimate_master_tempo_from_beats
from core.midi_editor_service import _friendly_midi_role_label
from core.model_catalog import DETTATO_STAGES, get_missing_models_for_direct_midi


class FastScoreTests(unittest.TestCase):
    def test_isolated_pack(self):
        with TemporaryDirectory() as root:
            self.assertEqual(
                [s.model_id for s in get_missing_models_for_direct_midi("dettato", root)],
                list(DETTATO_STAGES),
            )
            defaults = get_missing_models_for_direct_midi("auto", root)
            self.assertFalse({"dettato_evidence", "dettato_grouper"} & {s.model_id for s in defaults})

    def test_unison_and_channel_roundtrip(self):
        tracks = [
            SimpleNamespace(program=p, is_drum=d, name=str(p), notes=[(0.4, 1.0, 60, 91)])
            for p, d in [(0, False), (27, False), (0, True)]
        ]
        with TemporaryDirectory() as root:
            path = Path(root) / "钢琴与吉他_(dettato).mid"
            export_canonical_tracks_to_midi(_canonical_tracks(SimpleNamespace(tracks=tracks)), path)
            self.assertEqual(_friendly_midi_role_label(path), "整曲速写")
            score = pretty_midi.PrettyMIDI(str(path))
            self.assertCountEqual(
                [(i.program, i.is_drum, i.notes[0].velocity) for i in score.instruments],
                [(0, False, 91), (27, False, 91), (0, True, 91)],
            )

    @patch("core.midi.dettato.cuda_precision", return_value="BF16")
    @patch("core.midi.dettato.dettato_device", return_value="cuda")
    @patch("core.midi.dettato._load_pipeline")
    def test_oom_retries_cpu_and_low_rate(self, load, *_):
        model = unittest.mock.Mock()
        model.transcribe.return_value = SimpleNamespace(
            tracks=[],
            info={"drums": "skipped", "notes": {"transcribed": 0, "inserted": 0, "dropped": 0, "grouped": 0}},
        )
        load.side_effect = [torch.cuda.OutOfMemoryError(), torch.cuda.OutOfMemoryError(), model]
        logs = []
        self.assertEqual(transcribe_mix("a.wav", "models", logs.append), [])
        self.assertEqual([c.args[1] for c in load.call_args_list], ["cuda", "cuda", "cpu"])
        self.assertEqual([c.kwargs["batch_limit"] for c in load.call_args_list[:2]], [2, 1])
        self.assertTrue(any("跳过鼓组" in line for line in logs))

    def test_cli_protects_output(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "input.wav"
            path.touch()
            with self.assertRaisesRegex(ValueError, "覆盖"):
                handle_transcribe(None, Namespace(audio=path, out=Path(root)))

    def test_follow_five_beats_trusts_stable_downbeats(self):
        beats = np.arange(100) * .5
        grid = estimate_master_tempo_from_beats(beats, beats[2::5], tempo_mode="follow")
        self.assertEqual(grid.beats_per_bar, 5)
        self.assertEqual(grid.meters, ((0., 2, 4), (2., 5, 4)))

    def test_follow_five_beats_requires_repetition_and_consistent_bass_phase(self):
        from core.midi.meter import five_beat_grid

        beats = np.arange(200) * .4
        time = np.arange(6400) / 16000
        def phrase(phase):
            freqs = np.roll([84, 330, 478, 625, 775], phase)
            return np.tile(np.sin(2 * np.pi * freqs[:, None] * time).ravel(), 10)

        wave = np.tile(phrase(1), 4)
        incomplete = np.delete(beats, np.arange(12, 198, 13))
        grid = estimate_master_tempo_from_beats(
            incomplete, incomplete, tempo_mode="follow", waveform=wave
        )
        self.assertEqual(grid.beats_per_bar, 5)
        self.assertEqual(grid.meters, ((0., 1, 4), (1., 5, 4)))
        restored, downbeats = five_beat_grid(incomplete, incomplete, wave, 16000)
        np.testing.assert_allclose(restored, beats)
        np.testing.assert_allclose(downbeats, beats[1::5])
        self.assertIsNone(five_beat_grid(beats, beats[::4], wave, 16000))
        self.assertIsNone(five_beat_grid(beats, beats, np.zeros_like(wave), 16000))
        mixed = np.tile(np.r_[phrase(1), phrase(2)], 2)
        self.assertIsNone(five_beat_grid(beats, beats, mixed, 16000))
        self.assertEqual(estimate_master_tempo_from_beats(beats, waveform=wave).beats_per_bar, 4)

    def test_follow_repeated_double_time(self):
        ticks = np.arange(480)
        # 每段先以慢拍开始，再把八分音符也检出为拍点。
        beats = ticks[((ticks % 160) >= 56) | (ticks % 2 == 0)] * .5
        downbeats = beats[::4]
        grid = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode="follow")
        self.assertEqual(grid.bpm, 60)
        self.assertEqual(grid.beats_per_bar, 4)
        self.assertEqual(estimate_master_tempo_from_beats(beats, downbeats).bpm, 120)
        self.assertEqual(estimate_master_tempo_from_beats(beats, tempo_mode="follow").bpm, 120)
        with TemporaryDirectory() as root:
            path = Path(root) / "meter.mid"
            track = SimpleNamespace(name="p", program=0, is_drum=False, notes=[(238.25, 239.5, 62, 91)])
            export_canonical_tracks_to_midi(
                _canonical_tracks(SimpleNamespace(tracks=[track])), path, tempo_grid=grid
            )
            score = pretty_midi.PrettyMIDI(str(path))
            np.testing.assert_allclose(score.get_downbeats(), np.arange(0, 240, 4))
            self.assertAlmostEqual(score.instruments[0].notes[0].start, 238.25, delta=.002)

    def test_follow_folded_tempo_retains_pickup_and_note_times(self):
        for raw, stride, expected, pickup in ((220, 4, 220, 2), (220, 8, 110, 1), (55, 2, 110, 2)):
            beats = np.arange(128) * 60 / raw + .14
            downbeats = beats[1::stride]
            grid = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode="follow")
            self.assertEqual(grid.bpm, expected)
            self.assertEqual(grid.meters, ((0, pickup, 4), (pickup, 4, 4)))
            self.assertEqual(estimate_master_tempo_from_beats(beats, downbeats).bpm, 110)
            with TemporaryDirectory() as root:
                path = Path(root) / "scaled.mid"
                track = SimpleNamespace(name="p", program=0, is_drum=False, notes=[(.27, 13.78, 62, 91)])
                export_canonical_tracks_to_midi(
                    _canonical_tracks(SimpleNamespace(tracks=[track])), path, tempo_grid=grid
                )
                score = pretty_midi.PrettyMIDI(str(path))
                np.testing.assert_allclose(score.get_downbeats()[1:5], downbeats[:4], atol=.002)
                note = score.instruments[0].notes[0]
                np.testing.assert_allclose([note.start, note.end], [.27, 13.78], atol=.002)

    def test_follow_folded_tempo_rejects_uncertain_phase(self):
        beats = np.arange(128) * 60 / 220 + .14
        shifted = beats[1::4].copy()
        shifted[16:] += .12
        for downbeats in ([], beats[1:24:4], shifted):
            grid = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode="follow")
            self.assertEqual(grid.bpm, 110)
            self.assertFalse(grid.meters)
            self.assertEqual(grid.tempo_changes, ((0., 110.),))

    def test_follow_preserves_fast_song_with_one_slow_intro(self):
        ticks = np.arange(480)
        beats = ticks[(ticks >= 160) | (ticks % 2 == 0)] * .5
        grid = estimate_master_tempo_from_beats(beats, beats[::4], tempo_mode="follow")
        self.assertEqual(grid.bpm, 120)

    def test_follow_pickup_requires_consistent_downbeats(self):
        beats = np.arange(100) * .5
        downbeats = beats[3::4]
        grid = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode="follow")
        self.assertEqual(grid.meters, ((0, 3, 4), (3, 4, 4)))
        self.assertFalse(estimate_master_tempo_from_beats(beats, downbeats).meters)
        for ambiguous in (downbeats[:5], beats[::4], np.r_[downbeats[:12], beats[48::4]]):
            self.assertFalse(estimate_master_tempo_from_beats(beats, ambiguous, tempo_mode="follow").meters)
        with TemporaryDirectory() as root:
            path = Path(root) / "pickup.mid"
            track = SimpleNamespace(name="p", program=0, is_drum=False, notes=[(.25, 49.75, 62, 91)])
            export_canonical_tracks_to_midi(
                _canonical_tracks(SimpleNamespace(tracks=[track])), path, tempo_grid=grid
            )
            score = pretty_midi.PrettyMIDI(str(path))
            np.testing.assert_allclose(score.get_downbeats(), np.r_[0., downbeats])
            self.assertAlmostEqual(score.instruments[0].notes[0].start, .25)

    def test_follow_short_bar_requires_stable_sections(self):
        beats = np.arange(90) * .5
        downbeats = np.r_[beats[:41:4], beats[42::4]]
        grid = estimate_master_tempo_from_beats(beats, downbeats, tempo_mode="follow")
        self.assertEqual(grid.meters, ((0, 4, 4), (40, 2, 4), (42, 4, 4)))
        partial = estimate_master_tempo_from_beats(beats, downbeats[:16], tempo_mode="follow")
        self.assertFalse(partial.meters)
        ambiguous = np.r_[beats[:41:4], beats[42:50:2], beats[50::4]]
        grid = estimate_master_tempo_from_beats(beats, ambiguous, tempo_mode="follow")
        self.assertFalse(grid.meters)

    def test_sparse_beats_need_independent_bar_evidence(self):
        from core.midi.tempo import _follow_sparse_beats

        beats = np.arange(120) * .5
        sparse = beats[(np.arange(120) % 14 < 4) | (np.arange(120) % 2 == 0)]
        self.assertFalse(_follow_sparse_beats(sparse, beats[::8], 120, 4))
        self.assertFalse(_follow_sparse_beats(sparse, [], 120, 4))
        changes = _follow_sparse_beats(sparse, beats[::4], 120, 4)
        self.assertTrue(changes)
        self.assertTrue(all(rate == 120 for _, rate in changes))

    def test_grid_phase_and_drift(self):
        beats = np.arange(100) * 0.5
        steady = estimate_master_tempo_from_beats(beats, tempo_mode="follow")
        self.assertTrue(steady.steady)
        delayed = estimate_master_tempo_from_beats(beats + 0.16, tempo_mode="follow")
        self.assertAlmostEqual(delayed.tempo_changes[1][0], 2.16)
        ramp = np.cumsum(np.linspace(0.62, 0.45, 120))
        grid = estimate_master_tempo_from_beats(ramp, tempo_mode="follow")
        self.assertFalse(grid.steady)
        with TemporaryDirectory() as root:
            path = Path(root) / "ramp.mid"
            track = SimpleNamespace(name="p", program=0, is_drum=False, notes=[(ramp[-2], ramp[-1], 62, 91)])
            export_canonical_tracks_to_midi(
                _canonical_tracks(SimpleNamespace(tracks=[track])), path, tempo_grid=grid
            )
            score = pretty_midi.PrettyMIDI(str(path))
            self.assertAlmostEqual(score.instruments[0].notes[0].start, ramp[-2], delta=0.002)
            self.assertLess(np.max(np.min(abs(ramp[:-2, None] - score.get_beats()), axis=1)), 0.02)
