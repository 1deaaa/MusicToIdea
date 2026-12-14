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

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.is_bf16_supported", return_value=True)
    @patch("core.midi.dettato._load_pipeline")
    def test_oom_retries_cpu_and_low_rate(self, load, *_):
        model = unittest.mock.Mock()
        model.transcribe.return_value = SimpleNamespace(
            tracks=[],
            info={"drums": "skipped", "notes": {"transcribed": 0, "inserted": 0, "dropped": 0, "grouped": 0}},
        )
        load.side_effect = [torch.cuda.OutOfMemoryError(), model]
        logs = []
        self.assertEqual(transcribe_mix("a.wav", "models", logs.append), [])
        self.assertEqual([c.args[1] for c in load.call_args_list], ["cuda", "cpu"])
        self.assertTrue(any("跳过鼓组" in line for line in logs))

    def test_cli_protects_output(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "input.wav"
            path.touch()
            with self.assertRaisesRegex(ValueError, "覆盖"):
                handle_transcribe(None, Namespace(audio=path, out=Path(root)))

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
