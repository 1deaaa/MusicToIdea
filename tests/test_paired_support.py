"""双来源复核的边界、选择范围与数据隔离。"""

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from core.m2i.commands import support
from core.m2i.document import LoadedScore
from core.m2i.registry import CommandContext
from core.midi.note_support import measure_notes, weak_pair
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid
from review.note_model.comparison import neighborhood
from review.note_model.dual_review import select
from review.note_model.separate import join_batch


class Pulse:
    hop = 0.02

    def run(self, wave):
        silent = np.zeros((len(wave) // 320, 88))
        delayed = silent.copy()
        delayed[79:82, 39] = 0.9
        return {
            "onset": silent,
            "onset2": silent,
            "frame": silent,
            "frame2": delayed,
        }, None


class PairedSupportTests(TestCase):
    def test_slow_second_voice_and_truncated_input(self):
        rows = measure_notes(
            np.ones(32000), Pulse(), [(1, 60), (1, 61), (1, 60)], ends=[2, 2, 3]
        )
        self.assertEqual(rows[0, 0, :6].max(), 0)
        self.assertGreater(rows[0, 0, 7], 0.89)
        self.assertFalse(weak_pair(1, 2, rows[0, 0], rows[1, 0]))
        self.assertTrue(weak_pair(1, 2, rows[1, 0], rows[1, 0]))
        self.assertTrue(np.isnan(rows[2]).all())
        self.assertFalse(weak_pair(1, 2, rows[2, 0], rows[1, 0]))

    def test_gates_and_family_routing(self):
        notes = np.array(
            [
                [0.1, 0.4, 60, 0],
                [1, 2.5, 60, 1],
                [1, 2, 61, 0],
                [1, 2, 62, 2],
                [2, 3, 63, 3],
                [3, 4, 64, 1],
                [4, 5, 65, 0],
            ]
        )
        timing = np.zeros((7, 3, 13))
        timing[2, 1, 1] = 0.9
        timing[3, 1, 5] = 0.2
        timing[5, 0, 0] = 0.05
        timing[6, 2, 7] = 0.2
        self.assertEqual(
            select(notes, timing).tolist(),
            [False, False, True, False, False, False, False],
        )
        with self.assertRaises(ValueError):
            select(notes, timing[:, :2])

    def test_cli_does_not_classify_missing_measurements(self):
        tr = CanonicalTrack(
            "圆号", 60, notes=[CanonicalNote(p, 0.5, 1.0) for p in [60, 61, 62]]
        )
        score = LoadedScore("file", None, "片段", [tr], MasterTempoGrid())
        args = Namespace(
            selection=False,
            track="圆号",
            bars="1",
            limit=1,
            audio=Path("a.wav"),
            stem=Path("b.wav"),
        )
        mix = np.zeros((3, 3, 13))
        stem = mix.copy()
        stem[0, 0, 7] = 0.8
        stem[1, 0, 0] = np.nan
        with (
            patch.object(support, "load_score", return_value=score),
            patch.object(support, "analyze", return_value=(mix, stem)),
        ):
            data = support.handle(CommandContext(Path.cwd(), Path.cwd()), args).data
        self.assertEqual(
            (data["out_of_range"], data["weak_count"], data["measured"]), (1, 1, 2)
        )
        self.assertEqual(data["rows"][0][0], "n3")
        self.assertEqual(len(data["rows"][0]), len(data["columns"]))
        self.assertTrue(data["rows"][0][-1])

    def test_context_excludes_same_attack(self):
        notes = np.array([[0.0, 0.5, 60], [0.05, 1, 63], [3.0, 4, 67]])
        self.assertTrue(np.allclose(neighborhood(notes, np.ones((3, 2))), 0.5))

    def test_offline_batch_pads_and_preserves_channel_count(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "mono.wav"
            sf.write(f, np.ones(44100) * 0.2, 44100)
            join_batch([f], root)
            wave, sr = sf.read(root / "joined.wav")
            self.assertEqual(wave.shape, (4 * sr, 2))
            self.assertEqual(wave[: 3 * sr].max(), 0)
            np.testing.assert_allclose(wave[3 * sr :], 0.2, atol=0.001)

    def test_training_rejects_real_labels(self):
        from review.note_model.dual_review import learn

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(
                root / "recording.npz",
                notes=np.array([[1, 1.2, 68, 1, 60]]),
                timing=np.zeros((1, 2, 13)),
                y=np.ones((1, 5)),
                held=np.ones((1, 5)),
                synthetic=False,
            )
            with self.assertRaisesRegex(ValueError, "不得用实录"):
                learn(root)

    def test_independent_decoder_rates_one_weak_view_as_insufficient(self):
        from core.midi.note_support import weak_sources

        scores = np.zeros((3, 13))
        peer = scores.copy()
        scores[0, 7] = 0.8
        peer[1, 1] = 0.9
        a, b = weak_sources(np.ones(3), np.full(3, 1.3), scores, peer)
        self.assertEqual(a.tolist(), [False, True, True])
        self.assertEqual(b.tolist(), [True, False, True])
        self.assertFalse(weak_pair(1, 1, scores[2], peer[2]))
