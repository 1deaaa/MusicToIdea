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

    def test_only_relative_differences_in_aligned_recordings(self):
        score = np.repeat([0.2, 1.0, 0.2, 1.0], 100)
        audio = score * np.repeat([0.25, 4.0, 1.0, 1.0], 100)
        gain = mix._relative_gain(audio, score)
        self.assertLess(gain[50], 1)
        self.assertGreater(gain[150], 1)
        self.assertLessEqual(np.max(abs(40 * np.log10(gain))), 2.401)
        np.testing.assert_allclose(gain, mix._relative_gain(audio * 0.1, score))
        self.assertIsNone(mix._relative_gain(audio[::-1], score))
        self.assertIsNone(mix._relative_gain(np.ones_like(audio), score))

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
            patch.object(mix, "_relative_gain", return_value=np.full(800, 1.1)),
        ):
            after = mix.balance_mix_dynamics(tracks, Path("mix.wav"))
            solo = [piano]
            self.assertIs(mix.balance_mix_dynamics(solo, Path("mix.wav")), solo)
        self.assertEqual(after[2:], protected)
        self.assertEqual(after[0].notes, [replace(n, velocity=99) for n in notes])
        self.assertEqual([n.velocity for n in after[1].notes[:2]], [90, 99])
        self.assertEqual([n.velocity for n in piano.notes], [90] * len(notes))
