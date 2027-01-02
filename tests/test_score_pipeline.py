"""转谱输入、合谱顺序和复核资源的生命周期。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.instrumentation import Palette
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid
from core.midi.postprocess import apply_multistem_mix_intelligence
from core.midi_pipeline import (
    MixReference,
    load_audio_resampled,
    make_score_reviewer,
    classify_stem_role,
)
from core.pipeline import SeparationConfig, SeparationRunner


class ScorePipelineTest(unittest.TestCase):
    def test_near_silent_drum_stem_is_reversible_and_preserves_single_hits(self):
        kit = CanonicalTrack("鼓", role="drums", is_drum=True, notes=[CanonicalNote(36, .2, .3)])
        piano = CanonicalTrack("钢琴", role="piano", notes=[CanonicalNote(60, .2, .6)])
        with tempfile.TemporaryDirectory() as folder:
            drum = Path(folder) / "drums.wav"
            mix = Path(folder) / "mix.wav"
            noise = np.full((80000, 2), .0001, dtype=np.float32)
            sf.write(drum, noise, 16000, subtype="FLOAT")
            sf.write(mix, noise * 1000, 16000, subtype="FLOAT")

            def result(prepared=True, **options):
                tracks = apply_multistem_mix_intelligence(
                    [piano, kit], stem_audio_paths={"drums": drum}, mix_audio_path=mix,
                    prepared_stems=prepared, **options,
                )
                return next(t for t in tracks if t.is_drum)

            muted = result()
            self.assertTrue(muted.default_muted)
            self.assertEqual(muted.notes, kit.notes)
            self.assertFalse(kit.default_muted)
            self.assertFalse(result(prepared=False).default_muted)
            self.assertFalse(result(auto_mute_aux=False).default_muted)
            self.assertFalse(result(palette=Palette("exact", (0, 128))).default_muted)
            sf.write(mix, noise * 10, 16000, subtype="FLOAT")
            self.assertFalse(result().default_muted)
            sf.write(mix, noise * 1000, 16000, subtype="FLOAT")
            # 末尾仅一击，左右反相，在单声道统计中会消失。
            noise[-1] = [.02, -.02]
            sf.write(drum, noise, 16000, subtype="FLOAT")
            self.assertFalse(result().default_muted)

    def test_prominent_bass_keeps_the_stem_balance_with_half_timbre_trim(self):
        def part(role, pitch, program=0):
            return CanonicalTrack(role, role=role, program=program, is_drum=role == "drums",
                                  notes=[CanonicalNote(pitch, i, i + .3, 80) for i in range(65)])

        bass = part("bass", 36, 33)
        parts = [bass, part("drums", 38), part("vocals", 68, 66), part("piano", 60)]
        levels = {"bass": (-16., .025), "drums": (-15., .02), "vocals": (-12., .04)}

        def velocity(palette=Palette()):
            with patch("core.midi.postprocess._measure_audio_stem_stats", side_effect=lambda p: levels[p.name]):
                tracks = apply_multistem_mix_intelligence(
                    parts, prepared_stems=True, palette=palette,
                    stem_audio_paths={role: Path(role) for role in levels},
                )
            return tracks[0].notes[0].velocity

        # 保留按原声的 -4 dB 差值计算的力度，只叠加音色表中一半的衰减。
        self.assertEqual(velocity(), 66)
        self.assertEqual(bass.notes[0].velocity, 80)
        self.assertEqual(velocity(Palette("exact", (33, 66, 128))), 62)
        levels["bass"] = (-16., .01)
        self.assertEqual(velocity(), 62)
        levels["bass"] = (-16., .025)
        bass.control_changes.append(CanonicalCC(7, 90, 0.))
        self.assertEqual(velocity(), 62)
        bass.control_changes.clear()
        for note in bass.notes:
            note.pitch = 60
        self.assertEqual(velocity(), 62)

    @patch("core.pipeline.cuda_ready", return_value=True)
    @patch("core.pipeline.cuda_precision", return_value="FP16")
    def test_nonfinite_separator_retry_is_isolated_and_bounded(self, *_):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runner = SeparationRunner(root, root)
            attempts = []

            def separate(cmd, report):
                target = Path(cmd[cmd.index("--output_dir") + 1])
                attempts.append("--use_autocast" in cmd)
                if attempts[-1]:
                    (target / "stem-1.wav").write_bytes(b"partial")
                    report("InvalidAudioDataError: Audio data must contain only finite values")
                    return 1
                (target / "stem-2.wav").write_bytes(b"complete")
                return 0

            def run(autocast=True):
                return runner._run_model_step(
                    model_id="sw_fixed", input_file=root / "in.wav", target_dir=root / "out",
                    output_format="WAV", overlap=4, use_autocast=autocast, low_vram_mode=False,
                    segment_size_override=0, custom_output_names={"drums": "鼓", "vocals": "人声"},
                    log_cb=lambda _: None,
                )

            with patch.object(runner, "_run_separator_process", side_effect=separate):
                result = run()
            self.assertEqual(attempts, [True, False])
            self.assertEqual(list(result), ["人声"])
            self.assertEqual(result["人声"].read_bytes(), b"complete")

            def fail(cmd, report):
                report("RuntimeError: CUDA out of memory")
                report("worker stopped")
                return 1

            with patch.object(runner, "_run_separator_process", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "退出码 1.*CUDA out of memory"):
                    run()
            self.assertFalse((root / "out" / "鼓.wav").exists())

            for autocast, message, count in (
                (True, "Cannot write file", 1),
                (False, "Audio data must contain only finite values", 1),
                (True, "Audio data must contain only finite values", 2),
            ):
                with self.subTest(autocast=autocast, message=message):
                    with patch.object(runner, "_run_separator_process",
                                      side_effect=lambda cmd, report: report(message) or 1) as call:
                        with self.assertRaisesRegex(RuntimeError, "退出码 1"):
                            run(autocast)
                        self.assertEqual(call.call_count, count)

    def test_vocal_balance_preserves_performance_and_existing_mix(self):
        def part(role, pitch):
            return CanonicalTrack(role, role=role, is_drum=role == "drums", notes=[
                CanonicalNote(pitch, i * .5, i * .5 + .2, 80 + i % 10) for i in range(80)
            ])

        voice, drum, bass = part("vocals", 60), part("drums", 38), part("bass", 40)
        levels = {"vocals": (-12., .04), "drums": (-20., .01), "bass": (-19., .02)}

        def mix(prepared=True, palette=Palette()):
            with patch("core.midi.postprocess._measure_audio_stem_stats", side_effect=lambda p: levels[p.name]):
                return apply_multistem_mix_intelligence(
                    [voice, drum, bass], prepared_stems=prepared, palette=palette,
                    stem_audio_paths={role: Path(role) for role in levels},
                )

        original = mix(False)
        balanced = mix()
        self.assertEqual([t.notes for t in balanced], [t.notes for t in original])
        self.assertEqual([t.control_changes for t in balanced],
                         [[CanonicalCC(7, 115, 0.)], [CanonicalCC(7, 87, 0.)], []])
        self.assertFalse(voice.control_changes or drum.control_changes)
        self.assertEqual(mix(palette=Palette("exact", (0, 40, 128))), original)
        levels["drums"] = (-20., .05)
        self.assertEqual(mix(), original)
        levels["drums"] = (-20., .01)
        drum.control_changes = [CanonicalCC(11, 88, 1.)]
        self.assertEqual(mix(), mix(False))
        drum.control_changes.clear()
        for n in drum.notes:
            n.start += 50
            n.end += 50
        self.assertEqual(mix(), mix(False))

    def test_reference_channels_and_resource_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "原声.wav"
            x = np.random.default_rng(12).normal(size=(44100, 2)) * 0.02
            sf.write(path, x, 44100)
            expected = load_audio_resampled(path, target_sr=16000)
            ref = MixReference(path)
            tracks = [
                CanonicalTrack("弦", 48, notes=[CanonicalNote(60, 0.1, 0.35)]),
                CanonicalTrack("笛", 73, notes=[CanonicalNote(70, 0.3, 0.6)]),
            ]
            model = SimpleNamespace(
                run=lambda w: ({}, None),
                notes=lambda m: dict(
                    pitch=[63], onset=[0.15], offset=[0.4], conf=[0.92]
                ),
            )
            with (
                patch("core.midi_pipeline.sf.read", wraps=sf.read) as read,
                patch(
                    "core.midi_pipeline.get_model_status",
                    return_value=SimpleNamespace(is_ready=True, ckpt_path=path),
                ),
                patch(
                    "core.midi.mix_evidence.load_detector", return_value=model
                ) as loader,
            ):
                np.testing.assert_allclose(ref.channels[0], expected, atol=1e-6)
                reviewer = make_score_reviewer(path, folder, reference=ref)
                result = reviewer(tracks, tracks, {})
                self.assertEqual(result.review["notes"][0]["pitch"], 63)
                self.assertEqual(result.tracks, tracks)
                read.assert_called_once()
                loader.assert_called_once()
            sf.write(path, x[:, 0], 44100)
            self.assertIsNone(MixReference(path).channels[1])

    def test_prepared_stems_and_midi_metadata(self):
        tracks = [
            CanonicalTrack(
                "管", 60, role="wind", notes=[CanonicalNote(60, 1.0, 1.2, 9)]
            ),
            CanonicalTrack(
                "弦", 48, role="strings", notes=[CanonicalNote(55, 1.0, 1.5)]
            ),
        ]
        with patch(
            "core.midi.postprocess.consolidate_voice_leading_hops",
            side_effect=lambda t, **kw: t,
        ) as clean:
            apply_multistem_mix_intelligence(tracks, prepared_stems=True)
            clean.assert_not_called()
            apply_multistem_mix_intelligence(tracks)
            self.assertEqual(clean.call_count, 2)
        grid = MasterTempoGrid(
            steady=False, tempo_changes=((0, 120), (1, 100), (2.2, 90))
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "谱.mid"
            export_canonical_tracks_to_midi(tracks, path, tempo_grid=grid)
            actual, inherited, _ = read_midi_score(path)
            self.assertAlmostEqual(inherited.tempo_changes[-1][0], 2.2, places=3)
            self.assertEqual(actual[0].notes[0].velocity, 9)

    def test_mp3_delivery_does_not_feed_compressed_audio_back(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            song = root / "试验_(Piano).wav"
            song.write_bytes(b"source")
            runner = SeparationRunner(root, root)
            config = SeparationConfig(
                "six_stem_direct",
                (song,),
                root / "out",
                output_format="MP3",
                enable_midi=True,
                midi_merge_score=False,
            )
            roles = []

            def separate(*, target_dir, output_format, custom_output_names, **kw):
                self.assertEqual(output_format, "WAV")
                files = {
                    name: target_dir / (name + ".wav")
                    for name in custom_output_names.values()
                }
                for p in files.values():
                    p.write_bytes(b"wav")
                return files

            def merge(stems, target, *args, **kwargs):
                target.write_bytes(b"merged")
                return target

            def encode(src, dest, fmt):
                self.assertEqual(fmt, "MP3")
                dest.write_bytes(b"mp3")
                return dest

            def convert(*, audio_path, stem_role, out_midi_path, **kwargs):
                self.assertEqual(audio_path.read_bytes(), b"wav")
                roles.append(stem_role)
                out_midi_path.write_bytes(b"midi")
                return out_midi_path

            with (
                patch("core.pipeline.get_missing_models_for_mode", return_value=[]),
                patch("core.pipeline.auto_register_models"),
                patch("core.pipeline.configure_ffmpeg_env"),
                patch(
                    "core.pipeline.estimate_audio_master_tempo",
                    return_value=MasterTempoGrid(),
                ),
                patch.object(runner, "_run_model_step", side_effect=separate),
                patch.object(runner, "_merge_accompaniment", side_effect=merge),
                patch.object(runner, "_export_final_audio", side_effect=encode),
                patch("core.pipeline.transcribe_stem_to_midi", side_effect=convert),
            ):
                result = runner.run_batch(config, log_cb=lambda s: None)[0]
            self.assertCountEqual(
                roles, ["piano", "guitar", "vocals", "bass", "drums", "other"]
            )
            self.assertEqual(len(result.generated_files), 13)
            self.assertTrue(
                all(
                    f.is_file() and f.suffix in (".mid", ".mp3")
                    for f in result.generated_files
                )
            )
            self.assertEqual(classify_stem_role("例_(SW人声参考).flac"), "diagnostic")
