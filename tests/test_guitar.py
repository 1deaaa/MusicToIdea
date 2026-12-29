"""吉他分窗归属回归，覆盖真换奏、叠奏和边界错分。"""

import unittest

import numpy as np

from core.midi.guitar import stabilize_guitar_tracks
from core.midi.postprocess import repair_premature_offsets_from_audio
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


class GuitarReleaseTests(unittest.TestCase):
    def test_damping_is_per_string_and_independent_of_note_order(self):
        sr = 16000
        time = np.arange(sr) / sr
        notes = [CanonicalNote(p, .20, .40) for p in (57, 64, 72)]

        def string(pitch, tail):
            hz = 440 * 2 ** ((pitch - 69) / 12)
            return np.sin(2 * np.pi * hz * time) * np.where(time < .40, 1., tail)

        wave = (string(57, .5) + string(64, .5) + string(72, 1.)) / 3
        for chord in (notes, notes[::-1]):
            track = CanonicalTrack("吉他", 29, role="guitar", notes=chord)
            result = repair_premature_offsets_from_audio(track, wave, sr)
            ends = {n.pitch: n.end for n in result.notes}
            for pitch in (57, 64):
                self.assertAlmostEqual(ends[pitch], .425)
            self.assertGreater(ends[72], .55)
        self.assertTrue(all(n.end == .40 for n in notes))

    def test_independent_pluck_and_non_guitar_keep_normal_sustain(self):
        sr = 16000
        time = np.arange(sr) / sr
        wave = np.sin(2 * np.pi * 220 * time) * np.where(time < .40, 1., .5)
        for role, pitches in (("guitar", [57]), ("bass", [57, 64])):
            track = CanonicalTrack("拨弦", 26 if role == "guitar" else 33, role=role,
                                   notes=[CanonicalNote(p, .20, .40) for p in pitches])
            result = repair_premature_offsets_from_audio(track, wave, sr)
            self.assertGreater(result.notes[0].end, .55)


class GuitarTests(unittest.TestCase):
    def setUp(self):
        self.wave = np.sin(2 * np.pi * 220 * np.arange(80000) / 16000)
        self.tracks = [CanonicalTrack(str(p), p) for p in (24, 29)]
        for i, owner in enumerate([0, 0, 1, 0, 0]):
            for j in range(10):
                start = 5 * i + j / 2
                self.tracks[owner].notes.append(CanonicalNote(50 + j, start, start + .4, 65 + j))

    def apply(self, middle=None):
        audio = np.concatenate([self.wave] * 2 + [self.wave if middle is None else middle] + [self.wave] * 2)
        return stabilize_guitar_tracks(self.tracks, audio)

    def test_island_preserves_every_note(self):
        result = self.apply(self.wave * .15)
        self.assertEqual([len(t.notes) for t in result], [50])
        self.assertEqual(result[0].notes, sorted(self.tracks[0].notes + self.tracks[1].notes, key=lambda n: n.start))
        self.assertEqual(len(self.tracks[0].notes), 40)

    def test_real_change(self):
        self.assertEqual(self.apply(np.sin(2 * np.pi * 2400 * np.arange(80000) / 16000)), self.tracks)

    def test_parallel_part(self):
        self.tracks[0].notes.extend(CanonicalNote(72, i, i + .9) for i in range(10, 15))
        for track in self.tracks:
            track.notes.sort(key=lambda n: n.start)
        self.assertEqual(self.apply(), self.tracks)

    def test_rest(self):
        self.tracks[0].notes = [n for n in self.tracks[0].notes if n.start < 7 or n.start > 17]
        self.assertEqual(self.apply(), self.tracks)

    def test_silence_and_fading_tail(self):
        track = CanonicalTrack("吉他", 24, notes=[
            CanonicalNote(57, 0, 2), CanonicalNote(66, 1, 2),
        ])
        audio = np.concatenate([self.wave[:8000], np.zeros(24000)])
        result = stabilize_guitar_tracks([track], audio)
        self.assertEqual(len(result[0].notes), 1)
        self.assertAlmostEqual(result[0].notes[0].end, .55, places=3)
        self.assertEqual(track.notes[0].end, 2)

    def test_boundary_repluck_and_sustain(self):
        from core.midi.guitar import boundary_attacks
        from core.midi_pipeline import _stitch_chunk_boundary_ties

        track = CanonicalTrack("吉他", 24, notes=[
            CanonicalNote(52, 4.6, 5), CanonicalNote(52, 5, 5.4),
        ])
        for gain, count in [(1, 1), (3, 2)]:
            audio = np.concatenate([self.wave, self.wave * gain])
            result = _stitch_chunk_boundary_ties(track, attacks=boundary_attacks(audio))
            self.assertEqual(len(result.notes), count)

    def test_expressive_tracks_are_left_intact(self):
        self.tracks[1].pitch_bends = [(10.5, 600)]
        self.assertIs(self.apply(), self.tracks)

    def test_padding_in_other_families(self):
        from core.midi_pipeline import _discard_padded_onsets

        held = CanonicalNote(57, 4.8, 5.4)
        grouped = {
            (60, False): CanonicalTrack("圆号", 60, notes=[held, CanonicalNote(62, 5, 6)]),
            (33, False): CanonicalTrack("贝斯", 33, notes=[CanonicalNote(42, 5.1, 5.4)]),
        }
        _discard_padded_onsets(grouped, 5)
        self.assertEqual(list(grouped), [(60, False)])
        self.assertEqual(grouped[(60, False)].notes, [held])

    def test_multitrack_export(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock, patch

        from muscriptor.events import NoteEndEvent, NoteStartEvent

        from core import midi_pipeline as pipeline
        from core.midi.exporter import read_midi_score
        from core.midi.postprocess import _PitchEnergyTracker
        from core.midi.schema import MasterTempoGrid

        model = Mock()
        model._program_for_instrument.side_effect = {"acoustic_guitar": 24, "clean_electric_guitar": 26}.get
        events = []
        for i, (pitch, at, name) in enumerate([
            (52, .3, "acoustic_guitar"), (64, .3, "clean_electric_guitar"),
            (67, 5.1, "clean_electric_guitar"),
        ]):
            onset = NoteStartEvent(pitch, at, i, name)
            events.extend([onset, NoteEndEvent(at + .4, onset)])
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(pipeline, "get_best_available_muscriptor_model", return_value=Mock()), \
                patch.object(pipeline, "load_audio_resampled", return_value=self.wave.astype(np.float32)), \
                patch.object(pipeline, "_load_muscriptor_model", return_value=model), \
                patch.object(pipeline, "_iter_muscriptor_events_guarded", return_value=events), \
                patch("core.midi.postprocess._PitchEnergyTracker", wraps=_PitchEnergyTracker) as tracker:
            path = pipeline.transcribe_muscriptor(
                "模拟音频.wav", Path(tmp) / "吉他.mid", target_profile="guitar",
                models_dir=Path(tmp), tempo_grid=MasterTempoGrid(), device="cpu", recover_velocity=False,
            )
            tracks, _, _ = read_midi_score(path)
            self.assertEqual([(t.program, [n.pitch for n in t.notes]) for t in tracks], [(24, [52]), (26, [64])])
            self.assertEqual(tracker.call_count, 1)

    def test_fragmented_parallel_voice(self):
        main = CanonicalTrack("扫弦", 24)
        lead = CanonicalTrack("过载", 29)
        clean = CanonicalTrack("电吉他", 26)
        for i in range(60):
            start = i / 2
            for pitch in [42, 49, 54, 59, 64]:
                main.notes.append(CanonicalNote(pitch, start, start + .4))
            if i // 10 in (1, 2, 3):
                track = clean if i // 10 == 2 else lead
                track.notes.append(CanonicalNote([64, 67, 69][i % 3], start, start + .4))
        tracks = [main, lead, clean]
        result = stabilize_guitar_tracks(tracks, np.tile(self.wave, 6))
        self.assertEqual([len(t.notes) for t in result], [300, 30])
        self.assertEqual(result[1].program, 25)
        self.assertEqual(len(lead.notes), 20)
        # 无齐奏证据的独立乐句，保留原来的演奏法。
        for n in lead.notes:
            n.pitch += 12
        self.assertEqual(stabilize_guitar_tracks(tracks, np.tile(self.wave, 6)), tracks)

    def test_ensemble_dynamics(self):
        from core.midi.guitar_dynamics import balance_guitar_velocities

        track = CanonicalTrack("分解", 24, notes=[
            CanonicalNote(57, i / 2, i / 2 + .45, 80) for i in range(20)
        ])
        wave = np.concatenate([self.wave * .1, self.wave])
        result = balance_guitar_velocities([track], wave)[0]
        self.assertLess(result.notes[3].velocity, result.notes[-3].velocity)
        self.assertEqual(track.notes[3].velocity, 80)
        self.assertEqual(balance_guitar_velocities([track], np.zeros_like(wave)), [track])
        self.assertEqual(balance_guitar_velocities([track], wave[:120]), [track])

    def test_quiet_pick_before_loud_chord(self):
        from core.midi.guitar_dynamics import balance_guitar_velocities

        # 两个短音的录音相同，第二个音刚收住就有强和弦，不能跟着变响。
        track = CanonicalTrack("拨弦", 29, notes=[
            CanonicalNote(57, 0, .15, 80), CanonicalNote(57, 1, 1.15, 80),
            *(CanonicalNote(p, 1.15, 2.5, 80) for p in (52, 59, 64)),
        ])
        wave = np.zeros(16000 * 3)
        wave[:2400] = wave[16000:18400] = .03
        wave[18400:40000] = .5
        result = balance_guitar_velocities([track], wave)[0]
        self.assertEqual([n.velocity for n in result.notes[:2]], [50, 50])
        self.assertGreater(result.notes[2].velocity, result.notes[1].velocity)
        self.assertTrue(all(n.velocity == 80 for n in track.notes))

    def test_clean_chord_swell_and_expression_reset(self):
        from core.midi.guitar_dynamics import balance_guitar_velocities

        clean = CanonicalTrack("净音", 26, notes=[
            CanonicalNote(k, i, i + .95, 66) for i in range(1, 5) for k in (52, 59, 64)
        ] + [CanonicalNote(65, 7, 7.2)])
        drive = CanonicalTrack("过载", 29, notes=[
            CanonicalNote(52, i / 4, i / 4 + .24, 85) for i in (*range(4), *range(20, 28))
        ])
        # 录音持续渐强，原合成包络在每次拨弦后快速衰减。
        wave = np.tile(self.wave, 2)
        wave[16000:80000] *= np.linspace(.12, .9, 64000)
        lead, result = balance_guitar_velocities([drive, clean], wave)
        cc = result.control_changes
        self.assertTrue(cc)
        self.assertTrue(all(c.number == 11 and 0 < c.value <= 127 for c in cc))
        self.assertTrue(all(a.time < b.time for a, b in zip(cc, cc[1:])))
        self.assertLess(min(c.value for c in cc if c.time < 2), max(c.value for c in cc if 4 < c.time < 5))
        self.assertEqual(cc[-1].value, 127)
        self.assertLess(cc[-1].time, 7)
        self.assertFalse(lead.control_changes)
        self.assertFalse(clean.control_changes)
        self.assertEqual([(n.start, n.end, n.pitch) for n in result.notes],
                         [(n.start, n.end, n.pitch) for n in clean.notes])

        drive.notes.append(CanonicalNote(64, 2, 4))
        self.assertFalse(balance_guitar_velocities([drive, clean], wave)[1].control_changes)
        drive.notes.pop()
        clean.control_changes = [CanonicalCC(11, 95, 1)]
        self.assertEqual(balance_guitar_velocities([drive, clean], wave)[1].control_changes,
                         clean.control_changes)
