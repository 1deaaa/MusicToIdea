"""跨来源起音匹配不应破坏齐奏、重击或原始分轨。"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import mido
from unittest.mock import Mock

from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_to_canonical_tracks
from core.midi.recovery import recover_missing
from core.midi.schema import CanonicalNote, CanonicalTrack


def track(*times, pitch=60, **opts):
    return CanonicalTrack("Test", notes=[CanonicalNote(pitch, t, t + 0.5) for t in times], **opts)


class RecoveryTests(unittest.TestCase):
    def test_weak_rhythm_guitar_preserves_unison_without_duplicate_recovery(self):
        times = list(range(24))
        piano = track(*times, pitch=60, role="piano")
        notes = [CanonicalNote(p, t, t + .4) for t in times for p in (48, 55, 60)]
        guitar = CanonicalTrack("扫弦", program=26, role="guitar", notes=notes)
        muted = replace(guitar, default_muted=True, aux_reason="弱轨",
                        notes=[replace(n, velocity=56) for n in notes])
        mix = [(n.pitch, n.start) for n in notes]
        source = [guitar, piano, track(0, pitch=48)]
        result = recover_missing(source, [muted, piano], lambda: mix[:-3])
        expected = [replace(n, velocity=34 if n.start < 23 else 24) for n in notes]
        self.assertEqual(result, [replace(muted, notes=expected, default_muted=False, aux_reason=""), piano])
        self.assertTrue(muted.default_muted)
        self.assertEqual(guitar.notes[0].velocity, 80)

        for original, merged, hits in (
            ([muted, piano], [muted, piano], mix),
            (source, [muted], mix),
            (source, [muted, piano], [(p, t) for p, t in mix if p != 55]),
            (source, [muted, piano], [(p, t) for p, t in mix if t < 10]),
            (source, [replace(muted, notes=notes[:-1]), piano], mix),
            (source, [muted, replace(guitar, program=29), piano], mix),
        ):
            self.assertTrue(recover_missing(original, merged, lambda: hits)[0].default_muted)

    def test_repeated_attacks_and_silent_stems(self):
        stems = [track(0, 0.2, 0.4, 1), track(0.21), track(2, default_muted=True), track(3, is_drum=True)]
        active = [track(0)]
        out = recover_missing(stems, active, lambda: [(60, x) for x in (0, 0.22, 0.4, 2, 3)])
        self.assertEqual([n.start for n in out[-1].notes], [0.2, 0.4])
        self.assertEqual(out[-1].notes[0].end, 0.4)
        self.assertEqual(stems[0].notes[1].end, 0.7)
        self.assertEqual(len(active), 1)

    def test_recovered_voices_preserve_source_instruments_and_repeated_picking(self):
        stems = [
            track(0, 0.07, 0.14, program=24, role="guitar"),
            track(0.4, pitch=67, program=16, role="synth_misc"),
            track(0.6, pitch=69, program=33, role="bass"),
        ]
        hits = [(n.pitch, n.start) for t in stems for n in t.notes]
        out = recover_missing(stems, [], lambda: hits)
        self.assertEqual([t.program for t in out], [24, 16, 33])
        self.assertEqual([n.start for n in out[0].notes], [0, 0.07, 0.14])
        self.assertTrue(all(t.role == "recovered" for t in out))
        self.assertEqual(stems[0].notes[0].end, 0.5)

    def test_octave_requires_local_repetition(self):
        result = recover_missing([track(1, 2, 3, 9)], [], lambda: [(60, 1), (72, 2), (60, 3), (72, 9)])
        self.assertEqual([n.start for n in result[0].notes], [1, 2, 3])

    def test_no_work_and_full_channels(self):
        infer = Mock()
        stems = [track(1)]
        self.assertEqual(recover_missing(stems, stems, infer), stems)
        infer.assert_not_called()
        merged = [track(2, program=i) for i in range(15)]
        out = recover_missing(stems, merged, lambda: [(60, 1)])
        self.assertEqual(len(out), 16)
        out.extend([track(3, is_drum=True), track(4, is_drum=True)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "multi.mid"
            export_canonical_tracks_to_midi(out, path)
            midi = mido.MidiFile(path)
            assignments = []
            for tr in midi.tracks[1:]:
                port = next((m.port for m in tr if m.type == "midi_port"), 0)
                channel = next(m.channel for m in tr if m.type == "program_change")
                assignments.append((port, channel))
            self.assertEqual(len(set(assignments)), len(out))
            self.assertEqual(assignments[-3:], [(1, 0), (0, 9), (1, 9)])
            self.assertEqual(len(read_midi_to_canonical_tracks(path)), len(out))
