"""吉他、贝斯和管乐滑音只写入可独立控制的单音区间。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from core.midi.guitar_glides import _bends, restore_bass_glides, restore_guitar_glides, restore_wind_glides
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


def _tone(depth, frequency=440, partials=(1, 2, 3, 4), *, rate=5):
    time = np.arange(16000) / 16000
    deviation = depth * np.sin(2 * np.pi * rate * time)
    phase = np.cumsum(2 * np.pi * frequency * 2 ** (deviation / 12) / 16000)
    return sum(.15 * np.sin(h * phase) for h in partials)


class GuitarGlideTests(unittest.TestCase):
    def setUp(self):
        self.note = CanonicalNote(69, .05, .95)

    def test_single_pitch_and_silence_stay_flat(self):
        for wave in (_tone(0), np.zeros(16000)):
            self.assertEqual(_bends(wave, [self.note]), [])

    def test_low_bass_bend_does_not_transfer_to_guitar(self):
        notes = [replace(self.note, pitch=33)]
        wave = _tone(.65, 55, (1, 2))
        self.assertFalse(_bends(wave, notes))
        self.assertFalse(_bends(_tone(0, 55, (1, 2)), notes, instrument="bass"))
        events = _bends(wave, notes, instrument="bass")
        self.assertGreater(max(abs(v) for _, v in events), 1200)
        self.assertEqual(events[-1][1], 0)

    def test_two_partial_guitar_needs_a_clear_bend(self):
        for depth in (0, .22):
            self.assertFalse(_bends(_tone(depth, partials=(1, 2)), [self.note]))
        wave = _tone(.72, partials=(1, 2))
        events = _bends(wave, [self.note])
        self.assertGreater(max(abs(v) for _, v in events), 1400)
        self.assertEqual(events[0][1], 0)
        self.assertEqual(events[-1][1], 0)
        self.assertFalse(_bends(wave, [self.note, replace(self.note, pitch=64)]))

    def test_bass_requires_sustained_bend_and_one_unprotected_track(self):
        note = replace(self.note, pitch=45)
        bass = CanonicalTrack("电贝斯", 33, role="bass", notes=[note])
        self.assertFalse(_bends(_tone(.22, 110), bass.notes, instrument="bass"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bass.wav"
            sf.write(path, _tone(.65, 110), 16000)
            stems = {"bass": path}
            for tracks in ([bass, bass], [replace(bass, program=38)],
                           [replace(bass, pitch_bends=[(.2, 42)])],
                           [replace(bass, control_changes=[CanonicalCC(101, 0, 0.)])]):
                self.assertIs(restore_bass_glides(tracks, stems), tracks)
            result = restore_bass_glides([bass], stems)[0]
        self.assertFalse(bass.pitch_bends)
        self.assertEqual(result.notes, [note])
        self.assertGreater(max(abs(v) for t, v in result.pitch_bends), 1200)
        self.assertEqual(result.pitch_bends[-1][1], 0)

    def test_sax_requires_its_own_stem_and_three_sustained_partials(self):
        sax = CanonicalTrack("萨克斯", 65, role="wind", notes=[self.note])
        other = replace(sax, role="other")
        protected = [
            replace(sax, program=62), replace(sax, default_muted=True),
            replace(sax, pitch_bends=[(.1, 15)]),
            replace(sax, notes=[self.note, replace(self.note, pitch=64)]),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "wind.wav"
            stems = {"wind": path}
            for source in (_tone(.22), _tone(.70, partials=(1, 2))):
                sf.write(path, source, 16000)
                self.assertEqual(restore_wind_glides([sax], stems), [sax])
            trumpet = replace(sax, program=56)
            sf.write(path, _tone(.44, rate=2), 16000)
            self.assertEqual(restore_wind_glides([trumpet], stems), [trumpet])
            sf.write(path, _tone(.70, rate=2), 16000)
            self.assertTrue(restore_wind_glides([trumpet], stems)[0].pitch_bends)
            result = restore_wind_glides([sax, other, *protected], stems)
            self.assertEqual(result[1:], [other, *protected])
            self.assertTrue(result[0].pitch_bends)
            self.assertEqual(result[0].pitch_bends[-1][1], 0)
            self.assertEqual(restore_wind_glides([other], {"other": path})[0].pitch_bends,
                             result[0].pitch_bends)
            self.assertFalse(sax.pitch_bends)

    def test_bend_resets_before_another_string_and_resumes_after_release(self):
        chord = CanonicalNote(64, .36, .62)
        events = _bends(_tone(.45), [chord, self.note])
        left = [(t, v) for t, v in events if t < chord.start]
        right = [(t, v) for t, v in events if t > chord.end]
        self.assertEqual(events, left + right)
        for part in (left, right):
            self.assertGreater(len(part), 4)
            self.assertEqual(part[0][1], 0)
            self.assertEqual(part[-1][1], 0)
            self.assertGreater(max(abs(v) for _, v in part), 800)

    def test_keeps_existing_expression_other_stems_and_original_notes(self):
        source = CanonicalTrack("吉他", 26, role="guitar", notes=[self.note])
        protected = [
            replace(source, pitch_bends=[(.2, 1024)]),
            replace(source, control_changes=[CanonicalCC(64, 127, 0)]),
            replace(source, role="other"),
            replace(source, default_muted=True),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "guitar.wav"
            sf.write(path, _tone(.4), 16000)
            result = restore_guitar_glides([source, *protected], {"guitar": path})
        self.assertTrue(result[0].pitch_bends)
        self.assertFalse(source.pitch_bends)
        self.assertEqual(result[0].notes, source.notes)
        self.assertEqual(result[1:], protected)
