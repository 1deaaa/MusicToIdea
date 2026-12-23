"""第二条钢琴轨的音符需要可恢复，支持同度与独立电钢琴。"""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from core.m2i.cli import run_cli
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.residual_piano import review_chords, review_piano
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack
from core.midi_editor_service import load_midi_document, save_midi_document


class ResidualChordTests(unittest.TestCase):
    def setUp(self):
        notes = [CanonicalNote(p, i * .4, i * .4 + .32, 85)
                 for i in range(4) for p in (52, 59, 64, 67)]
        self.track = CanonicalTrack("伴奏净音", program=26, role="other", notes=notes)
        self.mix = [CanonicalNote(77, i * .4, i * .4 + .1) for i in range(4)]

    def test_preserve_sustains_side_late_entries_and_unisons(self):
        piano = CanonicalTrack("钢琴", role="piano", notes=[self.track.notes[1]])
        side = [CanonicalNote(64, 0, .7), CanonicalNote(67, .22, .24)]
        result, held = review_chords([self.track, piano], self.mix, side)
        # 侧声道持续到 0.7 秒，仍在 0.8 秒起音的前 120 毫秒保护区内。
        self.assertEqual(result[0].notes, [self.track.notes[i] for i in (1, 2, 3, 6, 10)])
        self.assertEqual(len(held), 11)
        self.assertTrue(all(n["reason"] == "other_chord" for n in held))
        with TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "初稿.mid", Path(tmp) / "另存.mid"
            export_canonical_tracks_to_midi(result, first, review={"held": held})
            save_midi_document(load_midi_document(first), second)
            self.assertEqual(read_midi_score(second)[2]["held"], held)
            report = run_cli(["review", "--file", str(second), "--kind", "held"])
            self.assertIn("密集和弦", report.text)

    def test_leave_real_chords_and_unrecoverable_tracks_untouched(self):
        t = self.track
        cues = self.mix + t.notes[:1]
        for tracks, mix in [
            ([t], self.mix),
            ([t], t.notes[:1]),
            ([t], self.mix + t.notes[::4]),
            ([t, replace(t)], cues),
            ([replace(t, role="guitar")], cues),
            ([replace(t, program=48)], cues),
            ([replace(t, pitch_bends=[(0, 1)])], cues),
            ([replace(t, control_changes=[CanonicalCC(64, 127, 0)])], cues),
            ([replace(t, notes=t.notes + t.notes[:1])], cues),
        ]:
            self.assertEqual(review_chords(tracks, mix, []), (tracks, []))

    def test_identical_guitar_names_keep_a_unique_recovery_target(self):
        lead = replace(self.track, role="guitar", notes=self.track.notes[:1])
        result, held = review_chords([lead, self.track], self.mix, [])
        self.assertIs(result[0], lead)
        self.assertNotEqual(lead.name, result[1].name)
        self.assertEqual({row["source"] for row in held}, {result[1].name})
        tracks = [lead, self.track, result[1]]
        self.assertEqual(review_chords(tracks, self.mix, []), (tracks, []))


class ResidualPianoTests(unittest.TestCase):
    def test_split_does_not_change_primary_reliability(self):
        source = [self.main, self.other]
        split = [replace(self.main, notes=self.main.notes[:10]), self.other,
                 CanonicalTrack("吉他", program=26, role="guitar", notes=self.main.notes[10:])]
        _, held = review_piano(source, self.mix, [])
        self.assertTrue(held)
        self.assertEqual(review_piano(split, self.mix, [], before_fusion=source)[1], held)

    def setUp(self):
        self.main = CanonicalTrack(
            "钢琴", role="piano", notes=[CanonicalNote(60, i, i + 0.25) for i in range(24)]
        )
        self.other = CanonicalTrack(
            "伴奏钢琴", role="other", notes=[CanonicalNote(72, i, i + 0.25, 93) for i in range(24)]
        )
        self.mix = self.main.notes + [self.other.notes[0]]

    def test_preserve_unison_side_and_mix(self):
        guitar = CanonicalTrack("吉他", program=25, role="guitar", notes=[self.other.notes[2]])
        result, held = review_piano([self.main, self.other, guitar], self.mix, [self.other.notes[1]])
        self.assertEqual(result[1].notes, self.other.notes[:3])
        self.assertIs(result[0], self.main)
        self.assertEqual(len(held), 21)
        self.assertEqual(len(self.other.notes), 24)

    def test_leave_ambiguous_scores_unchanged(self):
        for other in (
            replace(self.other, program=2),
            replace(self.other, role="synth_misc"),
            replace(self.other, pitch_bends=[(0, 1)]),
            replace(self.other, control_changes=[CanonicalCC(64, 127, 0)]),
            replace(self.other, notes=self.other.notes * 2),
            replace(self.other, default_muted=True),
        ):
            self.assertFalse(review_piano([self.main, other], self.mix, [])[1])
        for tracks, mix in [
            ([self.main, self.other], self.main.notes),
            ([self.other], self.mix),
            ([self.main, self.other], self.mix[-2:]),
            ([self.main, self.other, replace(self.other, role="guitar")], self.mix),
        ]:
            self.assertFalse(review_piano(tracks, mix, [])[1])

    def test_roundtrip_and_review(self):
        result, held = review_piano([self.main, self.other], self.mix, [])
        with TemporaryDirectory() as tmp:
            first = Path(tmp) / "初稿.mid"
            second = Path(tmp) / "保存.mid"
            export_canonical_tracks_to_midi(result, first, review={"held": held})
            save_midi_document(load_midi_document(first), second)
            self.assertEqual(read_midi_score(second)[2]["held"], held)
            self.assertEqual(len(held), 23)
            self.assertIn("100 毫秒", run_cli(["review", "--file", str(second), "--kind", "held"]).text)
