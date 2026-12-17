"""验证静默原音的保存、筛选与参考谱错轨诊断。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import numpy as np

from core.m2i.cli import run_cli
from core.m2i.parts import compare_parts, resolve_staves
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.held import HeldReview
from core.midi.review import pack_review
from core.midi.schema import CanonicalNote, CanonicalTrack
from core.midi_editor_service import load_midi_document, save_midi_document


def horn(*notes):
    return CanonicalTrack("圆号", 60, role="wind", notes=list(notes))


class HeldTest(unittest.TestCase):
    def setUp(self):
        self.note = CanonicalNote(60, 60, 60.7, 85)
        self.tr = horn(self.note, CanonicalNote(64, 61, 63, 75))
        self.hold = HeldReview([self.tr])
        self.maps = {
            k: np.zeros((500, 88)) for k in ("frame", "frame2", "onset", "onset2")
        }

    def observe(self, role):
        self.hold.observer(role)(self.maps, 0.02, 52.0, 60.0, 62.0, 63.0)

    def test_both_sources_and_sustain_required(self):
        self.observe("mix")
        self.assertFalse(self.hold.apply([self.tr])[1])
        self.maps["frame2"][429:434, 39] = 1
        self.observe("wind")
        self.assertFalse(self.hold.apply([self.tr])[1])
        self.maps["frame2"].fill(0)
        self.observe("wind")
        tracks, held = self.hold.apply([self.tr])
        self.assertEqual((len(tracks[0].notes), len(held)), (1, 1))
        self.assertEqual(len(self.tr.notes), 2)
        self.assertFalse(self.hold.apply([horn(self.note)])[1])
        self.assertFalse(self.hold.apply([self.tr, self.tr])[1])
        overlapping = horn(*self.tr.notes, CanonicalNote(60, 60.6, 61.2))
        self.assertFalse(self.hold.apply([overlapping])[1])
        self.tr.pitch_bends = [(60, 40)]
        self.assertFalse(self.hold.apply([self.tr])[1])

    def test_upper_double_needs_surviving_voice_and_weak_stem(self):
        self.maps["frame"][:, 39] = 0.8
        self.observe("mix")
        self.observe("wind")
        other = CanonicalTrack("弦", 48, notes=[self.note])
        self.hold.observe_double(self.tr, self.note)
        self.assertFalse(self.hold.apply([self.tr, other])[1])
        self.maps["frame"].fill(0)
        self.observe("wind")
        self.assertFalse(self.hold.apply([self.tr])[1])
        other.default_muted = True
        self.assertFalse(self.hold.apply([self.tr, other])[1])
        other.default_muted = False
        tracks, held = self.hold.apply([self.tr, other])
        self.assertEqual(held[0]["reason"], "upper_double")
        self.assertEqual(self.hold.apply([other, self.tr])[1], held)
        self.assertEqual(tracks[1], other)
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "加倍.mid"
            export_canonical_tracks_to_midi(tracks, file, review={"held": held})
            self.assertEqual(read_midi_score(file)[2]["held"], held)
            result = run_cli(["review", "--file", str(file), "--kind", "held"])
            self.assertIn("疑似高音加倍", result.text)
        self.maps["frame"][:, 39] = np.nan
        self.observe("mix")
        self.assertFalse(self.hold.apply([self.tr, other])[1])

    def test_silent_round_trip_and_cli(self):
        self.observe("mix")
        self.observe("wind")
        tracks, held = self.hold.apply([self.tr])
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "演练.mid"
            saved = Path(tmp) / "重存.mid"
            candidate = dict(held[0], octave=False)
            export_canonical_tracks_to_midi(
                tracks, source, review={"held": held, "notes": [candidate]}
            )
            self.assertEqual(
                run_cli(["review", "--file", str(source)]).data["total"], 0
            )
            document = load_midi_document(source)
            self.assertNotEqual(
                document["edit_version"], load_midi_document(source)["edit_version"]
            )
            save_midi_document(document, saved)
            self.assertEqual(read_midi_score(saved)[2]["held"], held)
            self.assertEqual(
                [
                    m.note
                    for m in mido.MidiFile(saved)
                    if m.type == "note_on" and m.velocity
                ],
                [64],
            )
            command = [
                "review",
                "--file",
                str(saved),
                "--kind",
                "held",
                "--track",
                "圆号",
                "--json",
            ]
            r = run_cli(command)
            self.assertTrue(r.ok, r.error)
            row = r.data["rows"][0]
            self.assertEqual(
                (row["id"], row["track"], row["velocity"], row["program"]),
                ("h1", 0, 85, 60),
            )
            self.assertFalse(row["conflict"])
            self.assertFalse(run_cli(command + ["--restore", "h1"]).ok)
            self.assertFalse(run_cli(command + ["--preview"]).ok)
            self.assertFalse(list(pack_review({"held": [dict(held[0], mix=2)]})))

    def test_long_note_gap_and_missing_doubling(self):
        ref = [
            horn(CanonicalNote(60, 0, 2)),
            CanonicalTrack("长笛", 73, notes=[CanonicalNote(60, 0.5, 0.7)]),
        ]
        actual = [
            horn(CanonicalNote(60, 0, 0.5), CanonicalNote(60, 1, 2)),
            CanonicalTrack("长笛", 73, notes=[CanonicalNote(60, 0.5, 0.8)]),
        ]
        report = compare_parts(ref, actual, program=60)
        row = report["summary"][0]
        self.assertEqual(
            (row["matched"], row["other_only"], row["shared"], row["missing"]),
            (30, 6, 4, 4),
        )
        self.assertEqual(
            report["long_notes"][0]["gaps"],
            [{"start": 0.5, "end": 1.0, "type": "内部断裂", "other_programs": [73]}],
        )

    def test_staves_are_opt_in_and_unambiguous(self):
        piano = CanonicalTrack("合奏", 0, notes=[self.note])
        strings = CanonicalTrack("合奏", 48, notes=[self.note])
        tracks, changes = resolve_staves([piano, strings])
        self.assertEqual((tracks[0].program, piano.program), (48, 0))
        self.assertEqual(changes, [{"part": 0, "name": "合奏", "program": 48}])
        self.assertFalse(
            resolve_staves([piano, strings, CanonicalTrack("合奏", 40)])[1]
        )
        self.assertEqual(len(compare_parts([piano, strings], [])["summary"]), 2)

    def test_jump_excludes_unison(self):
        a, b, c = [CanonicalNote(p, i, i + 1) for i, p in enumerate([60, 62, 64])]
        flute = CanonicalTrack("长笛", 73, notes=[b])
        actual = [horn(a, c), flute]
        result = compare_parts([horn(a, b, c)], actual)
        self.assertEqual(result["possible_jumps"][0]["other_program"], 73)
        self.assertFalse(
            compare_parts([horn(a, b, c), flute], actual)["possible_jumps"]
        )
