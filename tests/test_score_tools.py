"""跨轨与时间轴操作约束。"""
import unittest
from core.m2i.patcher import apply_score_patch
from core.midi.schema import CanonicalCC, CanonicalTrack, CanonicalNote, MasterTempoGrid
from core.m2i.theory import bar_beat_to_time


def voice(name, *starts):
    return CanonicalTrack(name, 40, notes=[CanonicalNote(60, s, s+.21) for s in starts])


class ScoreToolsTests(unittest.TestCase):
    def setUp(self):
        self.grid = MasterTempoGrid()
        self.a = voice("主", .1, 2.13)
        self.b = voice("副", .5, 1.)
        self.b.control_changes = [CanonicalCC(64, 127, .2)]
        self.b.pitch_bends = [(.3, 23)]

    def apply(self, *ops):
        return apply_score_patch([self.a, self.b], self.grid, ops)

    def test_shift_and_anchor(self):
        result = self.apply(dict(op="shift_score", milliseconds=150))
        self.assertEqual(result.tracks[0].notes[0].start, .25)
        self.assertAlmostEqual(result.tracks[1].control_changes[0].time, .35)
        self.assertAlmostEqual(result.tracks[1].pitch_bends[0][0], .45)
        self.assertEqual(self.b.control_changes[0].time, .2)
        with self.assertRaises(ValueError):
            self.apply(dict(op="shift_score", milliseconds=-101))
        mapped = self.apply(dict(op="align_grid", anchors=[[2, 2.1], [4, 6.6]]))
        self.assertAlmostEqual(bar_beat_to_time(4, 1, mapped.grid), 6.6)
        self.assertEqual(mapped.tracks[0].notes, self.a.notes)

    def test_local_edits_do_not_clean_other_attacks(self):
        self.a.notes = [CanonicalNote(60, 0, .01), CanonicalNote(60, .011, .05),
                        CanonicalNote(61, .5, 1), CanonicalNote(61, 1, 1.2)]
        for op in [dict(op="add_notes", track=0, notes=[[3, 1, 72, 1]]),
                   dict(op="copy_phrase", track=0, bars="1", destination=3, to_track=0)]:
            result = self.apply(op).tracks[0]
            self.assertEqual(result.notes[:4], self.a.notes)
            self.assertEqual(result.notes[4].start, 4)

    def test_nearby_hits_are_not_duplicates(self):
        self.a.notes = [CanonicalNote(60, .03, .045), CanonicalNote(60, .05, .065)]
        self.b.notes = [CanonicalNote(60, 0, .02)]
        for kind in ("move_notes", "merge_tracks"):
            op = dict(op=kind, from_track=0, to_track=1)
            result = self.apply(op)
            self.assertEqual(result.tracks[-1].notes, self.b.notes + self.a.notes)
            self.assertEqual(result.op_results[0].metrics["deduplicated"], 0)
            self.assertEqual(self.apply(dict(op, dedup_tol_sec=.04)).tracks[-1].notes,
                             self.b.notes + self.a.notes[1:])
            with self.assertRaises(ValueError):
                self.apply(dict(op, dedup_tol_sec=-1))

    def test_lint_distinguishes_doubling_and_pedal_evidence(self):
        from core.m2i.metrics import lint_midi_project
        parts = [voice("甲", *range(25)), voice("乙", *range(22)), voice("丙", *range(20))]
        parts[0].control_changes = [CanonicalCC(64, 127, 0), CanonicalCC(64, 0, 4),
                                    CanonicalCC(64, 127, 6)]
        report = lint_midi_project(parts, self.grid)
        hints = {item["code"]: item for item in report["issues"]}
        self.assertEqual(hints["cross_track_bleed_duplicates"]["severity"], "info")
        self.assertNotIn("dedup", hints["cross_track_bleed_duplicates"]["message"])
        self.assertEqual(hints["muddy_long_pedal"]["severity"], "info")
        scoped = lint_midi_project(parts, self.grid, bar_start=4, bar_end=5)
        self.assertNotIn("muddy_long_pedal", [item["code"] for item in scoped["issues"]])
        with self.assertRaises(ValueError):
            self.apply(dict(op="align_grid", anchors=[[2, 2], [3, 1]]))

    def test_region(self):
        shifted = self.apply(dict(op="shift_notes", track=0, bars="2", beats_delta=.5))
        self.assertAlmostEqual(shifted.tracks[0].notes[1].start, 2.38)
        self.assertEqual(shifted.tracks[0].notes[0].start, .1)
        quant = self.apply(dict(op="quantize_notes", track=0, subdivision=4, strength=.5))
        self.assertAlmostEqual(quant.tracks[0].notes[0].start, .1125)
        self.assertAlmostEqual(quant.tracks[0].notes[0].end, .3225)
        split = self.apply(dict(op="split_track", track=0, bars="2", name="独奏"))
        self.assertEqual([len(t.notes) for t in split.tracks], [1,2,1])
        self.assertEqual(split.sources, [0,1,None])
        merged = self.apply(dict(op="merge_tracks", from_track=0, to_track=1))
        self.assertEqual(merged.sources, [1])

    def test_bridge_and_unison(self):
        from core.m2i.relationships import scan
        lead = voice("主", 0, .8, 1.2, 1.6)
        other = voice("副", .4)
        rows = scan([lead, other], self.grid, [0, 1])
        self.assertEqual(rows[0]["returns"], 1)
        self.assertEqual(rows[0]["examples"][0]["via"], 1)
        same = scan([lead, lead], self.grid, [0, 1])[0]
        self.assertEqual(same["unison_pct"], 100)
        self.assertEqual(same["returns"], 0)

    def test_retained_source_is_independent(self):
        merge = dict(op="merge_tracks", from_track=1, to_track=0, remove_source=False)
        result = self.apply(merge, dict(op="shift_score", milliseconds=100))
        self.assertAlmostEqual(result.tracks[1].notes[0].start, .6)
        self.assertAlmostEqual(result.tracks[0].notes[1].start, .6)
        self.b.is_drum = True
        with self.assertRaises(ValueError):
            self.apply(merge)

    def test_cli_discovery_and_grid(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from core.midi.exporter import export_canonical_tracks_to_midi
        from core.m2i.cli import run_cli
        names = {r["name"] for r in run_cli(["skills"]).data["skills"]}
        self.assertTrue({"m2i-score-workbench", "m2i-grid-alignment"} <= names)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "demo.mid"
            export_canonical_tracks_to_midi([self.a, self.b], path, tempo_grid=self.grid)
            args = ["--file", str(path)]
            report = run_cli(["grid", "--track", "0", "--bars", "1", *args])
            self.assertAlmostEqual(report.data["rows"][0]["median_ms"], -25)
            self.assertEqual(run_cli(["relationships", *args]).data["pairs"], 1)
