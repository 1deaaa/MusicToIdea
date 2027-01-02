"""在离线谱和模拟会话上核对批量学习、钢琴缩编及分析边界。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.m2i.cli import run_cli
from core.m2i.document import LoadedScore
from core.m2i.metrics import lint_midi_project
from core.m2i.piano import reduce_piano
from core.m2i.composition import assemble
from core.m2i.phrases import proposal_lint_target
from core.m2i.study import study
from core.m2i.theory import estimate_key
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid


def stress_tracks():
    """用重复和移调的测试脉冲检查 32 小节的轨道映射、低频碰撞和减法。"""
    tracks = [CanonicalTrack(name, program, is_drum=i == 3)
              for i, (name, program) in enumerate(zip(["主唱", "贝斯", "和弦", "鼓", "副旋律"],
                                                      [53, 34, 48, 0, 73]))]
    for bar in range(32):
        start = bar*2
        offset = 2 if 8 <= bar < 12 else 0
        for i, keys in enumerate([[72+offset], [36], [37, 52, 55, 60, 62, 72], [38], [76]]):
            for key in keys:
                tracks[i].notes.append(CanonicalNote(key, start, start+1.5, 80+bar%5))
    return tracks


class AgentArrangementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"input.mid"
        self.grid = MasterTempoGrid()
        self.tracks = stress_tracks()
        export_canonical_tracks_to_midi(self.tracks, self.path, tempo_grid=self.grid)

    def command(self, *args):
        return run_cli([*args, "--file", str(self.path), "--json"])

    def test_brief_index_matches_full_contract(self):
        brief = run_cli(["schema", "--brief"]).data
        full = run_cli(["schema"]).data
        for key in ("commands", "operations"):
            self.assertEqual(brief[key], list(full[key]))
        self.assertNotIn("examples", brief)
        for name in ("study", "compose", "piano"):
            self.assertIn("例", run_cli(["schema", name]).data["help"])

    def test_piano_round_trip(self):
        original = self.path.read_bytes()
        target = self.path.with_name("piano.mid")
        args = ("piano", "--melody", "0", "--bass", "1", "--harmony", "2",
                "--sparse", "1-12,29-32", "--full", "13-28", "--out", str(target))
        result = self.command(*args)
        self.assertTrue(result.ok, result.error)
        self.assertTrue(result.data["before"]["counts"])
        self.assertFalse(result.data["after"]["counts"])
        parts, _, _ = read_midi_score(target)
        self.assertEqual([t.program for t in parts], [0, 0, 0])
        for source, out in zip(self.tracks[:2], parts[:2]):
            self.assertEqual(source.notes, out.notes)
        self.assertEqual(len(parts[2].notes), 48)
        self.assertTrue(all(24 <= n.start < 56 for n in parts[2].notes))
        self.assertFalse(self.command(*args).ok)
        self.assertEqual(self.path.read_bytes(), original)

    def test_piano_rejects_ambiguous_targets(self):
        for args in [("--bass", "0"), ("--harmony", "2,8"), ("--harmony", "3"),
                     ("--sparse", "2-4", "--full", "3"), ("--out", str(self.path)), ("--preview",)]:
            with self.subTest(args=args):
                self.assertFalse(self.command("piano", "--melody", "0", *args).ok)

    def test_live_piano_is_preview_only(self):
        live = Mock()
        score = LoadedScore("live", None, "练习", self.tracks, self.grid, live_client=live,
                            document_version="v1", score_id="s1")
        with patch("core.m2i.commands.piano.load_score", return_value=score):
            res = run_cli(["piano", "--melody", "0", "--bass", "1", "--preview"])
        self.assertTrue(res.ok, res.error)
        action, payload = live.send_ui_command.call_args.args
        self.assertEqual(action, "preview_score")
        self.assertEqual(payload["document_version"], "v1")
        self.assertEqual(payload["score_id"], "s1")
        self.assertTrue(all(t["source_index"] is None for t in payload["tracks"]))
        self.assertEqual(self.tracks, stress_tracks())

    def test_inner_voice_yields_to_next_melody(self):
        lead = CanonicalTrack("旋律", notes=[CanonicalNote(74, 0, 1), CanonicalNote(60, 1, 2)])
        pad = CanonicalTrack("内声", notes=[CanonicalNote(60, 0, 2)])
        parts, report = reduce_piano(lead, None, [pad], self.grid, sparse=set(), full=set())
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[-1].notes[0].end, 1)
        self.assertEqual(pad.notes[0].end, 2)
        self.assertEqual(report["shortened"], 1)

    def test_study_repetition_and_carry(self):
        res = self.command("study", "--size", "4", "--track", "0", "--bars", "1-13")
        self.assertTrue(res.ok, res.error)
        rows = res.data["blocks"]
        self.assertEqual(rows[1]["parts"][0]["repeat"]["semitones"], 0)
        self.assertEqual(rows[2]["parts"][0]["repeat"], dict(first=1, semitones=2))
        self.assertNotIn("repeat", rows[-1]["parts"][0])
        self.assertFalse(self.command("study", "--size", "0").ok)
        self.assertFalse(self.command("study", "--track", "0,99").ok)
        brief = self.command("study", "--size", "1", "--track", "0", "--brief")
        self.assertNotIn("blocks", brief.data)
        self.assertEqual(brief.data["patterns"][0][0]["consecutive"], 32)
        track = CanonicalTrack("踏板", notes=[CanonicalNote(60, 0, 1.5)],
                               control_changes=[CanonicalCC(64, 127, 0), CanonicalCC(64, 0, 2.5)])
        block = study({2: track}, self.grid, 2, 2, 1)["blocks"][0]
        self.assertFalse(block["parts"])
        self.assertEqual(block["carry"], [dict(track=2, pitch=60, remaining_seconds=.5, pedal=True)])

    def test_study_overlaps_clip_pedal_and_ignore_percussion(self):
        notes = [CanonicalNote(61, 2, 2.75)]
        tracks = {0: CanonicalTrack("踏板", notes=[CanonicalNote(48, 0, 1.8)],
                                    control_changes=[CanonicalCC(64, 127, 0), CanonicalCC(64, 0, 2.5)]),
                  2: CanonicalTrack("上声", notes=notes),
                  3: CanonicalTrack("鼓", is_drum=True, notes=notes)}
        result = study(tracks, self.grid, 2, 2, 1, intervals={1})["overlaps"]
        self.assertEqual(result["counts"], {1: 1})
        self.assertEqual(result["longest"][0]["semitones"], 13)
        self.assertEqual(result["longest"][0]["seconds"], .5)
        self.assertFalse(self.command("study", "--intervals", "12").ok)

    def test_low_clash_belongs_to_second_attack(self):
        tracks = [CanonicalTrack("a", notes=[CanonicalNote(36, 1.5, 2.5)]),
                  CanonicalTrack("b", notes=[CanonicalNote(37, 2, 2.6)])]
        for bar, expected in [(1, False), (2, True), (3, False)]:
            report = lint_midi_project(tracks, self.grid, bar_start=bar, bar_end=bar)
            self.assertEqual("low_end_masking_clash" in [i["code"] for i in report["issues"]], expected)

    def test_no_fake_reference(self):
        missing = str(self.path.with_suffix(".wav"))
        self.assertFalse(self.command("audit", "--audio", missing).ok)
        self.assertEqual(self.command("audit", "--no-audio").data["audio_source"], "disabled")
        target = self.path.with_name("bad.mid")
        spec = json.dumps([dict(op="set_program", track=0, program=0)])
        self.assertFalse(self.command("patch", "--patch", spec, "--audio", missing, "--out", str(target)).ok)
        self.assertFalse(target.exists())
        self.assertFalse(estimate_key([self.tracks[3]]).top_candidates)

    def test_selection_replacement_excludes_old_note_and_shifts_candidate(self):
        old = CanonicalTrack("原轨", notes=[CanonicalNote(36, 1, 2)])
        draft = CanonicalTrack("候选", notes=[CanonicalNote(37, 0, 1)])
        score = LoadedScore("live", None, "练习", [old], self.grid, live_client=Mock(),
                            note_id_map={(0, 0): "1"}, ui_context=dict(active_track_index=0, selected_note_ids=["1"]))
        scope, tracks = proposal_lint_target(score, draft, True)
        self.assertEqual(scope, "replace_selection")
        self.assertEqual(tracks[0].notes, [CanonicalNote(37, 1, 2)])
        self.assertEqual(old.notes[0].pitch, 36)
        self.assertEqual(draft.notes[0].start, 0)
        self.assertEqual(proposal_lint_target(score, draft, False)[0], "overlay")
        draft.control_changes.append(CanonicalCC(64, 127, 0))
        self.assertEqual(proposal_lint_target(score, draft, True)[0], "standalone")

    def test_independent_rhythm_and_intervals(self):
        notes = [CanonicalNote(p, b*2+t, b*2+t+.15) for b, keys in enumerate(
            [(60, 62, 67), (60, 61, 67), (65, 67, 72)])
            for t, p in zip((0, .5, 1.5 if b == 2 else 1), keys)]
        rows = study({0: CanonicalTrack("旋律", notes=notes)}, self.grid, 1, 3, 1)["blocks"]
        self.assertEqual(rows[1]["parts"][0]["rhythm_from"], 1)
        self.assertNotIn("repeat", rows[1]["parts"][0])
        self.assertEqual(rows[2]["parts"][0]["intervals_from"], 1)
        self.assertNotIn("rhythm_from", rows[2]["parts"][0])

    def test_compose_rebuilds_only_supplied_parts(self):
        first = dict(tracks=[dict(name="lead", notes=[[1, 1, "C4", 1, 85]]),
                             dict(name="bass", notes=[[1, 1, 62, 2]])])
        second = dict(tracks=[dict(name="lead", notes=[[9, 1, 62, .5]])])
        output = self.path.with_name("new.mid")
        args = ["compose", "--part", json.dumps(first), "--part", json.dumps(second)]
        result = self.command(*args, "--out", str(output))
        self.assertTrue(result.ok, result.error)
        self.assertFalse(result.data["lint"]["warnings"])
        tracks, _, _ = read_midi_score(output)
        self.assertEqual([len(t.notes) for t in tracks], [2, 1])
        self.assertEqual(tracks[0].notes[1].start, 16)
        self.assertTrue(run_cli([*args, "--bpm", "92"]).ok)
        self.assertFalse(self.command(*args, "--bpm", "92").ok)
        self.assertFalse(run_cli([*args, "--bpm", "0"]).ok)
        with self.assertRaisesRegex(ValueError, "同键重叠"):
            assemble([first, first], self.grid)
        with self.assertRaisesRegex(ValueError, "第 1 音"):
            assemble([dict(tracks=[dict(name="a", notes=[[2, 5, 60, 1]])])], self.grid)
        second["tracks"][0]["program"] = 33
        with self.assertRaisesRegex(ValueError, "冲突"):
            assemble([first, second], self.grid)
