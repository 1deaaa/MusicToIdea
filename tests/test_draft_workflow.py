"""验证从编辑器到智能体的乐句往返，以及选区和文件的隔离。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.m2i.cli import run_cli
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid
from core.midi_editor_service import MidiEditorHttpServer, MidiEditorSessionState, load_midi_document, save_midi_document


class DraftWorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "练习.mid"
        self.tracks = [
            CanonicalTrack("低音", 33, notes=[
                CanonicalNote(40, 0.05, 0.31), CanonicalNote(45, 0.5, 0.85),
            ]),
            CanonicalTrack("鼓", 0, True, notes=[
                CanonicalNote(36, 0, 0.09), CanonicalNote(42, 0.04, 0.08),
            ]),
        ]
        export_canonical_tracks_to_midi(self.tracks, self.path, tempo_grid=MasterTempoGrid())
        self.state = MidiEditorSessionState(self.root / "models", self.root)
        self.boot = self.state.open_midi(self.path)
        server = MidiEditorHttpServer(self.state)
        server.start()
        self.addCleanup(server.stop)
        self.ids = [str(n["id"]) for n in self.boot["document"]["tracks"][0]["notes"]]
        self.row = dict(
            preview_id="idea", version="v3", name="回声", program=73, is_drum=False,
            absolute=False, edited=True, origin=0, notes=[
                dict(pitch=72, velocity=91, start=0, end=0.4),
                dict(pitch=74, velocity=68, start=0.5, end=0.9),
            ],
        )
        self.state.update_ui_context(dict(
            drafts=[self.row], selected_note_ids=self.ids,
            previews=[dict(id="idea", active=True, picked=1, count=2)],
        ))

    def cli(self, *argv, ok=True):
        result = run_cli(argv, repo_root=self.root)
        self.assertEqual(ok, result.ok, result.error)
        return result.data

    def test_read_only_draft_lint_uses_actual_version(self):
        self.row["notes"][1]["end"] = .515
        self.state.update_ui_context(dict(drafts=[self.row]))
        data = self.cli("draft", "idea", "--view", "v3", "--lint", "--limit", "1")
        self.assertEqual((data["lint_scope"], data["view"]), ("standalone", "v3"))
        self.assertEqual(data["lint"]["issues"][0]["track"], self.row["name"])
        self.cli("draft", "idea", "--view", "old", "--lint", ok=False)
        self.assertFalse(self.state.poll_ui_events()["events"])

    def test_short_repeated_attacks_survive_preview_save_reopen(self):
        item = dict(name="连击", notes=[dict(pitch=60, start=t, end=t+.01) for t in (0, .011, 4)])
        self.cli("propose-track", "--preview", "--notes-json", json.dumps(item))
        msg = self.state.poll_ui_events()["events"][-1]["params"]
        doc = self.boot["document"]
        doc["tracks"][0]["notes"] = msg["notes"]
        out = self.root / "连击.mid"
        save_midi_document(doc, out)
        notes = load_midi_document(out)["tracks"][0]["notes"]
        self.assertEqual(len(notes), 3)
        for n in notes:
            self.assertAlmostEqual(n["end"]-n["start"], .01, delta=.0011)

    def test_patch_preview_only_runs_requested_checks(self):
        op = json.dumps([dict(op="set_program", track=0, program=34)])
        args = ["patch", "--patch", op, "--preview-score"]
        with patch("core.m2i.commands.patch.reference_audio", return_value=None) as audio:
            with patch("core.m2i.commands.patch.lint_midi_project") as lint:
                result = self.cli(*args)
                self.assertEqual(result["audit_status"], "skipped")
                self.assertIsNone(result["lint_warnings_before"])
                lint.assert_not_called()
                audio.assert_not_called()
            checked = self.cli(*args, "--lint")
            self.assertIsInstance(checked["lint_warnings_after"], int)
            self.assertEqual(checked["lint_after"]["warnings"], checked["lint_warnings_after"])
            audio.assert_not_called()
            missing = self.cli(*args, "--audit")
            self.assertEqual(missing["audit_status"], "unavailable")
            self.assertIsNone(missing["lint_warnings_after"])
            audio.assert_called_once()
            self.cli(*args, "--audit", "--no-audit", ok=False)
        events = self.state.poll_ui_events()["events"]
        self.assertEqual(len(events), 3)
        self.assertTrue(all(e["params"]["tracks"] == events[0]["params"]["tracks"] for e in events))

    def test_explicit_audio_runs_comparison_independently(self):
        import numpy as np
        import soundfile as sf

        ref = self.root / "对照.wav"
        sf.write(ref, .2*np.sin(2*np.pi*110*np.arange(44100)/22050), 22050)
        op = json.dumps([dict(op="set_program", track=0, program=34)])
        args = ["patch", "--patch", op, "--dry-run", "--audio", str(ref), "--verify-bars", "1"]
        report = self.cli(*args)
        self.assertEqual(report["audit_status"], "completed")
        self.assertEqual(report["audit_delta"]["audio_name"], ref.name)
        self.assertIsNone(report["lint_warnings_after"])
        self.cli(*args, "--no-audit", ok=False)
        self.assertFalse(self.state.poll_ui_events()["events"])

    def test_expression_in_preview_and_export(self):
        item = self.cli("schema", "propose-track")["variants"][0]
        self.cli("propose-track", "--preview", "--notes-json", json.dumps(item))
        msg = self.state.poll_ui_events()["events"][-1]["params"]
        self.assertEqual(msg["pitch_bends"][-2:], [[0.45, 4096], [1, 0]])
        self.assertEqual(msg["control_changes"][-1]["value"], 110)
        self.state.update_ui_context(dict(drafts=[dict(
            self.row, notes=msg["notes"], pitch_bends=msg["pitch_bends"],
            control_changes=msg["control_changes"])]))
        out = self.root / "弯音.mid"
        self.cli("draft", "idea", "--out", str(out))
        track = read_midi_score(out)[0][0]
        self.assertEqual([v for t,v in track.pitch_bends][-2:], [4096, 0])
        self.assertEqual(track.control_changes[-1].value, 110)
        self.cli("draft", "idea", "--view", "v3", "--patch",
                 json.dumps([dict(op="scale_velocity", factor=0.8)]))
        self.assertEqual(self.state.poll_ui_events()["events"][-1]["params"]["pitch_bends"], msg["pitch_bends"])
        op = [dict(op="glide", track=0, start=0.1, end=0.2, semitones=-1)]
        self.cli("patch", "--patch", json.dumps(op), "--preview", "--no-audit")
        self.assertEqual(self.state.poll_ui_events()["events"][-1]["params"]["pitch_bends"][-2][1], -4096)
        bad = dict(item, pitch_bends=[[0, 8192]])
        self.cli("propose-track", "--notes-json", json.dumps(bad), "--preview", ok=False)

    def test_resume_and_versioned_fork(self):
        page = self.cli("draft", "--limit", "1")
        self.assertEqual((page["id"], page["view"], page["picked"]), ("idea", "v3", "n2"))
        self.assertEqual(self.cli("draft", "--offset", str(page["next_offset"]))["rows"][0][-1], 68)
        ctx = self.cli("context")
        self.assertNotIn("notes", ctx["previews"][0])
        self.assertEqual(ctx["tracks"][1]["drum_parts"]["kick"], 1)
        self.assertEqual(ctx["tracks"][1]["onset_bars"], [1, 1])
        edits = json.dumps([dict(op="edit_notes", edits=[dict(key="n2", set=dict(pitch="E5"))])])
        for args in ([], ["--view", "old"]):
            self.cli("draft", "idea", "--patch", edits, *args, ok=False)
        self.assertFalse(self.state.poll_ui_events()["events"])
        child = self.cli("draft", "idea", "--patch", edits, "--view", "v3")
        msg = self.state.poll_ui_events()["events"][0]["params"]
        self.assertEqual(child["preview_id"], msg["preview_id"])
        self.assertEqual(msg["parent_version"], "v3")
        self.assertEqual(msg["notes"][1]["pitch"], 76)
        self.assertEqual(self.cli("draft")["rows"][1][4], 74)
        self.assertTrue(msg["preview"])
        out = self.root / "草稿.mid"
        self.cli("draft", "--out", str(out))
        self.assertEqual(read_midi_score(out)[0][0].notes[1].velocity, 68)
        self.cli("draft", "--out", str(out), ok=False)

    def test_comping_retains_originals_and_checks_both_views(self):
        alt = dict(self.row, preview_id="alt", version="v4",
                   notes=[dict(pitch=67, start=2, end=2.5, velocity=89)])
        self.state.update_ui_context(dict(drafts=[self.row, alt]))
        cmd = ["draft", "idea", "--view", "v3", "--take", "alt", "--bars", "2", "--take-view"]
        self.cli(*cmd, "old", ok=False)
        self.cli(*cmd, "v4")
        msg = self.state.poll_ui_events()["events"][0]["params"]
        self.assertEqual(msg["notes"], self.row["notes"] + alt["notes"])
        self.assertEqual(msg["take_version"], "v4")
        self.assertEqual(self.cli("draft", "idea")["count"], 2)
        self.assertEqual(self.cli("draft", "alt")["count"], 1)
        alt["notes"][0]["start"] = 1.9
        self.state.update_ui_context(dict(drafts=[self.row, alt]))
        self.cli(*cmd, "v4", ok=False)
        self.assertEqual(len(self.state.poll_ui_events()["events"]), 1)

    def test_path_and_session_isolation(self):
        other = self.root / "另一首.mid"
        other.write_bytes(self.path.read_bytes())
        self.assertEqual(self.state.open_midi(other)["drafts"], [])
        with self.assertRaises(ValueError):
            self.state.update_ui_context(dict(score_id=self.boot["score_id"], drafts=[self.row]))
        self.cli("draft", "idea", ok=False)
        second = MidiEditorSessionState(self.root / "models", self.root)
        self.assertEqual(second.open_midi(self.path)["drafts"], [self.row])
        with self.assertRaises(ValueError):
            second.update_ui_context(dict(drafts=[dict(self.row, reference=True)]))
        second.update_ui_context(dict(drafts=[]))
        self.assertEqual(second.open_midi(self.path)["drafts"], [])

    def test_preview_scope_and_absolute_time(self):
        op = dict(op="match_groove", track=0, selection=True, reference_track=1,
                  reference_drum="kick", strength=1)
        args = ["patch", "--patch", json.dumps([op]), "--preview", "--no-audit"]
        self.cli(*args, "--apply-live", ok=False)
        result = self.cli(*args)
        self.assertEqual(len(result["note_delta"]), 1)
        msg = self.state.poll_ui_events()["events"][0]["params"]
        self.assertEqual(msg["preview_id"], result["preview_id"])
        self.assertTrue(msg["absolute"])
        self.assertEqual(len(msg["notes"]), 2)
        self.assertAlmostEqual(msg["notes"][0]["start"], 0)
        self.assertAlmostEqual(msg["notes"][1]["start"], 0.5)
        self.assertGreater(self.boot["document"]["tracks"][0]["notes"][0]["start"], 0)
        self.state.update_ui_context(dict(selected_note_ids=self.ids[:1]))
        bad = [dict(op="scale_velocity", track=0, factor=0.7)]
        self.cli("patch", "--patch", json.dumps(bad), "--preview", "--no-audit", ok=False)
        self.assertEqual(len(self.state.poll_ui_events()["events"]), 1)
