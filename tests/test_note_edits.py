"""验证逐音精修的离线往返、原值保护与实时标识。"""

import json
import tempfile
import unittest

import mido
from pathlib import Path
from unittest.mock import Mock

from core.m2i.commands.patch import _send_live_patch

from core.m2i.cli import run_cli
from core.m2i.document import _doc_json_to_canonical
from core.m2i.note_edits import edit_key
from core.m2i.patcher import apply_score_patch
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_to_canonical_tracks
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid


class NoteEditTests(unittest.TestCase):
    def test_instrument_change_only_sends_target_track(self):
        tracks = [CanonicalTrack("鼓", is_drum=True), CanonicalTrack("主旋律", program=52)]
        op = dict(op="set_program", track=1, program=71)
        result = apply_score_patch(tracks, MasterTempoGrid(), [op])
        client = Mock()
        self.assertTrue(_send_live_patch(client, result, "v1", tracks))
        client.send_ui_command.assert_called_once_with(
            "set_program", {"changes": [{"track": 1, "program": 71}], "document_version": "v1"}
        )
        self.assertEqual(tracks[1].program, 52)
        for invalid in [dict(track=0), dict(program=128), dict(program=-1), dict(program=True)]:
            with self.assertRaises(ValueError):
                apply_score_patch(tracks, MasterTempoGrid(), [op | invalid])

    def test_inspect_to_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "a.mid", Path(tmp) / "b.mid"
            tr = CanonicalTrack("Keys", notes=[CanonicalNote(60, i, i + .3) for i in (0., .5)])
            export_canonical_tracks_to_midi([tr], src)
            notes = run_cli(["inspect", "--file", str(src), "--include-artifacts"]).data["notes"]
            patch = [{"op": "edit_notes", "edits": [{"key": notes[1]["key"], "set": {"pitch": 62}}]}]
            args = ["patch", "--file", str(src), "--patch", json.dumps(patch), "--no-audit", "--out"]
            self.assertFalse(run_cli(args + [str(src)]).ok)
            self.assertTrue(run_cli(args + [str(dest), "--dry-run"]).ok)
            self.assertFalse(dest.exists())
            result = run_cli(args + [str(dest)])
            self.assertTrue(result.ok, result.error)
            self.assertEqual(len(result.data["note_delta"]), 1)
            self.assertEqual([n.pitch for n in read_midi_to_canonical_tracks(dest)[0].notes], [60, 62])
            self.assertFalse(run_cli(["patch", "--file", str(dest), "--patch", json.dumps(patch),
                                      "--dry-run", "--no-audit"]).ok)

    def test_live_ids_and_atomic_failure(self):
        tracks, grid, ids = _doc_json_to_canonical({"tracks": [{"name": "X", "notes": [
            {"id": 99, "pitch": 0, "velocity": 83, "start": 0, "end": 1}]}]})
        key = edit_key(0, tracks[0], "99", 0, 0, 1, 83)
        edit = {"key": key, "delete": True}

        def run(edits):
            return apply_score_patch(tracks, grid, [{"op": "edit_notes", "edits": edits}], note_id_map=ids)

        for bad in [[edit, edit], [edit, {"key": "旧键", "delete": True}],
                    [{"key": key, "set": {"start": 2}}], [{"key": key, "set": {"velocity": 128}}]]:
            with self.assertRaises(ValueError):
                run(bad)
        self.assertEqual(tracks[0].notes[0].pitch, 0)
        result = run([edit])
        self.assertEqual(result.note_delta[0]["id"], "99")
        self.assertEqual(result.notes_after, 0)

    def test_preserve_event_timeline_across_tempo_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "original.mid", Path(tmp) / "result.mid"
            file = mido.MidiFile(ticks_per_beat=960)
            clock = file.add_track()
            clock.append(mido.MetaMessage("set_tempo", tempo=500000))
            clock.append(mido.MetaMessage("set_tempo", tempo=710000, time=960))
            lead = file.add_track("Lead")
            lead.append(mido.Message("program_change", program=65))
            lead.append(mido.Message("note_on", note=60, velocity=70, time=480))
            lead.append(mido.Message("pitchwheel", pitch=210, time=90))
            lead.append(mido.Message("control_change", control=64, value=127, time=50))
            lead.append(mido.MetaMessage("marker", text="cue", time=120))
            lead.append(mido.Message("note_off", note=60, velocity=23, time=600))
            lead.append(mido.Message("note_on", note=63, time=10))
            lead.append(mido.Message("note_off", note=63, time=320))
            file.save(src)
            notes = run_cli(["inspect", "--file", str(src), "--include-artifacts"]).data["notes"]
            edit = {"key": notes[0]["key"], "set": {"pitch": 62, "start": 0.125}}
            patch = [{"op": "edit_notes", "edits": [edit]}]
            args = ["patch", "--file", str(src), "--no-audit", "--out", str(dest), "--patch"]
            result = run_cli(args + [json.dumps(patch)])
            self.assertTrue(result.ok, result.error)
            saved = mido.MidiFile(dest)
            self.assertEqual(saved.ticks_per_beat, 960)
            self.assertEqual(saved.tracks[0], mido.MidiFile(src).tracks[0])
            # 起音前移 240 tick，后续弯音、踏板、标记及释放力度不变。
            expected = mido.MidiFile(src).tracks[1]
            expected[2].time -= 240
            expected[3].time += 240
            expected[2].note = expected[6].note = 62
            self.assertEqual(saved.tracks[1], expected)
            edit["set"] = {"pitch": 63, "end": .95}
            self.assertFalse(run_cli(args + [json.dumps(patch), "--dry-run"]).ok)
