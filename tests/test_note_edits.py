"""验证逐音精修的离线往返、原值保护与实时标识。"""

import json
import tempfile
import unittest
from pathlib import Path

from core.m2i.cli import run_cli
from core.m2i.document import _doc_json_to_canonical
from core.m2i.note_edits import edit_key
from core.m2i.patcher import apply_score_patch
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_to_canonical_tracks
from core.midi.schema import CanonicalNote, CanonicalTrack


class NoteEditTests(unittest.TestCase):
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
