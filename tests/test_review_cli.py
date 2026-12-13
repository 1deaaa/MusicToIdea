"""复核命令不能用候选覆盖有效音、过期编号或当前选区。"""

import unittest
from unittest.mock import Mock, patch
from core.m2i.cli import run_cli
from core.m2i.document import LoadedScore
from core.midi.schema import CanonicalNote, CanonicalTrack, MasterTempoGrid


class ReviewCommand(unittest.TestCase):
    def setUp(self):
        note = dict(pitch=60, start=0.5, end=1.0, velocity=70, octave=False)
        track = CanonicalTrack("圆号", 60, notes=[CanonicalNote(60, 0.5, 1.0, 70)])
        self.score = LoadedScore(
            "live",
            None,
            "校谱",
            [track],
            MasterTempoGrid(),
            note_id_map={(0, 0): "9"},
            ui_context={"selected_note_ids": ["9"]},
            live_client=Mock(),
            document_version="v1",
            review={
                "notes": [
                    note,
                    dict(note, pitch=72, octave=True),
                    dict(note, pitch=63),
                    dict(note, start=3, end=4),
                ],
                "changes": [
                    dict(
                        note,
                        source="圆号",
                        target=None,
                        after=70,
                        strings_db=10,
                        wind_onset=False,
                        strings_onset=True,
                        mix_onset=True,
                    )
                ],
            },
        )

    def call(self, *args):
        with patch("core.m2i.commands.review.load_score", return_value=self.score):
            return run_cli(["review", *args])

    def test_selection(self):
        result = self.call(
            "--selection", "--skip-octaves", "--preview", "--program", "48"
        )
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.data["total"], 1)
        params = self.score.live_client.send_ui_command.call_args.args[1]
        self.assertEqual(params["notes"][0]["pitch"], 63)
        self.assertEqual(params["document_version"], "v1")
        self.assertTrue(params["preview"] and params["reference"])
        self.assertEqual(params["program"], 48)
        self.score.ui_context.clear()
        self.assertFalse(self.call("--selection").ok)
        self.assertFalse(self.call("--kind", "changes", "--preview").ok)

    def test_restore_specific_held_notes(self):
        held = dict(
            source="圆号",
            program=60,
            start=0.6,
            end=1,
            pitch=64,
            velocity=54,
            stem=0.1,
            mix=0.01,
        )
        self.score.review["held"] = [
            dict(held, start=2, end=3),
            held,
            dict(held, pitch=60),
        ]
        query = ["--kind", "held", "--selection"]
        rows = self.call(*query).data["rows"]
        self.assertEqual({r["id"] for r in rows}, {"h2", "h3"})
        for ids, version in (
            ("h2", "old"),
            ("h1", "v1"),
            ("h3", "v1"),
            ("h2,h2", "v1"),
        ):
            self.assertFalse(
                self.call(*query, "--restore", ids, "--version", version).ok
            )
        self.score.live_client.send_ui_command.assert_not_called()
        self.assertTrue(self.call(*query, "--restore", "h2", "--version", "v1").ok)
        self.score.live_client.send_ui_command.assert_called_once_with(
            "restore_held", {"indices": [1], "document_version": "v1"}
        )

    def test_read_only(self):
        self.assertEqual(self.call("--bars", "2").data["total"], 1)
        self.assertEqual(
            self.call("--kind", "changes").data["rows"][0]["current"], "n1"
        )
        self.score.tracks[0].notes[0].velocity = 80
        self.assertIsNone(self.call("--kind", "changes").data["rows"][0]["current"])
        self.score.live_client.send_ui_command.assert_not_called()

    def test_move_single_note(self):
        from core.m2i.patcher import apply_score_patch
        from core.m2i.views import note_index

        self.score.tracks[0].notes.append(CanonicalNote(60, 1.1, 1.5, 65))
        self.score.tracks.append(CanonicalTrack("弦乐", 48))
        view, _ = note_index(self.score)
        op = dict(op="move_notes", from_track=0, to_track=1, view=view, keys=["n1"])

        def run(change):
            return apply_score_patch(
                self.score.tracks,
                self.score.tempo_grid,
                [change],
                note_id_map=self.score.note_id_map,
            )

        res = run(op)
        self.assertEqual(res.moves, [dict(source=0, target=1, id="9")])
        self.assertEqual(res.tracks[0].notes[0].velocity, 65)
        self.assertEqual(len(self.score.tracks[0].notes), 2)
        for bad in [
            dict(op, keys=[]),
            dict(op, keys=["n1", "n1"]),
            dict(op, view="旧"),
            dict(op, bars="1"),
        ]:
            with self.assertRaises(ValueError):
                run(bad)
        self.score.tracks[1].notes.append(CanonicalNote(60, 0.7, 1.0, 44))
        with self.assertRaisesRegex(ValueError, "同音重叠"):
            run(dict(op, view=note_index(self.score)[0]))

    def test_json_pipe(self):
        from io import StringIO
        from core.m2i.commands.patch import _load_patch_spec
        from core.m2i.commands.ui_cmd import _parse_notes_input

        with patch("sys.stdin", StringIO('[{"op":"move_notes","keys":["n4"]}]')):
            self.assertEqual(_load_patch_spec("-")[0]["keys"], ["n4"])
        with patch("sys.stdin", StringIO('[{"pitch":"E4"}]')):
            self.assertEqual(_parse_notes_input("-")[0]["pitch"], "E4")
        with self.assertRaisesRegex(ValueError, "PowerShell"):
            _load_patch_spec("[{op:move_notes}]")
