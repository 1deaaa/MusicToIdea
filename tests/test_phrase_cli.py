"""验证提案批量校验、运行时帮助和结构化错误。"""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from core.m2i.cli import main, run_cli
from core.m2i.document import LoadedScore
from core.m2i.registry import REGISTRY
from core.midi.schema import MasterTempoGrid


class PhraseCommandTest(unittest.TestCase):
    def setUp(self):
        self.score = LoadedScore(
            "live",
            None,
            "练习",
            [],
            MasterTempoGrid(),
            live_client=Mock(),
            document_version="v7",
        )
        self.item = {
            "name": "上行",
            "program": 73,
            "notes": [{"pitch": "C5", "start": 1, "end": 2}],
        }

    def send(self, items, *args):
        with patch("core.m2i.commands.ui_cmd.load_score", return_value=self.score):
            return run_cli(
                [
                    "propose-track",
                    "--notes-json",
                    json.dumps({"variants": items}),
                    *args,
                ]
            )

    def test_batch_is_one_event(self):
        result = self.send([self.item, dict(self.item, name="短奏")], "--preview")
        self.assertTrue(result.ok, result.error)
        client = self.score.live_client.send_ui_command
        client.assert_called_once()
        action, payload = client.call_args.args
        self.assertEqual(action, "add_draft_track")
        self.assertEqual(payload["document_version"], "v7")
        ids = [v["preview_id"] for v in payload["variants"]]
        self.assertEqual(ids, [v["preview_id"] for v in result.data["variants"]])
        self.assertEqual(len(set(ids)), 2)

    def test_invalid_variant_cannot_partially_push(self):
        bad = dict(self.item, notes=[{"pitch": "C5", "velocity": 200}])
        result = self.send([self.item, bad], "--preview")
        self.assertFalse(result.ok)
        self.assertIn("第 2 份方案", result.error)
        self.assertIn("第 1 音", result.error)
        self.assertFalse(self.send([self.item]).ok)
        self.assertFalse(self.send([dict(self.item, program=200)], "--preview").ok)
        self.assertFalse(self.send([self.item], "--preview", "--out", "x.mid").ok)
        self.score.live_client.send_ui_command.assert_not_called()

    def test_every_operation_has_a_valid_example(self):
        from core.m2i.operations import validate

        data = run_cli(["schema"]).data
        self.assertEqual(set(data["operations"]), {op["op"] for op in data["examples"]})
        for example in data["examples"]:
            validate(example)

    def test_json_error_and_discovery(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            status = main(["context", "--bad-argument", "--json"])
        self.assertEqual(status, 2)
        self.assertFalse(json.loads(stream.getvalue())["ok"])
        self.assertFalse(run_cli(["schema", "no-such-command"]).ok)
        self.assertEqual(run_cli(["schema", "ctx"]).data["command"], "context")
        self.assertIn("variants", run_cli(["schema", "propose-track"]).data)
        listing = run_cli(["schema"]).data["commands"]
        self.assertEqual(set(listing), {s.name for s in REGISTRY.all_specs()})
        for command in listing:
            result = run_cli(["schema", command])
            self.assertTrue(result.ok, result.error)
