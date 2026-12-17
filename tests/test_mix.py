"""分轨混音的命令契约、版本与回执。"""
import unittest
from unittest.mock import patch

from core.m2i.cli import run_cli


class MixerTest(unittest.TestCase):
    def setUp(self):
        discovery = patch("core.m2i.commands.mix.discover_live_session")
        self.client = discovery.start().return_value
        self.addCleanup(discovery.stop)
        self.state = dict(score="a", version="b", revision="v", comparable=False, tracks=[
            dict(track=0, name="钢琴", muted=False, solo=True, volume=100, pan=0)])
        self.client.get_ui_context.return_value = {"mixer":self.state}

    def test_invalid_batches_never_enqueue(self):
        for plan in ('[]', '[{"track":0,"volume":151}]', '[{"track":0,"pan":-65}]',
                     '[{"track":0,"muted":true,"solo":true}]', '[{"track":0,"solo":1}]',
                     '[{"track":0,"volume":5},{"track":0,"pan":2}]',
                     '[{"track":0,"pan":5},{"track":1,"pan":5}]',
                     '[{"track":0,"name":"x"}]', '[{"track":true,"pan":1}]'):
            self.assertFalse(run_cli(["mix","apply","--plan",plan]).ok,plan)
        self.assertFalse(run_cli(["mix","swap"]).ok)
        self.assertFalse(run_cli(["mix","set","--track","0","--pan","2","--view","old"]).ok)
        self.client.send_ui_command.assert_not_called()

    def test_dry_run(self):
        result = run_cli(["mix","set","--track","0","--mute","on","--volume","0","--dry-run"])
        self.assertTrue(result.ok,result.error)
        self.assertEqual(result.data["rows"],[dict(track=0,muted=True,solo=False,volume=0)])
        self.client.send_ui_command.assert_not_called()

    def test_receipt(self):
        def receive(action, params):
            self.assertEqual(action,"mix")
            self.assertEqual(params["score"],"a")
            self.assertEqual(params["version"],"b")
            self.state["tracks"][0].update(params["rows"][0])
            self.state.update(ticket=params["ticket"],revision="new")
        self.client.send_ui_command.side_effect = receive
        result = run_cli(["mix","apply","--plan",'[{"track":0,"pan":-3}]',"--view","v"])
        self.assertTrue(result.ok,result.error)
        self.assertEqual(result.data["view"],"new")
        self.assertEqual(result.data["tracks"][0]["pan"],-3)
