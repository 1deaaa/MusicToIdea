"""打击乐路由与同键异义回归。"""

import unittest
from unittest.mock import Mock

import numpy as np

from core.midi.percussion import decode_hits
from core.model_catalog import MODEL_SPECS


class PercussionTests(unittest.TestCase):
    def test_same_key_can_have_two_roles(self):
        model = Mock(th_router=0.5, th_timpani=0.5)
        model.decode.return_value = ([0.1], [47], [0.8], "orchestral")
        values = np.zeros((10, 13))
        values[5, 6] = 0.9
        data = {"router": 0.8, "timpani": values}
        events = list(decode_hits(model, data, offset=2.0))
        self.assertEqual(events, [(False, 2.1, 47, 0.8), (True, 2.1, 47, 0.9)])
        self.assertFalse(model.decode.call_args.args[0]["timpani"].any())
        data["router"] = 0.1
        self.assertEqual(len(list(decode_hits(model, data))), 1)

    def test_config_is_available_offline(self):
        spec = MODEL_SPECS["dettato_drums"]
        self.assertIn("timpani_keys", spec.companion_files[0][3])
        self.assertFalse(spec.is_non_commercial)

