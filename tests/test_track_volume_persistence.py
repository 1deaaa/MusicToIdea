"""验证左侧乐器栏音量与声像在标准 MIDI (CC7 / CC10) 中的保存与重开还原。"""

from pathlib import Path
import tempfile
import unittest

import mido

from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid
from core.midi_editor_service import (
    _bake_mix_to_ccs,
    _cc7_to_volume_pct,
    load_midi_document,
    save_midi_document,
)


class TrackVolumePersistenceTests(unittest.TestCase):
    def test_all_cc7_values_roundtrip_losslessly(self):
        for cc7 in range(128):
            pct = _cc7_to_volume_pct(cc7)
            baked = _bake_mix_to_ccs([], pct, 0)
            if cc7 == 100:
                self.assertEqual(pct, 100)
                self.assertEqual(baked, [])
            else:
                self.assertEqual(len(baked), 1)
                self.assertEqual((baked[0].number, baked[0].value, baked[0].time), (7, cc7, 0.0))

    def test_static_volume_and_pan_save_to_midi_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mix.mid"
            tracks = [
                CanonicalTrack("钢琴", 0, notes=[CanonicalNote(60, 0.0, 1.0, 80)]),
                CanonicalTrack("贝斯", 33, notes=[CanonicalNote(36, 0.0, 1.0, 85)]),
                CanonicalTrack("鼓组", 0, is_drum=True, notes=[CanonicalNote(36, 0.0, 0.2, 90)]),
            ]
            export_canonical_tracks_to_midi(tracks, path, tempo_grid=MasterTempoGrid(bpm=120))

            doc = load_midi_document(path)
            self.assertEqual([t["volume"] for t in doc["tracks"]], [100, 100, 100])
            self.assertEqual([t["pan"] for t in doc["tracks"]], [0, 0, 0])

            # 模拟用户在左侧乐器栏调节音量（含低于 100%、高于 100% 和 0%）
            doc["tracks"][0]["volume"] = 62
            doc["tracks"][0]["pan"] = -18
            doc["tracks"][1]["volume"] = 135
            doc["tracks"][2]["volume"] = 0
            save_midi_document(doc, path)

            # 1) 验证落盘的 SMF MIDI 1.0 文件包含标准 CC7 / CC10 事件
            midi = mido.MidiFile(path)
            cc_by_ch = {}
            for tr in midi.tracks:
                for msg in tr:
                    if msg.type == "control_change":
                        cc_by_ch.setdefault(msg.channel, []).append((msg.control, msg.value))
            self.assertIn((7, 62), cc_by_ch[0])
            self.assertIn((10, 46), cc_by_ch[0])
            self.assertIn((7, 119), cc_by_ch[1])
            self.assertIn((7, 0), cc_by_ch[9])

            # 2) 验证重新打开后滑块值与声像精确还原，且无冗余静态 CC7/CC10
            reloaded = load_midi_document(path)
            self.assertEqual(reloaded["tracks"][0]["volume"], 62)
            self.assertEqual(reloaded["tracks"][0]["pan"], -18)
            self.assertEqual(reloaded["tracks"][1]["volume"], 135)
            self.assertEqual(reloaded["tracks"][2]["volume"], 0)
            for tr in reloaded["tracks"]:
                self.assertFalse(any(c["number"] in (7, 10) for c in tr["control_changes"]))

            # 3) 再次不改音量直接保存，结果保持幂等（不发生二次衰减）
            save_midi_document(reloaded, path)
            reloaded_again = load_midi_document(path)
            self.assertEqual([t["volume"] for t in reloaded_again["tracks"]], [62, 135, 0])
            self.assertEqual(reloaded_again["tracks"][0]["pan"], -18)

    def test_dynamic_cc7_envelope_preserved_and_scaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dynamic.mid"
            tracks = [
                CanonicalTrack(
                    "弦乐",
                    48,
                    notes=[CanonicalNote(64, 0.0, 2.0, 80)],
                    control_changes=[
                        CanonicalCC(7, 80, 0.0),
                        CanonicalCC(7, 120, 1.0),
                    ],
                )
            ]
            export_canonical_tracks_to_midi(tracks, path, tempo_grid=MasterTempoGrid(bpm=120))

            doc = load_midi_document(path)
            self.assertEqual(doc["tracks"][0]["volume"], 100)
            cc7_vals = [c["value"] for c in doc["tracks"][0]["control_changes"] if c["number"] == 7]
            self.assertEqual(cc7_vals, [80, 120])

            # 调至 50% 后保存，整条动态包络等比缩放到 [40, 60]
            doc["tracks"][0]["volume"] = 50
            save_midi_document(doc, path)
            reloaded = load_midi_document(path)
            self.assertEqual(reloaded["tracks"][0]["volume"], 100)
            cc7_after = [c["value"] for c in reloaded["tracks"][0]["control_changes"] if c["number"] == 7]
            self.assertEqual(cc7_after, [40, 60])


if __name__ == "__main__":
    unittest.main()
