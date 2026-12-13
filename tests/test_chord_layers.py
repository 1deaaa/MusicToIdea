"""跨曲风和弦分层与演奏时差的回归。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.m2i.cli import run_cli
from core.m2i.document import LoadedScore
from core.m2i.patcher import apply_score_patch
from core.midi.exporter import read_midi_score
from core.midi.schema import CanonicalNote as Note, CanonicalTrack, MasterTempoGrid


class ChordLayersTest(unittest.TestCase):
    def setUp(self):
        self.track = CanonicalTrack("电钢", 4, notes=[
            Note(60, 0, .3), Note(67, .005, .34), Note(64, .01, .33),
            Note(58, .4, .6), Note(62, 1, 1.2), Note(69, 1, 1.3),
        ])
        self.score = LoadedScore("live", None, "排练", [self.track], MasterTempoGrid(),
                                 note_id_map={(0,i):str(i) for i in range(6)},
                                 ui_context=dict(active_track_index=0, selected_note_ids=["0","1","2"]),
                                 live_client=Mock())

    def apply(self, **op):
        return apply_score_patch([self.track], self.score.tempo_grid, [dict(track=0, **op)],
                                 note_id_map=self.score.note_id_map,
                                 selection=set(self.score.ui_context["selected_note_ids"]))

    def test_parts_and_filters(self):
        for key, pitches in [("top",[67,69]), ("bottom",[60,62]), ("inner",[64]), ("outer",[60,67,62,69])]:
            result = self.apply(op="scale_velocity", bars="1", chord_part=key, factor=.8)
            self.assertEqual([d["before"]["pitch"] for d in result.note_delta], pitches)
        self.score.ui_context["selected_note_ids"] = ["0","2"]
        self.assertFalse(self.apply(op="scale_velocity", selection=True, chord_part="top", offset=10).note_delta)
        self.assertEqual(len(self.apply(op="scale_velocity", selection=True, chord_part="inner", offset=8).note_delta), 1)

    def test_layer_preview_and_export(self):
        with patch("core.m2i.commands.layers.load_score", return_value=self.score), tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "低声部.mid"
            r = run_cli(["layers","--selection","--part","bottom","--semitones","-12",
                         "--program","33","--preview","--out",str(dest)])
            self.assertTrue(r.ok, r.error)
            msg = self.score.live_client.send_ui_command.call_args.args[1]
            self.assertTrue(msg["preview"])
            self.assertNotIn("source_ids", msg)
            self.assertEqual(msg["notes"][0]["pitch"],48)
            self.assertEqual(r.data["rows"][0][:5],["n1",1,1.0,"C4","C3"])
            exported = read_midi_score(dest)[0][0]
            self.assertEqual((exported.program,exported.notes[0].pitch),(33,48))
            self.assertEqual(self.track.notes[0].pitch,60)
            self.assertFalse(run_cli(["layers","--selection","--out",str(dest)]).ok)
            result = run_cli(["layers","--track","0","--bars","1","--limit","1"]).data
            self.assertEqual((result["count"],result["skipped_single"],result["next_offset"]),(2,1,1))

    def test_strum_order_and_release(self):
        for spread, starts in [(40,[0,.04,.02]), (-40,[.04,0,.02]), (0,[0,0,0])]:
            result = self.apply(op="strum", selection=True, spread_ms=spread)
            notes = result.tracks[0].notes
            self.assertEqual([round(n.start,5) for n in notes[:3]],starts)
            self.assertEqual([n.end for n in notes],[n.end for n in self.track.notes])
            self.assertEqual(notes[3:],self.track.notes[3:])

    def test_partial_or_short_group(self):
        self.score.ui_context["selected_note_ids"] = ["0","1"]
        partial = self.apply(op="strum", selection=True, spread_ms=45)
        self.assertEqual(partial.op_results[0].metrics["partial"],1)
        self.assertFalse(partial.note_delta)
        self.track.notes[1].end = .045
        self.score.ui_context["selected_note_ids"].append("2")
        short = self.apply(op="strum", selection=True, spread_ms=45)
        self.assertFalse(short.note_delta)
        self.assertEqual(short.op_results[0].metrics["unsafe"],1)

    def test_no_chain_or_nonoverlapping_hits(self):
        self.track.notes = [Note(60,0,.1),Note(64,.026,.1),Note(67,.052,.2),
                            Note(70,.5,.51),Note(72,.52,.65)]
        result = self.apply(op="scale_velocity", bars="1", chord_part="top", offset=10)
        self.assertEqual([d["before"]["pitch"] for d in result.note_delta],[64])

    def test_unsafe_scope(self):
        for opts in [dict(spread_ms=40),dict(spread_ms=151,bars="1"),
                     dict(chord_ms=-1,selection=True,spread_ms=5)]:
            with self.assertRaises(ValueError):
                self.apply(op="strum", **opts)
        self.track.is_drum=True
        with self.assertRaises(ValueError):
            self.apply(op="scale_velocity", chord_part="top", bars="1", offset=6)
