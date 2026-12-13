"""原和声约束、选区隔离、变速及段落织体的回归测试。"""

import unittest
from unittest.mock import Mock, patch

from core.m2i.arrange import arrange, STYLES
from core.m2i.cli import run_cli
from core.m2i.document import LoadedScore
from core.m2i.texture import texture
from core.midi.schema import CanonicalNote as Note, CanonicalTrack as Track, MasterTempoGrid


class ArrangeTest(unittest.TestCase):
    def setUp(self):
        self.notes = [Note(p,0,2,80+i) for i,p in enumerate([52,60,67])]
        self.grid = MasterTempoGrid(bpm=120)
        self.track = Track("钢琴", notes=self.notes)

    def make(self, style, **options):
        return arrange(self.track, set(map(id,self.notes)), self.grid, style, **options)

    def test_original_harmony_and_bass(self):
        for style in STYLES:
            out, _ = self.make(style, pattern="low,rest,upper,high")
            self.assertEqual({n.pitch%12 for n in out}, {4,0,7})
            self.assertEqual(min(n.pitch for n in out),52)
            self.assertTrue(all(0<=n.start<n.end<=2 for n in out))
            self.assertTrue(all(n.velocity=={4:80,0:81,7:82}[n.pitch%12] for n in out))
        self.assertEqual([n.pitch for n in self.notes],[52,60,67])

    def test_pattern_and_tempo_change(self):
        self.grid = MasterTempoGrid(bpm=120,steady=False,tempo_changes=((0,120),(1,60)))
        out,_ = self.make("custom",pattern="low,rest,upper,high")
        self.assertEqual([n.start for n in out],[0,.5,.5,.75,1])
        wave,_ = self.make("wave")
        self.assertEqual([n.start for n in wave],[0,.25,.5,.75,1,1.5])
        for pattern in ("high,low,inner","low,high","low,unknown"):
            with self.assertRaises(ValueError):
                self.make("custom",pattern=pattern)

    def test_incomplete_and_held_notes(self):
        out,stats = arrange(self.track,set(map(id,self.notes[:2])),self.grid,"wave")
        self.assertEqual(out,self.notes[:2])
        self.assertEqual(stats["partial"],1)
        self.notes.append(Note(63,1,1.2))
        out,stats = self.make("pulse")
        self.assertEqual(out,self.notes)
        self.assertEqual(stats["unsafe"],1)

    def test_voice_leading(self):
        self.track.notes = self.notes = [Note(p,i,i+1) for i,ch in enumerate(
            [[48,60,64,67],[48,72,76,79],[48,60,64,67]]) for p in ch]
        out,stats = self.make("smooth")
        self.assertGreater(stats["changed"],0)
        self.assertEqual([n.pitch for n in out[4:8]],[48,60,64,67])
        fixed,_ = self.make("smooth",keep_top=True)
        self.assertEqual([n.pitch for n in fixed[3::4]],[67,79,67])

    def test_preview_and_dedup(self):
        self.track.notes = self.notes = [Note(p,0,2) for p in [60,64,67]]
        score = LoadedScore("live",None,"练习",[self.track],self.grid,
                            note_id_map={(0,j):str(j) for j in range(3)},
                            ui_context=dict(active_track_index=0, selected_note_ids=["0","1","2"]),
                            live_client=Mock())
        with patch("core.m2i.commands.arrange.load_score",return_value=score):
            r = run_cli(["arrange","--selection"])
            self.assertTrue(r.ok,r.error)
            score.live_client.send_ui_command.assert_not_called()
            r = run_cli(["arrange","--selection","--preview"])
            self.assertTrue(r.ok,r.error)
            score.live_client.send_ui_command.assert_called_once()
            params = score.live_client.send_ui_command.call_args.args[1]
            self.assertEqual(len(params["variants"]),3)
            self.assertTrue(params["absolute"])
            self.assertEqual(params["source_ids"],["0","1","2"])
            self.assertEqual(len(self.track.notes),3)

    def test_texture_carry_and_muted(self):
        tracks = [Track("长音", notes=[Note(60,0,4)]),Track("合奏",notes=[Note(72,.02,1)]),
                  Track("鼓",is_drum=True,notes=[Note(36,2,2.1)]),
                  Track("静音",default_muted=True,notes=[Note(42,0,4)])]
        result = texture(tracks,self.grid,1,3)
        self.assertEqual(result["doubling_candidates"],[dict(tracks=[0,1],interval=12,hits=1)])
        second = result["bars"][1]
        self.assertEqual(second["tracks"],[0,2])
        self.assertEqual(second["mean_voices"],1)
        self.assertEqual(second["entered"],[2])
        self.assertEqual(second["exited"],[1])
        self.assertEqual(second["register"],[60,60])
        self.assertEqual(second,texture(tracks,self.grid,2,2)["bars"][0])
        score = LoadedScore("file",None,"练习",tracks,self.grid)
        with patch("core.m2i.commands.diff.load_score",return_value=score):
            r = run_cli(["diff","--a","1","--b","2","--texture"])
            self.assertTrue(r.ok,r.error)
            self.assertEqual(r.data["texture"]["b"]["bars"][0],second)
            self.assertEqual(r.data["exited_tracks"],["合奏"])
            self.assertEqual(r.data["entered_tracks"],["鼓"])
            self.assertEqual({v["bar"] for v in result["change_candidates"]},{2,3})
