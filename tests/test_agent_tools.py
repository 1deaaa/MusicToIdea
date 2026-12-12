"""智能体修谱的可重复回归用例，全部使用合成音符。"""

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import soundfile as sf

from core.m2i.cli import run_cli
from core.m2i.patcher import apply_score_patch
from core.m2i.theory import time_to_bar_beat, bar_beat_to_time
from core.midi.schema import (
    CanonicalNote as Note,
    CanonicalTrack as Track,
    MasterTempoGrid,
)
from core.midi.exporter import export_canonical_tracks_to_midi
from core.midi_editor_service import load_midi_document, save_midi_document


def exercise():
    flute = Track("Flute", 73)
    drum = Track("Drums", is_drum=True)
    for bar in range(6):
        for beat, pitch in enumerate([72, 76, 79, 76]):
            t = bar * 2 + beat / 2
            flute.notes.append(
                Note(80 if (bar, beat) == (3, 2) else pitch, t, t + 0.4, 78)
            )
            drum.notes.extend(
                [
                    Note(
                        42,
                        t,
                        t + 0.1,
                        121 if (bar, beat) == (2, 1) else [85, 62][beat % 2],
                    ),
                    Note(36, t, t + 0.1, 100),
                ]
            )
    return [flute, drum]


class AgentTools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.mid"
        self.grid = MasterTempoGrid()
        self.tracks = exercise()
        export_canonical_tracks_to_midi(self.tracks, self.path, tempo_grid=self.grid)

    def cli(self, cmd, *args):
        result = run_cli([cmd, "--file", str(self.path), *args])
        self.assertTrue(result.ok, result.error)
        return result.data

    def test_economy_model_task(self):
        hits = self.cli("anomalies")
        diff = {r["kind"]: r for r in hits["items"] if "candidate" in r}
        self.assertEqual(
            (diff["velocity"]["candidate"], diff["pitch"]["candidate"]), (62, 79)
        )
        patch = [
            dict(
                op="edit_notes",
                view=hits["view"],
                edits=[
                    dict(key=diff["pitch"]["id"], set=dict(pitch="G5")),
                    dict(key=diff["velocity"]["id"], set=dict(velocity=62)),
                ],
            )
        ]
        out = self.path.with_name("fixed.mid")
        args = ["--patch", json.dumps(patch)]
        self.assertEqual(len(self.cli("patch", *args, "--dry-run")["note_delta"]), 2)
        self.cli("patch", *args, "--out", str(out))
        self.path = out
        self.assertFalse(self.cli("anomalies")["items"])
        self.assertFalse(run_cli(["patch", "--file", str(out), *args, "--dry-run"]).ok)

    def test_batch(self):
        r = apply_score_patch(
            self.tracks,
            self.grid,
            [
                dict(op="repair_velocity", track=1, drum="closed_hat", bars="3"),
                dict(op="transpose_notes", track=0, selection=True, semitones=-1),
                dict(op="prune_notes", track=1, pitches=[36], beats=[1], bars="1"),
            ],
            selection={"t0_n14"},
        )
        self.assertEqual(len(r.note_delta), 3)
        self.assertEqual(r.tracks[0].notes[14].pitch, 79)
        self.assertEqual(r.tracks[1].notes[17].velocity, 62)
        self.assertEqual(self.tracks[0].notes[14].pitch, 80)

    def test_reject_invalid(self):
        for op in [
            dict(op="scale_velocity", track=0, factor=0.5, pitchs=[60]),
            dict(op="prune_notes", track=1, pitches=[]),
            dict(op="delete_bars", track=0),
            dict(op="scale_velocity", track=0, factor=0.9, drum="hat"),
            dict(op="transpose_notes", track=0, semitones=80),
            dict(op="velocity_ramp", track=0, first=0, last=200),
        ]:
            with self.subTest(op=op), self.assertRaises(ValueError):
                apply_score_patch(self.tracks, self.grid, [op])

    def test_ramp_match_copy(self):
        r = apply_score_patch(
            self.tracks,
            self.grid,
            [
                dict(op="velocity_ramp", track=0, bars="1", first=50, last=86),
                dict(op="match_velocity", track=0, bars="2", reference_bar=1),
                dict(
                    op="copy_phrase",
                    track=0,
                    to_track=0,
                    bars="2",
                    destination=7,
                    semitones=2,
                ),
            ],
        )
        self.assertEqual([n.velocity for n in r.tracks[0].notes[-4:]], [50, 62, 74, 86])
        self.assertEqual(r.tracks[0].notes[-4].start, 12)

    def test_meters_and_expression(self):
        grid = MasterTempoGrid(
            steady=False,
            tempo_changes=((0, 120), (2, 60)),
            meters=((0, 4, 4), (4, 6, 8), (10, 3, 4)),
        )
        for bar, beat, t in [(1, 2, 0.5), (2, 3, 3), (3, 6, 7.5), (4, 1, 8)]:
            self.assertEqual(time_to_bar_beat(t, grid), (bar, beat))
            self.assertAlmostEqual(bar_beat_to_time(bar, beat, grid), t)
        r = apply_score_patch(
            self.tracks,
            grid,
            [
                dict(op="glide", track=0, start=0.1, end=0.3, semitones=1),
                dict(
                    op="cc_curve",
                    track=0,
                    start=0,
                    end=2,
                    number=11,
                    first=60,
                    last=100,
                ),
            ],
        )
        export_canonical_tracks_to_midi(r.tracks, self.path, tempo_grid=grid)
        save_midi_document(load_midi_document(self.path), self.path)
        doc = load_midi_document(self.path)
        self.assertEqual(tuple(map(tuple, doc["tempo_grid"]["meters"])), grid.meters)
        tr = doc["tracks"][0]
        self.assertEqual([v for t, v in tr["pitch_bends"]][-2:], [4096, 0])
        self.assertEqual(tr["control_changes"][-1]["value"], 100)
        data = self.cli("inspect", "--view", "events", "--max-notes", "3")
        self.assertEqual(len(data["automation"]), 3)
        self.assertEqual(data["next_offset"], 3)

    def test_whole_phrase_accent(self):
        for n in self.tracks[1].notes:
            if n.pitch == 42 and 4 <= n.start < 6:
                n.velocity = (85 if n.start.is_integer() else 62) + 32
        result = apply_score_patch(
            self.tracks, self.grid, [dict(op="repair_velocity", track=1)]
        )
        self.assertEqual(result.note_delta, [])

    def test_chinese_draft(self):
        out = self.path.with_name("灵感.mid")
        self.cli(
            "propose-track",
            "--name",
            "长笛变奏",
            "--out",
            str(out),
            "--notes-json",
            json.dumps([dict(pitch="Bb4", bar=1, beat=1, duration_beats=0.5)]),
        )
        self.assertEqual(load_midi_document(out)["tracks"][0]["name"], "长笛变奏")
        for bad in [dict(start=0.5), dict(beat=5), dict(velocity=180), dict(dur=1)]:
            with self.assertRaises(ValueError):
                apply_score_patch(
                    self.tracks,
                    self.grid,
                    [dict(op="add_notes", track=0, notes=[dict(pitch=60, **bad)])],
                )

    def test_unsafe_glide(self):
        self.tracks[0].notes.append(Note(64, 0, 1))
        for i in (0, 1):
            with self.assertRaises(ValueError):
                apply_score_patch(
                    self.tracks,
                    self.grid,
                    [dict(op="glide", track=i, start=0, end=0.2, semitones=1)],
                )

    def test_bass_spans(self):
        from core.m2i.theory import bass_spans

        notes = [(0, 1, 40), (0.4, 0.8, 40), (1, 2, 38), (1.5, 2, 45), (3, 4, 45)]
        self.assertEqual(
            bass_spans(notes),
            ((0, 1, (40,)), (1, 1.5, (38,)), (1.5, 2, (38, 45)), (3, 4, (45,))),
        )
        self.assertEqual(bass_spans([]), ())

    def test_bass_view_scope_and_order(self):
        track = Track(
            "Bass", program=43, notes=[Note(40, 0, 0.45), Note(38, 0.5, 0.95)]
        )
        export_canonical_tracks_to_midi([track], self.path, tempo_grid=self.grid)
        short = self.cli("harmony", "--bars", "1")["chords"]
        spans = [span[2:] for chord in short for span in chord["low_register"]]
        self.assertEqual(spans, [["E2"], ["D2"]])
        self.assertNotIn("low_register", self.cli("harmony")["chords"][0])
        self.assertEqual(short, self.cli("harmony", "--bass")["chords"])

    def test_chord_roles(self):
        from core.m2i.theory import chord_tone_roles

        self.assertEqual(
            chord_tone_roles(4, "m9"),
            {"E": "根音", "F#": "九音", "G": "小三音", "B": "五音", "D": "小七音"},
        )
        self.assertEqual(chord_tone_roles(-1, ""), {})
        self.assertEqual(chord_tone_roles(0, "sus2")["D"], "挂二音")
        self.assertEqual(chord_tone_roles(0, "dim7")["A"], "减七音")
        self.assertIn("template_roles", self.cli("harmony", "--bars", "1")["chords"][0])

    def test_evidence(self):
        wav = self.path.with_suffix(".wav")
        sf.write(
            wav, np.sin(np.arange(16000) * 2 * np.pi * 523.25 / 16000) * 0.5, 16000
        )
        data = self.cli("inspect", "--view", "compact")
        e = self.cli(
            "evidence", "--view", data["view"], "--id", "n1", "--audio", str(wav)
        )
        extra = self.cli(
            "evidence",
            "--view",
            data["view"],
            "--id",
            "n1",
            "--audio",
            str(wav),
            "--candidate",
            "Bb4",
            "--candidate",
            "75",
        )
        self.assertTrue({70, 75}.issubset(extra["measurements"][0]["partials_dbfs"]))
        levels = e["measurements"][0]["partials_dbfs"]
        self.assertGreater(levels[72][0], levels[73][0] + 20)
