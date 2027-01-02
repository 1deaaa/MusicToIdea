"""用可复核的合成谱检验奏法证据、声部重配及原事件保护。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mido

from core.m2i.cli import run_cli
from core.m2i.document import LoadedScore
from core.m2i.performance import performance
from core.m2i.voicing import revoice
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid


def band(path):
    drums = CanonicalTrack("鼓", is_drum=True)
    bass = CanonicalTrack("低声", 33)
    chords = CanonicalTrack("和声", 4)
    solo = CanonicalTrack("独奏", 40, control_changes=[
        CanonicalCC(11, 92, 0), CanonicalCC(11, 60, 7.25), CanonicalCC(11, 95, 7.5)])
    for b in range(8):
        start = b*2
        drums.notes.extend(CanonicalNote(42, start+i*.25, start+i*.25+.1) for i in range(8))
        bass.notes.append(CanonicalNote(42+b%3, start, start+1.5))
        for k, pitch in enumerate((48, 53+b%3, 65+b%2, 72)):
            delay = k*.018 if b == 1 else 0
            chords.notes.append(CanonicalNote(pitch, start+delay, start+1.6))
        if b == 3:
            solo.notes.extend(CanonicalNote(69, start+i*.25, start+i*.25+.25, 91-i*5) for i in range(4))
            solo.notes.append(CanonicalNote(73, start+1.5, start+1.75))
        else:
            solo.notes.append(CanonicalNote(69+b%4, start, start+1.25))
    export_canonical_tracks_to_midi([drums, bass, chords, solo], path, tempo_grid=MasterTempoGrid())
    midi = mido.MidiFile(path)
    midi.tracks[-1].insert(1, mido.MetaMessage("marker", text="preserve", time=0))
    midi.save(path)


def absolute_events(path):
    output = []
    for i, track in enumerate(mido.MidiFile(path).tracks):
        tick = 0
        for message in track:
            tick += message.time
            if message.type != "end_of_track":
                output.append((i, tick, message.copy(time=0)))
    return output


class ReorchestrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)/"band.mid"
        self.out = self.source.with_name("new.mid")
        band(self.source)
        self.original = self.source.read_bytes()
        self.tracks, self.grid, _ = read_midi_score(self.source)

    def tearDown(self):
        self.assertEqual(self.source.read_bytes(), self.original)

    def command(self, *args):
        return run_cli([*args, "--file", str(self.source), "--json"])

    def test_performance_observations(self):
        res = self.command("study", "--techniques", "--bars", "2-4", "--brief")
        self.assertTrue(res.ok, res.error)
        parts = res.data["techniques"]
        self.assertEqual(parts[0]["hits"], {42: 24})
        self.assertNotIn("lowest", parts[0])
        self.assertEqual(parts[1]["lowest"], dict(pitch=42, name="F#2", at=[4, 1]))
        self.assertEqual(parts[1]["highest"], dict(pitch=44, name="G#2", at=[3, 1]))
        self.assertEqual(res.data["most_attacks"], {})
        full = self.command("study", "--size", "2", "--brief").data["most_attacks"]
        self.assertEqual(full[3], dict(count=6, starts=[3]))
        self.assertEqual(full[1], dict(count=2, starts=[1, 3, 5, 7]))
        row = self.command("study", "--track", "1", "--bars", "1-4").data["blocks"][0]["parts"][0]
        self.assertEqual(row["register_names"], ["F#2", "G#2"])
        self.assertEqual(row["first_attack"], row["last_attack"])
        self.assertNotIn("spread", parts[0]["counts"])
        self.assertEqual(parts[2]["peak_keys"], 4)
        spread = parts[2]["examples"]["spread"][0]
        self.assertEqual(spread["at"], [2, 1])
        self.assertAlmostEqual(spread["offsets_ms"][-1], 54, delta=1)
        self.assertEqual(parts[3]["examples"]["repeated_key"][0]["count"], 4)
        self.assertEqual(parts[3]["examples"]["key_gap"][-1]["quarters"], 1)
        self.assertEqual(parts[3]["curves"]["CC11"]["incoming"], 92)
        self.assertEqual(parts[3]["curves"]["CC11"]["last"], 95)
        self.assertFalse(self.command("study", "--chord-ms", "60").ok)
        self.assertFalse(self.command("study", "--techniques", "--chord-ms", "180").ok)

    def test_sustained_note_prevents_false_gap(self):
        tr = CanonicalTrack("持续", notes=[CanonicalNote(50, 0, 4), CanonicalNote(65, 2, 2.2),
                                         CanonicalNote(67, 3, 3.2)])
        data = performance(tr, self.grid, 2, 2)
        self.assertNotIn("key_gap", data["counts"])
        self.assertEqual(data["peak_keys"], 2)

    def test_steady_midi_boundary_uses_original_tempo_event(self):
        path = self.source.with_name("steady.mid")
        grid = MasterTempoGrid(bpm=92)
        bar17 = 64*60/92
        track = CanonicalTrack("独奏", notes=[CanonicalNote(60, bar17-1, bar17)])
        export_canonical_tracks_to_midi([track], path, tempo_grid=grid)
        res = run_cli(["study", "--file", str(path), "--bars", "17-18", "--techniques"])
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["blocks"][0]["carry"], [])
        self.assertEqual(res.data["techniques"][0]["peak_keys"], 0)
        op = dict(op="add_notes", track=0, append_only=True, notes=[[17, 1, 64, 1]])
        out = run_cli(["patch", "--file", str(path), "--patch", json.dumps([op]),
                       "--no-audit", "--out", str(self.out)])
        self.assertTrue(out.ok, out.error)
        notes = read_midi_score(self.out)[0][0].notes
        self.assertEqual(notes[0].end, notes[1].start)

    def test_keep_and_line(self):
        specs = [dict(source=3, program=73), dict(source=1, program=42),
                 dict(source=2, program=71, part="inner", mode="line", range=[55, 76], bars=[3, 6])]
        result = self.command("revoice", "--parts", json.dumps(specs), "--out", str(self.out))
        self.assertTrue(result.ok, result.error)
        self.assertTrue(result.data["parts"][0]["curves_omitted"])
        self.assertEqual(result.data["omitted_tracks"], [0])
        out, _, _ = read_midi_score(self.out)
        self.assertEqual([t.program for t in out], [73, 42, 71])
        self.assertEqual(out[0].notes, self.tracks[3].notes)
        self.assertEqual(out[1].notes, self.tracks[1].notes)
        self.assertEqual([n.start for n in out[2].notes], [4, 6, 8, 10])
        self.assertTrue(all(55 <= n.pitch <= 76 for n in out[2].notes))
        self.assertFalse(self.command("revoice", "--parts", json.dumps(specs), "--out", str(self.out)).ok)

    def test_chord_ranks_and_polyphonic_original(self):
        parts, _ = revoice(self.tracks, self.grid, [dict(source=2, part=i) for i in range(1, 5)], 70)
        self.assertEqual([len(t.notes) for t in parts], [8]*4)
        self.assertEqual(sorted(n.pitch for t in parts for n in t.notes),
                         sorted(n.pitch for n in self.tracks[2].notes))
        tr = CanonicalTrack("内声", notes=[CanonicalNote(60, 0, 2), CanonicalNote(63, 1, 3)])
        output, report = revoice([tr], self.grid, [dict(source=0, mode="line", range=[72, 76])])
        self.assertEqual(output[0].notes[0].end, 1)
        self.assertEqual(report[0]["octave_moves"], 2)
        self.assertEqual(report[0]["shortened"], 1)
        self.assertEqual(tr.notes[0].end, 2)

    def test_line_candidates(self):
        spec = dict(source=2, part="inner", range=[55, 76], bars=[3, 6])
        parts, rows = revoice(self.tracks, self.grid, [dict(spec, mode=m) for m in ("line", "step")])
        self.assertEqual([n.pitch for n in parts[0].notes], [65, 65, 65, 66])
        self.assertEqual([n.pitch for n in parts[1].notes], [65, 66, 65, 66])
        self.assertEqual([r["repeated_steps"] for r in rows], [2, 0])

    def test_revoice_rejects_invalid_specs_before_preview(self):
        client = Mock()
        score = LoadedScore("live", None, "合奏", self.tracks, self.grid, live_client=client)
        with patch("core.m2i.commands.revoice.load_score", return_value=score):
            for spec in [dict(source=True), dict(source=0, program=42), dict(source=1, program=128),
                         dict(source=2, mode="line", range=[1, 1]), dict(source=3, range=[0, 20]),
                         dict(source=2, bars=[5, 2]), dict(source=2, part=8), dict(source=2, voice="inner")]:
                with self.subTest(spec=spec):
                    res = run_cli(["revoice", "--parts", json.dumps([dict(source=3), spec]), "--preview"])
                    self.assertFalse(res.ok)
        client.send_ui_command.assert_not_called()

    def test_append_preserves_events(self):
        op = dict(op="add_notes", track=3, append_only=True, notes=[[9, 1, 72, 1, 74]])
        args = ["patch", "--patch", json.dumps([op]), "--no-audit"]
        self.assertTrue(self.command(*args, "--dry-run").ok)
        result = self.command(*args, "--out", str(self.out))
        self.assertTrue(result.ok, result.error)
        self.assertEqual(absolute_events(self.out)[:-2], absolute_events(self.source))
        out, _, _ = read_midi_score(self.out)
        self.assertEqual(out[3].notes[-1], CanonicalNote(72, 16, 16.5, 74))
        self.assertEqual(out[3].control_changes, self.tracks[3].control_changes)
        self.assertFalse(self.command(*args, "--out", str(self.out)).ok)

    def test_append_rejects_ambiguous_channel(self):
        op = dict(op="add_notes", track=3, append_only=True, notes=[[9, 1, 72, 1, 74]])
        altered = self.source.with_name("other.mid")
        for problem in ("program", "port", "shared"):
            midi = mido.MidiFile(self.source)
            solo = midi.tracks[-1]
            channel = next(m.channel for m in solo if m.type == "note_on")
            if problem == "program":
                solo.insert(-1, mido.Message("program_change", channel=channel, program=32))
            elif problem == "port":
                solo.insert(-1, mido.MetaMessage("midi_port", port=3))
            else:
                midi.tracks[1].insert(-1, mido.Message("control_change", channel=channel, control=11))
            midi.save(altered)
            with self.subTest(problem=problem):
                result = run_cli(["patch", "--file", str(altered), "--patch", json.dumps([op]),
                                  "--no-audit", "--out", str(self.out)])
                self.assertFalse(result.ok)
                self.assertFalse(self.out.exists())

    def test_append_rejects_unsafe_batches(self):
        op = dict(op="add_notes", track=3, append_only=True, notes=[[9, 1, 72, 1]])
        for batch in [[dict(op, notes=[[8, 1, 72, 1]])], [dict(op, notes=op["notes"]*2)],
                      [op, dict(op="mute_track", track=0)], [dict(op, append_only=1)]]:
            result = self.command("patch", "--patch", json.dumps(batch), "--out", str(self.out))
            self.assertFalse(result.ok)
            self.assertFalse(self.out.exists())
