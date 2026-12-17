"""配器辅助的模型与导出约束。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from core.midi.instrumentation import Palette, FAMILIES, DRUMS, apply_palette
from core.midi.exporter import export_canonical_tracks_to_midi, read_midi_score
from core.midi.schema import CanonicalTrack, CanonicalNote


class InstrumentationTests(unittest.TestCase):
    def test_score(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mid"
            notes = [CanonicalNote(60, 0, 1)]
            tracks = [CanonicalTrack("清音", 27, notes=notes, pitch_bends=[(0.1, 100)]),
                      CanonicalTrack("长笛", 73, notes=notes),
                      CanonicalTrack("鼓", 0, True, notes),
                      CanonicalTrack("钢琴", 0, notes=notes)]
            export_canonical_tracks_to_midi(tracks, path)
            before = path.read_bytes()
            for choice in (Palette(), Palette("family", ("吉他",), True)):
                apply_palette([path], choice, print, path.parent)
                self.assertEqual(before, path.read_bytes())
            apply_palette([path], Palette("exact", (29, DRUMS)), print, path.parent)
            result = read_midi_score(path)[0]
            self.assertEqual([(t.program, t.is_drum) for t in result], [(29, False), (0, True)])
            self.assertEqual(result[0].pitch_bends[0][1], 100)
            self.assertIn("过载", result[0].name)

    def test_bias_and_mask(self):
        import torch
        from types import SimpleNamespace
        from muscriptor.tokenizer.mt3 import MT3Tokenizer
        from core.midi.instrument_bias import guide_muscriptor

        tok = MT3Tokenizer("MT3_FULL_PLUS")
        layer = torch.nn.Linear(1, tok.num_tokens, bias=False)
        model = SimpleNamespace(_tokenizer=tok, _model=SimpleNamespace(linear=layer))
        x = torch.zeros(1, 1, 1)
        names, hook = guide_muscriptor(model, None, Palette("family", ("管乐",), True))
        self.assertIsNone(names)
        scores = layer(x)[0, 0]
        self.assertGreater(scores[tok._token_index["program", 56]], 0)
        self.assertEqual(scores[tok._token_index["program", 0]], 0)
        self.assertEqual(scores[tok.eos_id], 0)
        hook.remove()
        self.assertFalse(layer(x).any())
        names, hook = guide_muscriptor(model, ["trumpet", "flutes"], Palette("exact", (73,)))
        self.assertEqual(names, ["flutes"])
        self.assertIsNone(hook)

    def test_options(self):
        self.assertEqual(sorted(p for group in FAMILIES.values() for p in group), list(range(129)))
        for args in [("exact", ()), ("exact", (0,), True), ("family", ("未知",))]:
            with self.assertRaises(ValueError):
                Palette(*args)
        self.assertEqual(Palette("family", ("人声",)).target(65, True), 52)
        self.assertIsNone(Palette("family", ("管乐",)).target(65, True))

    def test_choice_dialog(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.instrumentation import PaletteDialog
        app = QApplication.instance() or QApplication([])
        dlg = PaletteDialog(Palette())
        self.assertEqual(dlg.choice(), Palette())
        dlg.modes.set_current_value("family", emit=True)
        self.assertFalse(dlg.apply.isEnabled())
        dlg.families["弦乐"].click()
        self.assertEqual(dlg.choice(), Palette("family", ("弦乐",), True))
        dlg.modes.set_current_value("exact", emit=True)
        self.assertFalse(dlg.apply.isEnabled())
        dlg.search.setText("过载")
        self.assertEqual([i for i,b in dlg.programs.items() if not b.isHidden()], [29])
        dlg.programs[29].click()
        dlg.search.clear()
        dlg.programs[128].click()
        self.assertEqual(dlg.choice(), Palette("exact", (29, 128)))
        self.assertEqual(len(dlg.programs), 129)
        dlg.modes.set_current_value("auto", emit=True)
        self.assertEqual(dlg.choice(), Palette())
        dlg.close()

    def test_model_groups_and_empty_result(self):
        from core.midi.instrumentation import score_directory, resolve_groups
        selected = Palette("exact", (43, 100))
        tracks = [CanonicalTrack("double bass", 32), CanonicalTrack("synth fx", 96)]
        resolve_groups(tracks, selected, [(32, 43), range(96, 104)])
        self.assertEqual([t.program for t in tracks], [43, 100])
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with score_directory(dest, selected) as folder:
                path = folder / "test.mid"
                export_canonical_tracks_to_midi([CanonicalTrack("鼓", 0, True, [CanonicalNote(36, 0, 1)])], path)
                self.assertEqual(apply_palette([path], selected, print, dest), [])
            self.assertFalse(path.exists())
            self.assertFalse((dest / "test.mid").exists())

    def test_dettato_preference(self):
        import numpy as np
        import torch
        from types import SimpleNamespace
        from dettato.grouper.instruments import INSTRUMENTS, K
        from core.midi.instrument_bias import guide_dettato
        layer = torch.nn.Linear(1, K)
        bias = layer.bias.detach().clone()
        model = SimpleNamespace(heads=SimpleNamespace(inst=layer))
        grouper = SimpleNamespace(model=model, th=[(None, np.zeros(K))])
        guide_dettato(grouper, Palette("family", ("吉他",), True))
        change = layer.bias.detach() - bias
        self.assertTrue(np.allclose(change.numpy(), grouper.th[-1][1]))
        self.assertGreater(change[INSTRUMENTS.index("electric_guitar")], 0)
        self.assertEqual(change[INSTRUMENTS.index("piano")], 0)
