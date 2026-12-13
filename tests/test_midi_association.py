"""仅校验注册内容和启动参数，不改变开发机的文件关联。"""

from pathlib import Path
import tempfile
import unittest

from core.midi_association import association_entries, midi_argument, PROG_ID


class AssociationTest(unittest.TestCase):
    def test_paths_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "便携 目录"
            with self.assertRaises(FileNotFoundError):
                list(association_entries(root))
            python = root / ".runtime/python/pythonw.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            script = root / "app.pyw"
            script.touch()
            items = list(association_entries(root))
            command, = [value for path, name, value in items if path.endswith("open\\command")]
            self.assertEqual(command, f'"{python}" -I "{script}" "%1"')
            self.assertFalse(any("UserChoice" in k for k, _, _ in items))
            self.assertEqual({k for _, k, v in items if v == PROG_ID}, {".mid", ".midi"})
            midi = root / "新 乐句.MIDI"
            self.assertEqual(midi_argument([str(midi)]), midi)
            self.assertIsNone(midi_argument([str(script)]))
            self.assertIsNone(midi_argument([]))
            self.assertIsNone(midi_argument(["a.mid", "b.mid"]))
