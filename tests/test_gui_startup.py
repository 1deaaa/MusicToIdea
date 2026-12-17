"""检查桌面启动入口对随包配置的处理。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from core.model_catalog import MODEL_ORDER, MODEL_SPECS
from gui import validate_model_configs


class StartupConfigTests(TestCase):
    def test_start_without_weights_and_report_only_missing_config(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mid in MODEL_ORDER:
                spec = MODEL_SPECS[mid]
                if spec.requires_yaml:
                    (root / spec.yaml_filename).touch()
            validate_model_configs(root)

            required = MODEL_SPECS["sw_fixed"].yaml_filename
            (root / required).unlink()
            with self.assertRaises(FileNotFoundError) as error:
                validate_model_configs(root)
            self.assertEqual(str(error.exception).splitlines()[1:], ["• " + required])
