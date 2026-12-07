#!/usr/bin/env python3
"""Music2Idea (`m2i`) 根目录命令行入口脚本。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.m2i.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
