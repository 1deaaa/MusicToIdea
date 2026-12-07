"""支持通过 `python -m core.m2i ...` 运行 Music2Idea CLI。"""

from __future__ import annotations

import sys

from core.m2i.cli import main

if __name__ == "__main__":
    sys.exit(main())
