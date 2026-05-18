"""conftest.py - sets up sys.path so tests can import from simkit/ and agent/."""

import sys
from pathlib import Path

_demo_dir = str(Path(__file__).resolve().parent.parent)
if _demo_dir not in sys.path:
    sys.path.insert(0, _demo_dir)
