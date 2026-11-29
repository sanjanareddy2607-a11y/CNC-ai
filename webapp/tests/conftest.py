"""pytest bootstrap for running the suite outside conda.

When CNC_AI_OCC_COMPAT=1 the pythonocc-core API is provided by
devtools/occ_compat.py (PyPI cadquery-ocp / OCP).  Unset the variable on a
machine with real pythonocc-core and this is a no-op.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "src", ROOT / "webapp"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if os.environ.get("CNC_AI_OCC_COMPAT") == "1":
    import devtools.occ_compat  # noqa: F401
