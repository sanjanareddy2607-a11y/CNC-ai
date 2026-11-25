# run_backend.py
# Simple wrapper to start the FastAPI backend with correct PYTHONPATH.
# This avoids import errors when launching via uvicorn -m.
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import uvicorn

# Project root (directory containing this script)
PROJECT_ROOT = Path(__file__).resolve().parent

# Ensure the project root is on sys.path so that "backend" package is importable.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The FastAPI package lives in webapp/backend, so webapp/ must be importable.
# (The project was reorganised under webapp/; the old wrapper only added the
# project root, which made "backend.app" an unimportable module.)
WEBAPP_DIR = PROJECT_ROOT / "webapp"
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

# Optionally add src directory if needed by backend code (some imports may rely on it).
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, log_level="warning")
