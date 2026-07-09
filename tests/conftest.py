"""Make the ``ss`` package importable when running pytest from the repo root."""

import pathlib
import sys

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
