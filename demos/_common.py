"""Shared bootstrap for the demo scripts.

Adds ``src`` to the path, forces a non-interactive matplotlib backend (no
windows pop up), and gives helpers for the figures/ and results directories.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")  # never open a GUI window

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
sys.path.insert(0, str(SRC))
FIGURES.mkdir(parents=True, exist_ok=True)


def savefig(fig, name: str):
    """Save ``fig`` into results/figures and print the path."""
    path = FIGURES / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"  [figure] {path.relative_to(ROOT)}")
    return path


def save_metrics(name: str, metrics: dict):
    """Append/write a JSON metrics file under results/."""
    path = RESULTS / name
    with open(path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"  [metrics] {path.relative_to(ROOT)}")
    return path
