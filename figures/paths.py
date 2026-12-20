"""All data paths are relative to this distribution."""

import os
from pathlib import Path

SUMMARY = Path(__file__).resolve().parent.parent / "data" / "summary"
OUTPUT = Path(os.environ.get("RB_FIGURES", "outputs/figures"))
OUTPUT.mkdir(parents=True, exist_ok=True)
