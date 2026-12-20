"""Import the canonical outputs I/O and the E04 GPU backends."""

from importlib import import_module
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E04 = ROOT / "experiments/02_whitebox/atlas"
io = import_module("core.support")


def gpu_module():
    # E04's vLLM worker extension imports e04_gpu by its top-level name.
    e04_dir = str(E04)
    if e04_dir in sys.path:
        sys.path.remove(e04_dir)
    sys.path.insert(0, e04_dir)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(E04), str(ROOT), os.environ.get("PYTHONPATH")))
    )
    return import_module("e04_gpu")
