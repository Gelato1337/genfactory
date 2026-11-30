"""Printed knit top: all the work is in the shared garment pipeline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from packs.garment.pipeline import build_garment  # noqa: E402


def build(spec, out):
    return build_garment(spec, out)
