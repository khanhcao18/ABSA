"""Repository resources, independent of the importing module location."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = ROOT / "artifacts" / "neural"
