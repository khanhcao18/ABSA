"""Current storage paths and read-only translation of paths in historical run metadata."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "data/datasets"
ARTIFACTS_DIR = ROOT / "data/artifacts"
CHECKPOINT_DIR = ARTIFACTS_DIR / "neural"
EVALUATIONS_DIR = ROOT / "experiments/evaluations"
TOOLS_DIR = ROOT / "tools"
ARCHIVE_DIR = TOOLS_DIR / "archive"
LEGACY_LAYOUT = {
    "datasets": "data/datasets",
    "artifacts": "data/artifacts",
    "evaluations": "experiments/evaluations",
    "training": "absa/training",
    "transformer_absa": "absa/transformer_absa",
    "experiment01": "absa/experiment01",
    "tests": "tools/tests",
    "scripts": "tools/scripts",
    "requirements": "tools/requirements",
    "archive": "tools/archive",
}


def resolve_path(value, root=None):
    """Translate old project-relative paths; leave external absolute paths intact."""
    root = Path(ROOT if root is None else root).resolve()
    value = Path(value).expanduser()
    if value.is_absolute():
        try:
            relative = value.relative_to(root)
        except ValueError:
            # Saved runs may retain the checkout's former name after a rename.
            relative = None
            if root == ROOT and not value.exists():
                for marker in ("/github/ABSA/", "/github/deploy-with-gradio/"):
                    if marker in str(value):
                        relative = Path(str(value).split(marker, 1)[1])
                        break
            if relative is None:
                return value
    else:
        relative = value
    if relative.parts and relative.parts[0] in LEGACY_LAYOUT:
        return root / LEGACY_LAYOUT[relative.parts[0]] / Path(*relative.parts[1:])
    return root / relative


def historical_source_matches(relative, expected, root):
    """Verify immutable historical Python source, never substitute datasets or weights."""
    if Path(root).resolve() != ROOT or Path(relative).suffix != ".py":
        return False
    snapshot = ARCHIVE_DIR / "source_snapshots.zip"
    if not snapshot.is_file():
        return False
    with zipfile.ZipFile(snapshot) as archive:
        manifest = json.loads(archive.read("MANIFEST.json"))
        if manifest.get(str(relative)) != expected:
            return False
        payload = archive.read(f"sources/{expected}.py")
        return hashlib.sha256(payload).hexdigest() == expected
