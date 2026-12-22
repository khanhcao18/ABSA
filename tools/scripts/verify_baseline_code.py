"""Verify a shared baseline code snapshot before starting a distributed run."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "experiments/baseline_padding_v2/code_manifest.json"


def verify(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    mismatches = []
    for relative, expected in manifest["files"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            mismatches.append(f"Missing or invalid path: {relative}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            mismatches.append(f"Changed: {relative}")
    if mismatches:
        raise ValueError("Shared baseline code does not match:\n" + "\n".join(mismatches))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        manifest = verify(args.manifest)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(
        f"Verified {manifest['release_id']}: {len(manifest['files'])} files; "
        f"neural padding={manifest['padding_semantics']}; "
        f"training profile={manifest.get('training_profile', 'historical')}.",
    )


if __name__ == "__main__":
    main()
