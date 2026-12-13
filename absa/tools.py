"""Read or restore optional LOCAL sources without replacing an edited file."""

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

from absa.paths import ROOT, resolve_path

ARCHIVE = ROOT / "tools/archive/optional_tools.zip"


def source_bytes(relative):
    """Read a loose source or its checked, byte-identical archived copy."""
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Expected a repository-relative source path")
    loose = resolve_path(str(name), ROOT)
    if loose.is_file():
        return loose.read_bytes()
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read("ARCHIVE_MANIFEST.json"))["files"]
        payload = archive.read(str(name))
        if hashlib.sha256(payload).hexdigest() != manifest[str(name)]:
            raise ValueError(f"Archived source changed: {name}")
        return payload


def restore_optional(destination=ROOT):
    """Preflight every member and conflict before restoring any optional file."""
    destination = Path(destination).resolve()
    pending = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read("ARCHIVE_MANIFEST.json"))["files"]
        for relative, expected in manifest.items():
            name = PurePosixPath(relative)
            target = (destination / str(name)).resolve()
            if name.is_absolute() or ".." in name.parts or not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive member: {relative}")
            payload = archive.read(relative)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Archived source changed: {relative}")
            parent = target.parent
            while True:
                if parent.exists() and not parent.is_dir():
                    raise ValueError(f"Refusing to restore through a non-directory: {parent}")
                if parent == destination:
                    break
                parent = parent.parent
            if target.exists():
                if not target.is_file() or target.read_bytes() != payload:
                    raise ValueError(f"Refusing to overwrite an existing file: {relative}")
            else:
                pending.append((target, payload))
    for target, payload in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return len(pending)
