"""Common local commands; optional legacy commands remain importable from the archive."""

from pathlib import Path

_optional = Path(__file__).resolve().parents[2] / "tools/archive/optional_tools.zip"
if _optional.is_file():
    __path__.append(str(_optional / "absa/cli"))
