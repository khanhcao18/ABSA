"""Use the existing verified result importer for a Colab result archive."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(
        str(Path(__file__).resolve().parents[1] / "kaggle/import_results.py"), run_name="__main__"
    )
