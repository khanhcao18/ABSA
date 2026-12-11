"""Reuse the existing portable exporter, adding only Colab orchestration/notebooks."""

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from kaggle.build_export import build, digest  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        export, _ = build(temporary / "export", temporary / "base.zip")
        shutil.rmtree(export / "notebooks")
        (export / "README_KAGGLE.md").unlink()
        (export / "requirements-kaggle.txt").rename(export / "requirements-colab.txt")
        for source, target in [
            ("colab/colab_support.py", "colab_support.py"),
            ("colab/README.md", "README_COLAB.md"),
        ]:
            shutil.copyfile(REPO / source, export / target)
        (export / "notebooks").mkdir()
        for file in (REPO / "colab").glob("train_*.ipynb"):
            shutil.copyfile(file, export / "notebooks" / file.name)
        notices = json.loads((export / "TRANSFER_NOTICES.json").read_text())
        notices["dataset"]["terms"] = notices["dataset"]["terms"].replace(
            "a PRIVATE Kaggle Dataset", "a private Google Drive folder"
        )
        (export / "TRANSFER_NOTICES.json").write_text(json.dumps(notices, indent=2) + "\n")
        provenance = json.loads((export / "EXPORT_PROVENANCE.json").read_text())
        records = provenance["files"]
        records.pop("README_KAGGLE.md", None)
        records["requirements-colab.txt"] = records.pop("requirements-kaggle.txt")
        for source, target in [
            ("colab/colab_support.py", "colab_support.py"),
            ("colab/README.md", "README_COLAB.md"),
            *(
                (str(p.relative_to(REPO)), "notebooks/" + p.name)
                for p in (REPO / "colab").glob("train_*.ipynb")
            ),
        ]:
            records[target] = dict(
                source=source, source_sha256=digest(REPO / source), portable_metadata_rewrite=False
            )
        provenance["colab"] = dict(
            repository="/content/ABSA",
            github="https://github.com/khanhcao18/ABSA.git",
            outputs="Google Drive/ABSA_Experiment1B",
            resume="completed-epoch boundaries; new attempt; previous best protected until last checkpoint commits",
        )
        (export / "EXPORT_PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
        files = {
            str(p.relative_to(export)): digest(p)
            for p in export.rglob("*")
            if p.is_file() and p.name != "PACKAGE_MANIFEST.json"
        }
        (export / "PACKAGE_MANIFEST.json").write_text(
            json.dumps(dict(schema_version=1, files=files), indent=2) + "\n"
        )
        archive = REPO / "exports/absa_colab.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for file in sorted(export.rglob("*")):
                if file.is_file():
                    z.write(file, str(file.relative_to(export)))
        print(
            json.dumps(
                dict(
                    archive=str(archive),
                    bytes=archive.stat().st_size,
                    sha256=digest(archive),
                    files=len(files) + 1,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
