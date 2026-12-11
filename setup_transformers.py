"""Install only official VnCoreNLP word-segmentation assets; model encoders load on demand."""

import argparse
import urllib.request
from pathlib import Path

from training.data import sha256
from transformer_absa.common import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmenter", action="store_true")
    parser.add_argument("--vncorenlp-dir", default=str(ROOT / "cache/vncorenlp"))
    args = parser.parse_args()
    if args.segmenter:
        root = Path(args.vncorenlp_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        files = [
            "VnCoreNLP-1.2.jar",
            "models/wordsegmenter/vi-vocab",
            "models/wordsegmenter/wordsegmenter.rdr",
        ]
        assets = {}
        for relative in files:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            url = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/" + relative
            if not path.exists():
                print("Downloading official wseg asset:", relative, flush=True)
                temporary = path.with_suffix(path.suffix + ".part")
                with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as out:
                    while block := source.read(1024 * 1024):
                        out.write(block)
                temporary.replace(path)
            assets[relative] = dict(url=url, sha256=sha256(path), bytes=path.stat().st_size)
        manifest = root / "assets.json"
        if manifest.exists():
            import json

            if json.loads(manifest.read_text())["assets"] != assets:
                raise ValueError(
                    "Existing segmentation assets changed; preserve the previous preprocessing version"
                )
        write_json(
            manifest,
            dict(
                tool="VnCoreNLP 1.2; wseg only",
                source="https://github.com/vncorenlp/VnCoreNLP",
                assets=assets,
            ),
        )
        print("Segmenter ready:", root)
    else:
        parser.error("Choose --segmenter")


if __name__ == "__main__":
    main()
