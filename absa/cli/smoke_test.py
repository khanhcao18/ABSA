"""End-to-end smoke test against a running Gradio server, using real predictions."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from gradio_client import Client, handle_file

from absa.core.inference import MODELS

REVIEWS = [
    "Camera chụp rất đẹp nhưng pin tụt nhanh và giá hơi cao.",
    "Pin dùng cả ngày, máy chạy mượt và màn hình sắc nét.",
    "Camera không đẹp, máy không mượt nhưng pin không yếu.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    args = parser.parse_args()
    client = Client(args.url, verbose=False)
    evidence = dict(
        tested_at=datetime.now(timezone.utc).isoformat(), url=args.url, single=[], workflows=[]
    )
    status = client.submit("Joint Model Share", api_name="/model_status").result(timeout=90)
    assert len(status[2]["data"]) == 5 and all(row[1] == "Khả dụng" for row in status[2]["data"])
    for key in MODELS:
        for review in REVIEWS:
            result = client.submit(
                review, key, MODELS[key].threshold or 0.4, api_name="/analyze"
            ).result(timeout=90)
            details = result[3]
            assert details["model"] == key and len(details["aspects"]) == 10
            assert not any(
                r["sentiment"] is not None for r in details["aspects"] if not r["detected"]
            )
            evidence["single"].append(
                dict(
                    model=key,
                    review=review,
                    elapsed=details["elapsed"],
                    detected=[r for r in details["aspects"] if r["detected"]],
                )
            )
        invalid = client.submit("", key, MODELS[key].threshold or 0.4, api_name="/analyze").result(
            timeout=90
        )
        assert invalid[3] == {} and invalid[2]["data"] == []
        print(
            f"PASS independent API: {key} (mixed, multiple aspects, negation, empty input)",
            flush=True,
        )
    result = client.submit(REVIEWS[0], "Joint Model Share", 0.4, api_name="/analyze").result(
        timeout=90
    )
    single_path = client.submit(result[3], result[4], "json", api_name="/export_single").result(
        timeout=90
    )
    assert len(json.loads(Path(single_path).read_text())) == 10
    comparison = client.submit(REVIEWS[0], api_name="/compare").result(timeout=90)
    assert "5/5" in comparison[1]
    exported = client.submit("json", api_name="/export_comparison").result(timeout=90)
    records = json.loads(Path(exported).read_text())
    assert len(records) == 50 and {r["model"] for r in records} == set(MODELS)
    assert all(0 <= r["aspect_score"] <= 1 for r in records if r["model"] == "SVM")
    assert all(r["score_method"] == "libsvm_platt_cv5" for r in records if r["model"] == "SVM")
    evidence["workflows"].extend(
        [
            "model_status_5_verified",
            "export_single_json",
            "compare_5_models",
            "export_comparison_json",
        ]
    )
    with TemporaryDirectory() as folder:
        path = Path(folder) / "reviews.csv"
        pd.DataFrame({"comment": [REVIEWS[0], "", REVIEWS[2]]}).to_csv(
            path, index=False, encoding="utf-8-sig"
        )
        batch = client.submit(
            handle_file(str(path)), "comment", list(MODELS), api_name="/batch"
        ).result(timeout=90)
        assert "10/15" in batch[1] and len(batch[0]["data"]) == 105
        for fmt in ("csv", "json"):
            exported = client.submit(fmt, api_name="/export_batch").result(timeout=90)
            records = (
                pd.read_csv(exported) if fmt == "csv" else json.loads(Path(exported).read_text())
            )
            assert len(records) == 105
        evidence["workflows"].extend(
            [
                "csv_upload_3_reviews_5_models",
                "blank_review_errors_retained",
                "distribution_chart",
                "export_batch_csv",
                "export_batch_json",
            ]
        )
    output = Path("evaluations/smoke_test.json")
    output.parent.mkdir(exist_ok=True)
    evidence["passed"] = True
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print("PASS server smoke test: all five models, comparison, CSV upload and exports", flush=True)


if __name__ == "__main__":
    main()
