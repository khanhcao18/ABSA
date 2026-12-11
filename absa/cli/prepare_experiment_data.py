"""Create explicitly derived Train/Dev copies without modifying the original data."""

import argparse
import json
from pathlib import Path

from training.data import derive_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("datasets/UIT-ViSFD/Train.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-fraction", type=float, default=0.125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke", action="store_true", help="Write at most 400 Train / 16 Dev real reviews"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            derive_splits(args.train, args.output, args.dev_fraction, args.seed, args.smoke),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
