"""Run sensitivity and extreme-player exports after baseline calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.calibration_review import export_extreme_player_examples, run_parameter_sensitivity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--calibration", default="validation/calibration")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-extremes", action="store_true")
    args = parser.parse_args()
    root = Path(args.calibration)
    ranking = pd.read_csv(root / "player_ranking.csv", dtype={"match_id": str, "player_id": str})
    if not args.skip_sensitivity:
        run_parameter_sensitivity(args.data_root, ranking, root / "sensitivity")
    if not args.skip_extremes:
        export_extreme_player_examples(args.data_root, ranking, root / "extremes")
    print(f"Calibration review exports written under {root}")


if __name__ == "__main__":
    main()
