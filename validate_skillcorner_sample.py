"""Run the resumable 10-match Football Gravity calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.calibration import CalibrationThresholds, run_multi_match_calibration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="validation/calibration")
    parser.add_argument("--minimum-total-minutes", type=float, default=55.0)
    parser.add_argument("--minimum-eligible-minutes", type=float, default=5.0)
    parser.add_argument("--minimum-involvements", type=int, default=10)
    args = parser.parse_args()
    matches = json.loads((Path(args.data_root) / "matches.json").read_text()) if (Path(args.data_root) / "matches.json").exists() else json.loads(Path("data/skillcorner/matches.json").read_text())
    match_ids = [str(match["id"]) for match in matches]
    thresholds = CalibrationThresholds(
        minimum_total_minutes=args.minimum_total_minutes,
        minimum_eligible_attacking_minutes=args.minimum_eligible_minutes,
        minimum_involvements=args.minimum_involvements,
    )
    ranking = run_multi_match_calibration(
        args.data_root,
        match_ids,
        args.output,
        thresholds=thresholds,
    )
    print(f"Calibration complete: {len(ranking)} qualifying players")
    print(f"Report: {Path(args.output) / 'calibration_report.md'}")


if __name__ == "__main__":
    main()
