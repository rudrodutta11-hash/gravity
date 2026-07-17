#!/usr/bin/env python3
"""Run the limited Football Gravity predictive-value experiment."""

from __future__ import annotations

import argparse
import json

from src.predictive_value import PredictiveValueConfig, run_predictive_value_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test whether existing Gravity involvements predict near-term attacking outcomes."
    )
    parser.add_argument("--data-root", required=True, help="Local SkillCorner Open Data root")
    parser.add_argument("--involvements", required=True, help="Qualifying involvement CSV from calibration")
    parser.add_argument("--performances", required=True, help="Qualifying player-match performance CSV")
    parser.add_argument("--output", default="validation/predictive_value")
    parser.add_argument("--horizons", default="3,5,10")
    parser.add_argument("--bootstrap-iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260716)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    horizons = tuple(float(value) for value in args.horizons.split(",") if value.strip())
    if not horizons or any(value <= 0 for value in horizons):
        raise SystemExit("--horizons must contain positive comma-separated seconds")
    if args.bootstrap_iterations < 100:
        raise SystemExit("--bootstrap-iterations must be at least 100")
    config = PredictiveValueConfig(
        horizons_s=horizons,
        bootstrap_iterations=args.bootstrap_iterations,
        random_seed=args.seed,
    )
    summary = run_predictive_value_experiment(
        args.data_root,
        args.involvements,
        args.performances,
        args.output,
        config,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
