#!/usr/bin/env python3
"""Run the defensive-resource and teammate-space validation experiment."""

from __future__ import annotations

import argparse
import json

from src.space_creation_validation import (
    SpaceCreationValidationConfig,
    run_space_creation_experiment,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Test whether existing Football Gravity involvements are associated "
            "with defender reallocation and teammate-space creation."
        )
    )
    parser.add_argument("--data-root", required=True, help="Local SkillCorner Open Data root")
    parser.add_argument(
        "--performances",
        default="results/player_match_performances.csv",
        help="Qualifying player-match performance table",
    )
    parser.add_argument("--output", default="validation/space_creation")
    parser.add_argument("--bootstrap-iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260717)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.bootstrap_iterations < 100:
        raise SystemExit("--bootstrap-iterations must be at least 100")
    config = SpaceCreationValidationConfig(
        bootstrap_iterations=args.bootstrap_iterations,
        random_seed=args.seed,
    )
    result = run_space_creation_experiment(
        args.data_root,
        args.performances,
        args.output,
        config,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
