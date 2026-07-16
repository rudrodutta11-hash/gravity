"""Run the six-player visual audit on one complete SkillCorner match."""

from __future__ import annotations

import argparse

from src.match_validation import run_complete_match_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--match-id", default="2017461")
    parser.add_argument("--output", default="validation/match_2017461")
    parser.add_argument("--no-animations", action="store_true")
    args = parser.parse_args()
    ranking = run_complete_match_audit(
        args.data_root,
        args.match_id,
        args.output,
        create_animations=not args.no_animations,
    )
    print(f"Complete match audit written to {args.output}")
    print(ranking[["player", "raw_gravity_per_involvement", "data_confidence"]].to_string(index=False))


if __name__ == "__main__":
    main()
