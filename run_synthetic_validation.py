"""Run the deterministic Football Gravity behavioural validation suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.synthetic_validation import run_synthetic_validation, write_synthetic_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="validation/synthetic")
    args = parser.parse_args()
    run = run_synthetic_validation()
    destination = Path(args.output)
    write_synthetic_report(run, destination)
    print(f"Synthetic validation: {'PASS' if run.passed else 'FAIL'}")
    print(f"Assertions passed: {int(run.assertions['passed'].sum())}/{len(run.assertions)}")
    print(f"Report: {destination / 'synthetic_validation_report.md'}")
    return 0 if run.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
