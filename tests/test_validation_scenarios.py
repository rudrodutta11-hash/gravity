"""Regression checks for the formal synthetic validation suite."""

from src.synthetic_validation import run_synthetic_validation


def test_formal_synthetic_validation_suite_passes() -> None:
    run = run_synthetic_validation()
    failed = run.assertions.loc[~run.assertions["passed"], "assertion"].tolist()
    assert run.passed, failed


def test_all_twelve_required_scenarios_are_present() -> None:
    run = run_synthetic_validation()
    assert len(run.table) == 12
    assert run.table["scenario"].nunique() == 12
