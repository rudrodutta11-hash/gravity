"""Compare tracking coverage across all local SkillCorner matches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.quality_scan import scan_all_matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--catalogue", default="data/skillcorner/matches.json")
    parser.add_argument("--output", default="validation/match_quality_comparison.csv")
    args = parser.parse_args()
    catalogue = json.loads(Path(args.catalogue).read_text(encoding="utf-8"))
    table = scan_all_matches(args.data_root, [str(row["id"]) for row in catalogue], args.output)
    print(table[["quality_rank", "match_id", "home_team", "away_team", "quality_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
