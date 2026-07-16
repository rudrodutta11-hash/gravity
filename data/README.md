# Local data directory

Raw provider data is deliberately excluded from version control.

To download the public SkillCorner files for the official demo:

```bash
./scripts/fetch_demo_data.sh
```

This creates `data/skillcorner/matches/2015213/` locally. The directory is ignored by Git.

The small `catalogue.csv`, `player_metadata.csv`, and synthetic CSVs are software fixtures, not professional tracking data.

For other providers, keep raw files outside the repository or under an ignored directory and pass their location explicitly to the command line.

