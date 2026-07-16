"""Utilities for creating and scanning a local data catalogue."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


CATALOGUE_COLUMNS = [
    "match_id",
    "match_date",
    "competition",
    "season",
    "home_team",
    "away_team",
    "data_type",
    "home_tracking_path",
    "away_tracking_path",
    "events_path",
    "video_path",
    "player_metadata_path",
    "coordinate_format",
    "notes",
]


def _pair_key(path: Path) -> str:
    return re.sub(r"home|away", "team", path.stem.casefold())


def scan_tracking_directory(directory: str | Path) -> pd.DataFrame:
    """Find filename-paired home/away tracking CSVs without web access."""

    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    tracking = [
        path
        for path in root.rglob("*.csv")
        if "tracking" in path.name.casefold()
    ]
    homes = { _pair_key(path): path for path in tracking if "home" in path.name.casefold() }
    aways = { _pair_key(path): path for path in tracking if "away" in path.name.casefold() }
    rows = []
    for index, key in enumerate(sorted(homes.keys() & aways.keys()), start=1):
        rows.append(
            {
                "match_id": f"local_tracking_{index}",
                "match_date": "",
                "competition": "",
                "season": "",
                "home_team": "home",
                "away_team": "away",
                "data_type": "continuous_tracking",
                "home_tracking_path": str(homes[key]),
                "away_tracking_path": str(aways[key]),
                "events_path": "",
                "video_path": "",
                "player_metadata_path": "",
                "coordinate_format": "auto",
                "notes": "Auto-discovered locally; add match and player metadata manually",
            }
        )
    return pd.DataFrame(rows, columns=CATALOGUE_COLUMNS)


def register_scanned_matches(
    directory: str | Path,
    catalogue_path: str | Path = "data/catalogue.csv",
) -> pd.DataFrame:
    """Append newly scanned local tracking pairs to a catalogue CSV."""

    scanned = scan_tracking_directory(directory)
    destination = Path(catalogue_path).expanduser()
    if destination.exists():
        existing = pd.read_csv(destination, dtype=str).fillna("")
    else:
        existing = pd.DataFrame(columns=CATALOGUE_COLUMNS)
    combined = pd.concat([existing, scanned], ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["home_tracking_path", "away_tracking_path"], keep="first"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(destination, index=False)
    return combined
