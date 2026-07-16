#!/usr/bin/env python3
"""Generate a tiny Metrica-style tracking pair for an end-to-end smoke test."""

from __future__ import annotations

import csv
from pathlib import Path


def _write_team(path: Path, team: str, players: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    top = ["", "", ""]
    numbers = ["", "", ""]
    header = ["Period", "Frame", "Time [s]"]
    for player in players:
        top.extend([team.title(), ""])
        numbers.extend([player.removeprefix("Player"), ""])
        header.extend([player, f"Unnamed: {len(header) + 1}"])
    top.extend(["Ball", ""])
    numbers.extend(["", ""])
    header.extend(["Ball", f"Unnamed: {len(header) + 1}"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows([top, numbers, header, *rows])


def main() -> None:
    directory = Path(__file__).resolve().parent
    home_rows: list[list[object]] = []
    away_rows: list[list[object]] = []
    frame_count = 80
    for index in range(frame_count):
        time_s = index * 0.04
        progress = index / (frame_count - 1)
        attacker_x = 0.58 + 0.06 * progress
        ball_x = attacker_x + 0.005 if index < 45 else attacker_x + 0.10
        ball_y = 0.50 if index < 45 else 0.56
        home_rows.append(
            [
                1,
                1000 + index,
                f"{time_s:.2f}",
                f"{attacker_x:.6f}",
                "0.500000",
                "0.350000",
                "0.350000",
                "0.080000",
                "0.500000",
                f"{ball_x:.6f}",
                f"{ball_y:.6f}",
            ]
        )
        defender_5_x = "" if 20 <= index <= 22 else "0.680000"
        defender_5_y = "" if 20 <= index <= 22 else f"{0.60 - 0.08 * progress:.6f}"
        away_rows.append(
            [
                1,
                1000 + index,
                f"{time_s:.2f}",
                f"{0.72 - 0.10 * progress:.6f}",
                "0.500000",
                defender_5_x,
                defender_5_y,
                "0.920000",
                "0.500000",
                f"{ball_x:.6f}",
                f"{ball_y:.6f}",
            ]
        )
    _write_team(directory / "synthetic_home.csv", "home", ["Player10", "Player8", "Player1"], home_rows)
    _write_team(directory / "synthetic_away.csv", "away", ["Player4", "Player5", "Player2"], away_rows)
    print(f"Synthetic tracking data written to {directory}")


if __name__ == "__main__":
    main()
