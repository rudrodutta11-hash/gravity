#!/usr/bin/env python3
"""Scan a local directory for paired tracking files and register them."""

from __future__ import annotations

import argparse

from src.catalogue import register_scanned_matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--catalogue", default="data/catalogue.csv")
    args = parser.parse_args()
    catalogue = register_scanned_matches(args.directory, args.catalogue)
    print(f"Catalogue now contains {len(catalogue)} entries: {args.catalogue}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
