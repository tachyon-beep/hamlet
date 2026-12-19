"""Migrate Townlet 0.2.0 configuration files to a new 0.2.1 directory."""

import argparse
from pathlib import Path

from . import migrate, migrate_4_to_5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-schema", choices=("4",), help="only convert schema 4 packs to schema 5")
    parser.add_argument("source", type=Path, help="original pack or directory of packs")
    parser.add_argument("destination", type=Path, help="new directory outside the source tree")
    args = parser.parse_args()
    try:
        convert = migrate_4_to_5 if args.from_schema == "4" else migrate
        convert(args.source, args.destination)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Migrated configurations to {args.destination}. Validate each pack before training.")


if __name__ == "__main__":
    main()
