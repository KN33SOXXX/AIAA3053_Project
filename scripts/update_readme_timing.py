"""Update legacy timing text in the README."""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_README_PATH = Path("path/to/your/README.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch timing wording in a README file.")
    parser.add_argument("--readme", type=Path, default=DEFAULT_README_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = args.readme.read_text(encoding="utf-8")
    old_env = "- Time periods: morning peak, lunch, evening peak, dinner."
    new_env = (
        "- Time periods: morning peak, lunch, evening peak, dinner.\n"
        "- Episode steps: 96 steps per day (episode), representing 15-minute intervals "
        "(1440 min / 96 = 15 min)."
    )
    args.readme.write_text(text.replace(old_env, new_env), encoding="utf-8")


if __name__ == "__main__":
    main()
