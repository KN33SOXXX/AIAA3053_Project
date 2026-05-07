"""Update legacy presentation metric values.

This helper is intentionally path-agnostic. Pass the target file explicitly or
replace the default placeholder with your local path.
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_PRESENTATION_PATH = Path("path/to/your/presentation_8min.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch metric values in a presentation markdown file.")
    parser.add_argument("--presentation", type=Path, default=DEFAULT_PRESENTATION_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = args.presentation.read_text(encoding="utf-8")

    replacements = {
        "| Random Dispatch | 27203.6 | 0.352 | 0.553 |": "| Random Dispatch | 26443.6 | 0.352 | 0.553 |",
        "| Stay | 25828.8 | 0.282 | 0.640 |": "| Stay | 25068.8 | 0.282 | 0.640 |",
        "| Greedy Demand | 19242.1 | 0.222 | 0.717 |": "| Greedy Demand | 18482.1 | 0.222 | 0.717 |",
        "| SARSA n=1 | 32778.1 | 0.398 | 0.492 |": "| SARSA n=1 | 29487.8 | 0.381 | 0.516 |",
        "| Q-learning | 28154.7 | 0.357 | 0.546 |": "| Q-learning | 25730.7 | 0.333 | 0.578 |",
        "32778": "29488",
        "5575": "3044",
        "4623": "3757",
        "0.398": "0.381",
        "0.492": "0.516",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    args.presentation.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
