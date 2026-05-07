"""Update legacy timing text in the presentation markdown."""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_PRESENTATION_PATH = Path("path/to/your/presentation_8min.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch timing wording in a presentation markdown file.")
    parser.add_argument("--presentation", type=Path, default=DEFAULT_PRESENTATION_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = args.presentation.read_text(encoding="utf-8")
    text = text.replace(
        "- 默认 20 辆出租车，96 个 step",
        "- 默认 20 辆出租车，每天 96 个 step（按现实中 15 分钟/step 切分）",
    )
    text = text.replace(
        "每个 episode 表示一天，一天包含 96 个调度 step。",
        "每个 episode 表示一天。一天被划分为 96 个调度 step，相当于现实中的每 15 分钟执行一次调度决策，以捕捉需求潮汐变化。",
    )
    args.presentation.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
