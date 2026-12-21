"""Run the reproducible local mosaic experiment."""

import argparse
from pathlib import Path

from .run import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/mosaic.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "portable", "wsl", "bwrap"), default="auto")
    parser.add_argument("--stage", choices=("pilot", "test", "all"), default="all")
    args = parser.parse_args()
    run(args.plan, args.out, backend=args.backend, stage=args.stage)


if __name__ == "__main__":
    main()
