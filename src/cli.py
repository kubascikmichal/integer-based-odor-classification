"""``odorclf`` command-line interface.

Subcommands::

    odorclf demo-data                    generate synthetic logs and datasets
    odorclf parse-logs LOG... -o OUT     LP-enose serial logs -> firmware-feature dataset
    odorclf train --data FILE            train, compare and report
    odorclf evaluate [--run DIR]         re-evaluate a run
    odorclf export [--run DIR]           write a deployment bundle (LP-enose header by default)
    odorclf predict VALUES...            classify with an exported bundle
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from odorclf import __version__
from odorclf.utils import configure_logging


def _demo_data(argv: Sequence[str]) -> int:
    from odorclf.synthetic import build_demo_data

    parser = argparse.ArgumentParser(prog="odorclf demo-data", description="Generate synthetic demo data.")
    parser.add_argument("--root", default=".", help="project root to write data/ into")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    for name, path in build_demo_data(args.root, args.seed).items():
        print(f"{name:18s} {path}")
    return 0


def _parse_logs(argv: Sequence[str]) -> int:
    from odorclf.dataset import save_dataset
    from odorclf.lp_enose import logs_to_dataset

    parser = argparse.ArgumentParser(
        prog="odorclf parse-logs", description="Convert LP-enose LOGGING-mode captures into a training dataset."
    )
    parser.add_argument("logs", nargs="+", help="captured `idf.py monitor` output files")
    parser.add_argument("-o", "--output", required=True, help="output .csv or .parquet")
    parser.add_argument("--negative-class", default="fresh")
    parser.add_argument("--baseline-update", choices=("label", "all", "none"), default="label")
    args = parser.parse_args(argv)
    df = logs_to_dataset(args.logs, args.negative_class, args.baseline_update)
    path = save_dataset(df, args.output)
    counts = df["label"].value_counts().to_dict()
    print(f"wrote {len(df)} rows ({counts}) to {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch to a subcommand."""
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {
        "demo-data": _demo_data,
        "parse-logs": _parse_logs,
        "train": lambda a: __import__("odorclf.train", fromlist=["main"]).main(a),
        "evaluate": lambda a: __import__("odorclf.evaluate", fromlist=["main"]).main(a),
        "export": lambda a: __import__("odorclf.export", fromlist=["main"]).main(a),
        "predict": lambda a: __import__("odorclf.inference", fromlist=["main"]).main(a),
    }
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if args[0] == "--version":
        print(f"odorclf {__version__}")
        return 0
    if args[0] not in commands:
        print(f"unknown command {args[0]!r}; choose from {', '.join(commands)}", file=sys.stderr)
        return 2
    configure_logging()
    return int(commands[args[0]](args[1:]))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
