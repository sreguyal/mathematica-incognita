"""Command-line entry point for catalogue selection."""

import argparse
import json

from equational.persistence import write_json
from equational.theories.selection.main import SelectionSettings, select_catalogue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--solver-timeout-ms", type=int, default=10_000)
    parser.add_argument("--vampire-timeout-seconds", type=int, default=3)
    args = parser.parse_args()
    result = select_catalogue(
        settings=SelectionSettings(args.solver_timeout_ms, args.vampire_timeout_seconds),
        progress=lambda message: print(message, flush=True),
    )
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
