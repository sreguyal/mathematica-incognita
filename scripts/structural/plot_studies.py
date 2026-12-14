"""Plot completed study runs, retaining coverage and source provenance."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from equational.evaluation.completion_curves import load_runs, write_completion_plots
from equational.evaluation.completion_heatmaps import write_completion_heatmaps
from equational.persistence import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory for this snapshot")
    by_model = defaultdict(list)
    coverage = defaultdict(set)
    included, excluded = [], []
    for study in args.studies:
        registry = json.loads((study / "study.json").read_text())
        for theory in registry["theories"]:
            for model in registry["models"]:
                path = study / "theories" / theory["name"] / model["slug"] / "run.json"
                data = json.loads(path.read_text()) if path.exists() else {}
                row = {"path": str(path.resolve()), "model": model["model"],
                       "theory": theory["name"], "status": data.get("status", "not_started")}
                if row["status"] != "completed":
                    excluded.append(row)
                    continue
                if set(data["plan"]["receivers"]) != {model["model"]}:
                    raise ValueError(f"expected one registered receiver in {path}")
                by_model[model["model"]].append(path)
                coverage[model["model"]].add(theory["id"])
                included.append(row)
    if not by_model:
        parser.error("no completed runs")
    shared = set.intersection(*coverage.values())
    panels = {model.replace("/", "--"): paths for model, paths in by_model.items()}
    if shared:
        panels["shared-theories"] = [Path(row["path"]) for row in included
            if {t["id"] for t in json.loads(Path(row["path"]).read_text())["theories"]} <= shared]
    # Validate every panel before writing any plots or silently pooling repeats.
    for paths in panels.values():
        load_runs(paths)
    args.output.mkdir(parents=True)
    write_json(args.output / "manifest.json", {
        "studies": [str(p.resolve()) for p in args.studies],
        "included": included, "excluded": excluded,
        "theories_per_model": {m: len(ts) for m, ts in coverage.items()},
        "shared_theories": sorted(shared),
        "panels": {name: [str(p.resolve()) for p in paths] for name, paths in panels.items()},
    })
    for name, paths in panels.items():
        print(f"Plotting {name}: {len(paths)} completed runs", flush=True)
        write_completion_plots(paths, output=args.output / name / "completion-curves")
        write_completion_heatmaps(paths, output=args.output / name / "heatmaps")
    print(args.output)


if __name__ == "__main__":
    main()
