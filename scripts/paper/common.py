"""Read the published data and write derived tables."""

from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path


DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data"
MODELS = {
    "openai/gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic/claude-sonnet-5": "Sonnet 5",
    "z-ai/glm-5.3": "GLM-5.3",
}
RESAMPLES = 10_000
SEED = 0


def study_paths(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="analysis export directory")
    parser.add_argument("--output", type=Path, required=True, help="directory for generated files")
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    if not (data / "manifest.json").is_file():
        parser.error(f"analysis export manifest missing from {data}")
    if output.is_relative_to(data):
        parser.error("choose an output directory outside the analysis export")
    return data, output


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def jsonl_rows(path):
    if path.is_file():
        stream = path.open(encoding="utf-8")
    else:
        stream = gzip.open(path.with_suffix(".jsonl.gz"), "rt", encoding="utf-8")
    with stream:
        yield from map(json.loads, stream)


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
