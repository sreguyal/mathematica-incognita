"""Reproduce Table 3 from the saved theory filters and bounded rewrites."""

from common import read_json, study_paths, write_csv


def main():
    data, output = study_paths(__doc__)
    selection = data / "future-utility" / "selection"
    axioms = read_json(selection / "theory-selection-1953-20260921.json")["counts"]
    rewrites = read_json(selection / "bounded-rewrites-size11-selected-20260921.json")["counts"]
    stages = (
        ("Initial theories", axioms["raw"]),
        ("Operation mirroring", axioms["deduplicated"]),
        ("Axiom independence", axioms["independent"]),
        ("Nonassociativity", axioms["nonassociative"]),
        ("Consequence count", rewrites["source_survivors"] - rewrites["too_few_nontrivial_consequences"]),
        ("Consequence distance", rewrites["selected"]),
    )
    path = output / "future-utility" / "selection" / "table-3.csv"
    write_csv(path, (dict(stage=stage, theories=count) for stage, count in stages))
    print(f"Table 3 saved to {path}")


if __name__ == "__main__":
    main()
