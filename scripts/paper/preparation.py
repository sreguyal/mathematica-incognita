"""Reproduce Figure S3, the matched comparison of guide preparation methods."""

from common import study_paths, write_csv
from exam_data import ExamData
from exam_figures import bootstrap_curves, plot_bootstrap
from plotting import save_figure


COLORS = {"baseline": "#596575", "explore": "#2463D3", "derive": "#D6B21F", "cheatsheet": "#CE4146"}
LABELS = ("Baseline", "Explore", "Derive", "Cheatsheet")


def main():
    data, output = study_paths(__doc__)
    runs = ExamData(data).runs("figure-s3")
    theories = len({run.theory_id for run in runs})
    rows = [dict(row, theories=theories, trials=3 * theories)
            for row in bootstrap_curves(runs, tuple(COLORS))]
    folder = output / "supplement" / "preparation"
    write_csv(folder / "bootstrap-intervals.csv", rows)
    save_figure(plot_bootstrap(rows, LABELS, COLORS), folder / "figure.pdf")
    print(f"Figure S3 saved to {folder}")


if __name__ == "__main__":
    main()
