"""Reproduce the supplement's checker-query usefulness plot and label shares."""

from collections import Counter, defaultdict
from fractions import Fraction

from common import MODELS, jsonl_rows, study_paths, write_csv
from plotting import plt, save_figure

from equational.experiments_diversity.render_usefulness import LABELS


TABLE_MODELS = ("anthropic/claude-sonnet-5", "z-ai/glm-5.3", "openai/gpt-5.6-sol")
BANDS = ((1, "1"), (2, "2"), (4, "3–4"), (9, "5–9"),
         (19, "10–19"), (49, "20–49"), (60, "50–60"))
PALETTE = {
    "advance": ("#0072B2", "white"),
    "useful check": ("#9DD5F5", "#182632"),
    "tentative probe": ("#9DDCC6", "#182632"),
    "redundant": ("#C5B3E4", "#182632"),
    "misformulated": ("#A6A6A6", "#182632"),
    "insufficient context": ("#474747", "white"),
}


def label_shares(path):
    counts = defaultdict(Counter)
    for row in jsonl_rows(path):
        band = next(name for limit, name in BANDS if row["frequency"] <= limit)
        counts[row["model"], band, row["theory_id"]][row["decision"]["label"]] += 1

    theories = sorted({theory for _, _, theory in counts})
    matched = {band: [theory for theory in theories
                      if all(counts.get((model, band, theory)) for model in TABLE_MODELS)]
               for _, band in BANDS}
    if not any(matched.values()):
        raise ValueError("No frequency band has a theory with judgments for all three models")
    for model in TABLE_MODELS:
        for _, band in BANDS:
            cells = [counts[model, band, theory] for theory in matched[band]]
            if not cells:
                continue
            # Average over the theories with cases for every model in this band.
            totals = [sum(cell.values()) for cell in cells]
            for label in LABELS:
                numerators = [cell[label] for cell in cells]
                shares = [Fraction(n, total) for n, total in zip(numerators, totals)]
                yield dict(model=model, frequency_band=band, label=label, theories=len(cells),
                           total_judged_statements=sum(totals), total_label_count=sum(numerators),
                           mean_share=float(sum(shares) / len(cells)))


def plot(rows):
    shares = {(r["model"], r["frequency_band"], r["label"]): 100 * r["mean_share"] for r in rows}
    counts = {(r["model"], r["frequency_band"]): r["total_judged_statements"] for r in rows}
    available_bands = {r["frequency_band"] for r in rows}
    bands = [name for _, name in BANDS if name in available_bands]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(15, 6))
    fig.subplots_adjust(left=.065, right=.99, top=.85, bottom=.27, wspace=.07)
    for ax, (model, title) in zip(axes, MODELS.items()):
        bottom = [0.] * len(bands)
        for label in LABELS:
            color, text_color = PALETTE[label]
            heights = [shares[model, band, label] for band in bands]
            bars = ax.bar(bands, heights, bottom=bottom, width=.79, color=color, label=label)
            ax.bar_label(bars, labels=[f"{h:.0f}%" if h >= 13 else "" for h in heights],
                         label_type="center", color=text_color, fontsize=9)
            bottom = [b + h for b, h in zip(bottom, heights)]
        ticks = [f"{band}\nn={counts[model, band]}" for band in bands]
        ax.set_xticks(range(len(bands)), ticks)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 25), [f"{percent}%" for percent in range(0, 101, 25)])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#ddd", linewidth=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=5)
    axes[0].set_ylabel("Mean share of statements")
    fig.suptitle("Query usefulness by frequency", y=.965, fontsize=19, fontweight="bold")
    fig.text(.5, .135, "Runs containing the statement (equal theory weight)", ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .018), ncol=6, frameon=False)
    return fig


def main():
    data, output = study_paths(__doc__)
    study = "supplement/query-usefulness"
    judgments = data / study / "full-run/judgments.jsonl"
    if not (judgments.is_file() or judgments.with_suffix(".jsonl.gz").is_file()):
        judgments = data / study / "judgments.jsonl"
    rows = list(label_shares(judgments))
    folder = output / study
    write_csv(folder / "label-shares.csv", rows)
    save_figure(plot(rows), folder / "figure.png")
    print(f"Query usefulness plot saved to {folder}")


if __name__ == "__main__":
    main()
