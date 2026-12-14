"""Save publication figures with a headless Matplotlib backend."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(figure)
