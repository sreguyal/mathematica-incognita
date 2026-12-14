# Mathematica Incognita

Code for *Mathematica Incognita: Characterizing Open-Ended Mathematical
Exploration in Language Models*.

## Paper figure/table reproduction

From the repository root, install the locked dependencies with `uv sync --locked`.
The [paper analysis guide](scripts/paper/README.md) lists the scripts for each
figure and table.

The scripts read the bundled [analysis data](data/README.md) by default. Full exploration and answer transcripts will be included soon in a Github release!

## Running experiments

The Python package and command-line tool are both named `equational`.
Run `uv run equational --help` to list the available commands.

See the guides for [theory selection](src/equational/theories/selection/README.md),
[exam construction and evaluation](scripts/structural/README.md), and
[checker diversity](src/equational/experiments_diversity/README.md).

For question certification, put `vampire` on `PATH` or set `VAMPIRE_BIN` to its executable.
OpenRouter experiments require `OPENROUTER_API_KEY`.
