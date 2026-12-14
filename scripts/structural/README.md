# Exam construction and evaluation

Run `uv sync --locked` at the repository root. Put `vampire` on `PATH` or set
`VAMPIRE_BIN` to its executable. Theory selection, exam construction, dry runs
and plotting run locally. Live evaluation and difficulty screening make paid
requests using `OPENROUTER_API_KEY`.

To reproduce the paper from the bundled data, follow the
[paper analysis guide](../paper/README.md). The steps below run new experiments.

## Select theories and build an exam bank

Start with a theory JSON or YAML file, or run the
[theory selection stages](../../src/equational/theories/selection/README.md)
to generate one.

```sh
uv run python -m equational.theories.selection \
  --output output/my-corpus/selection.json
uv run python -m equational.theories.selection.bounded_rewrites \
  --selection output/my-corpus/selection.json \
  --output output/my-corpus/bounded-rewrites.json
uv run python -m equational.theories.selection.model_diversity \
  --input output/my-corpus/bounded-rewrites.json \
  --output output/my-corpus/theories.json
```

Build and certify the questions with the
[exam settings](../../configs/phases/structural-exams.yaml). Choose a new output
directory. The writer saves each theory’s exam and diagnostics under
`output/my-bank-checkpoints/<theory-id>/` and the combined bank in
`output/my-bank/bank.json`.

```sh
uv run equational write-exams \
  --input output/my-corpus/theories.json --output output/my-bank
```

## Plan and run an evaluation

Use a bank directory or the path to its `bank.json`. Inspect the request
counts first. Use `--exams 1 2` to select exams by their one-based positions
and `--repetitions` to override both baseline and guided repetition counts.
Pass the same options when executing the plan.

```sh
uv run equational explore-eval \
  --input output/my-bank --config configs/phases/structural-eval.yaml --dry-run
```

The [default evaluation](../../configs/phases/structural-eval.yaml) uses
standard requests for exploration and compression, then batches the answers
for each exam attempt. Each model writes its own guides. Each question gets
a fresh context. The following command starts paid requests and polls until
the batches finish.

```sh
uv run equational explore-eval \
  --input output/my-bank --config configs/phases/structural-eval.yaml \
  --output output/my-experiment --watch
```

To run all three steps together, [pipeline.sh](pipeline.sh) builds the bank,
prints the plan and **immediately starts the paid evaluation**. Use fresh
directories for this command.

```sh
bash scripts/structural/pipeline.sh \
  output/my-corpus/theories.json output/pipeline-bank output/pipeline-eval
```

The script accepts an optional fourth argument for the evaluation config.
These presets also work with `explore-eval --config` and `study init --config`.

| Config under `configs/phases/` | Experiment |
| --- | --- |
| `structural-eval.yaml` | Exploration with batched exam answers |
| `structural-study-standard.yaml` | Exploration with standard requests throughout |
| `structural-study-standard-gpt-flex.yaml` | Standard requests with GPT on the Flex tier |
| `structural-study-derive.yaml` | Derive consequences of the axioms |
| `structural-study-cheatsheet.yaml` | Prepare an exam-aware cheat sheet |

To evaluate guides across models, set `protocol.guide_pairing` to `all`
in a copy of an evaluation config and pass it to `explore-eval`. The study
runner below requires `own_model` pairing.

### Resume and inspect results

For batches, omitting `--watch` advances the run once. To collect the results
or continue an interrupted evaluation, reuse the same bank, configuration,
exam selection, repetitions and output directory.

```sh
uv run equational explore-eval \
  --input output/my-bank --config configs/phases/structural-eval.yaml \
  --output output/my-experiment --resume --watch
```

The runner saves progress in `run.json` and preserves completed answers,
including invalid and truncated responses. Failed guide preparation blocks
answer generation. After fixing the cause, resume to retry preparation and
reuse successful work. Check the run’s request records and `batches/` before
retrying a failed submission.

- If a batch was accepted but the response was lost, identify the remote batch
  in OpenRouter and use `--resume --attach-batch LOCAL_ID=REMOTE_ID`.
- For terminal batch infrastructure failures, `--resume --retry-batch-standard`
  retries eligible questions through standard requests. Pending batches remain
  active.
- For recorded standard-request connection failures, `--resume --retry-transport-errors`
  permits another attempt within the configured limit. Interrupted requests
  without a saved response still need reconciliation.

Completed evaluations write `report.md`, `report.json` and, by default,
completion curves under `plots/`. Rebuild the [completion curves and
heatmaps](../../docs/completion_curves.md) offline with the following command.

```sh
uv run equational plot-completion output/my-experiment/run.json \
  --output output/my-plots
```

## Optional difficulty screening

To screen an existing bank, run the following paid evaluation.

```sh
uv run python -m equational.theories.difficulty_screen \
  --input output/my-bank --output output/my-screen
```

The default screen skips exams below 32 questions. It uses an unguided
receiver with a 2,000-token cap and keeps fully scored exams with accuracy
strictly below 60%. Once correct answers exceed 60% of the full exam, the
runner stops sending questions for that exam. Invalid and truncated answers
count as incorrect. Unresolved requests prevent admission. Inspect
`summary.json` and pass `output/my-screen/selected-bank.json` to
`explore-eval --input` to evaluate the qualifying exams.

For a study with separate runs per theory and model, use the combined sweep
on a POSIX system. It generates exams and starts paid screening as each
eligible checkpoint becomes available.

```sh
uv run python -m equational.theories.exam_sweep \
  --input output/my-corpus/theories.json \
  --config configs/phases/structural-exams.yaml --output output/my-sweep
```

The sweep saves each result under `screens/<theory-id>/`, the combined
qualifying bank in `selected-bank.json` and progress in `summary.json`.
Both screening commands accept `--model`, `--reasoning`, `--max-tokens`,
`--concurrency` and `--minimum-questions`. Each needs a new output directory.

## Run a study across screened theories

The study runner uses POSIX file locks. Replace `THEORY_NAME` with one or
more qualifying names from the sweep’s `summary.json`. Initialization freezes
the configuration. Registration validates each model’s plan and copies the
selected exam banks into the study. The `run` command starts paid calls.

```sh
study=output/my-study
uv run python -m equational.experiments_utility.study init \
  --study "$study" --config configs/phases/structural-study-standard.yaml
uv run python -m equational.experiments_utility.study add \
  --study "$study" --screen output/my-sweep --theories THEORY_NAME
uv run python -m equational.experiments_utility.study run --study "$study"
```

Use `add` again to register more theories. The study runner’s `--watch`
option waits for new registrations. Use `run --resume` to advance unfinished
runs. The runner saves per-run logs under `logs/`, progress in `summary.json`
and scores in `summary.csv`.

To plot completed runs, supply one or more study paths and a new output
directory. The resulting `manifest.json` records which runs were included
or skipped. The plots show each model’s coverage and, where available, the
theories shared across models.

```sh
uv run python scripts/structural/plot_studies.py \
  output/my-study --output output/my-study-plots
```
