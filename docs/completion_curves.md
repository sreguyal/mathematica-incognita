# Repeated exams and completion curves

By default, `equational explore-eval` generates completion curves when an
evaluation finishes successfully. Use `equational plot-completion` to regenerate
the curves and add heatmaps from saved runs. See the
[experiment guide](../scripts/structural/README.md) for exam construction,
screening and study commands.

## Defaults and commands

The [default configuration](../configs/phases/structural-eval.yaml) uses
standard requests for guide preparation and batches the exam answers.

| Setting | Default |
|---|---|
| Repetitions | 3 baseline exams and 3 independent exploration + guided exams per theory/model |
| Exploration | Natural language without checker tools, 30,000 completion tokens |
| Guide compression | Same model, 500-token target, low reasoning, 4,096 generation cap |
| Delivered guide | At most 700 tokens, including for imported guides |
| Question evaluation | One fresh context per question, 10,000 completion tokens, medium reasoning |
| Guide input and preparation | Outside the question cap, with usage and cost recorded |
| Budget notice in question prompt | Absent |
| Final-answer recovery | Disabled |
| Guide assignment | Each model answers with its own guides |
| Concurrency | Up to 24 concurrent requests per model |
| Plots | Individual runs by theory and an equal-theory average with pointwise 95% hierarchical bootstrap intervals |

`compression_tokens` sets a **500-token target**. Fresh notes within the target
skip compression. If the exploration runs out of tokens, the model can prepare
a guide directly from the available conversation.

`guide_max_tokens` sets a separate **700-token delivery limit** measured with
`o200k_base`. The runner applies it to fresh, recovered and imported guides.
For longer guides it keeps the text through the last sentence or Markdown
boundary that fits. If no boundary fits, it cuts at the token limit. In `run.json`,
`guides[].source.guide_tokens` records the delivered length.
`guides[].source.cutoff` records both lengths, the cutoff method and the
original notes when truncated.

```sh
# Inspect a plan without making model requests.
uv run equational explore-eval --input path/to/bank.json --exams 1 2 --repetitions 3 --dry-run

# Start paid requests and wait for the batches.
uv run equational explore-eval --input path/to/bank.json --exams 1 2 --repetitions 3 \
  --output output/my-run --watch

# Plot a completed run offline.
uv run equational plot-completion output/my-run/run.json

# Pool compatible runs from separate launches.
uv run equational plot-completion path/to/first/run.json path/to/second/run.json
```

Omit `--exams` to use the entire bank. `--repetitions n` overrides
`protocol.repetitions` for both conditions. Edit `explorers` and `receivers`
in the YAML to choose models. New runs require a fresh output directory.
To resume, add `--resume` to the original command with the same `--output`.

Each `plot-completion` invocation writes completion curves. The bootstrap CSV
includes gain intervals for models with both conditions. The command also writes
heatmaps when every plotted model and theory has both conditions.

- `completion-curves/`: individual-run and equal-theory-average curves, as PNG
  and PDF, with `run-summary.csv`, `curve-points.csv`, `bootstrap-intervals.csv`,
  and `provenance.json`.
- `heatmaps/`: guided-minus-baseline gains and absolute baseline/guided accuracy,
  as PNG and PDF, with `heatmap-values.csv` and its own `provenance.json`.
  A separate `gain-summary-across-theories` plot shows median gain and the fraction
  of theories improved at each threshold, plus up to three largest losses at the
  final threshold; `gain-summary.csv` records the values. Ties do not count as
  improvements. Gains compare repeat-averaged guided and baseline scores.

Heatmap rows are theories; columns show cumulative accuracy at the upper edge
of each 400-token bin, averaged across repetitions. New theories appear only
when their completed `run.json` files are included in a new plotting invocation.

For two theories with 34 and 26 questions, three models and three repeats mean
540 baseline answers, 540 guided answers, 18 explorations and up to 18 compression
calls, before rate-limit retries. Baseline repeats are fresh requests. Each guided
repeat uses a fresh exploration; each question is still sent independently.

`guide_pairing: all` enables cross-model comparisons. The completion plots select
own-model guides and use the original answers. The loader requires a common
completion cap and guide limit across runs, with guide input excluded from
the completion budget and no budget cue in the prompt.

## Stored data and joins

The plotting input is a self-contained, human-readable **version-2 `run.json`**.
It is updated atomically as work completes. A completed file contains:

- `format_version: 2`, unique `run_id`, UTC `created_at`, `status`, and `bank_id`.
- `plan`: effective protocol, explorer/receiver policies and expected call counts.
- `theories`: each theory's `id`, display `name`, and frozen `questions` panel,
  with question `id` and certified `truth`. No bank reload is needed for plotting.
- `guides`: `id`, `author`, `theory_id`, `repetition`, notes and preparation provenance.
- `predictions`: one record per model, theory, condition, repeat and question.
- `usage`: accounting for all model calls, including preparation and retries.

An abridged prediction record:

```json
{
  "receiver": "openai/gpt-5.6-sol",
  "theory_id": "structure.example",
  "theory": "Example theory",
  "condition": "guided",
  "repetition": 0,
  "guide_id": "guide.example",
  "question_id": "question.example",
  "truth": "follows",
  "prediction": "follows",
  "correct": true,
  "status": "valid",
  "original": {"prediction": "follows", "correct": true, "status": "valid"},
  "budget": {
    "total_tokens": 10000,
    "completion_limit": 10000
  },
  "usage": {"completion_tokens": 850, "reasoning_tokens": 700}
}
```

`repetition` is zero-based and local to the launch. A whole-exam run is identified
by `(run_id, receiver, theory_id, condition, repetition)`. `guide_id: null` denotes
baseline. Guided rows join `guide_id` to `guides[].id`; only guides whose `author`
equals the receiver enter these plots. This excludes, for example, a GPT-written
guide supplied to GLM.

The loader uses `original.correct`, `original.status`, and
`usage.completion_tokens`. Completion tokens already include reasoning: the
example above costs **850**, not 1,550, on the x-axis. It does not reparse model
text or include recovery answers/tokens. Wrong, invalid and truncated responses
remain in the denominator. Missing usage, failed requests, incomplete panels,
duplicate launches, reused guide IDs, mixed caps, changed receiver reasoning,
and changed questions for the same theory are errors, not silently dropped rows.

The `exams/` directory keeps the request and response audit records.
`report.json` separates guide preparation and question usage. Check `status`
in `run.json` before plotting.

| Status | Meaning |
| --- | --- |
| `blocked_on_guides` | Preparation failed before answer generation. Resume after resolving the cause to reuse successful guides. |
| `waiting_for_batches` | Receiver batches are pending. Resume with `--watch` to wait for results. |
| `unresolved` | Answer requests still need reconciliation. The runner saves completed answers and withholds final scores and plots. |
| `incomplete` | The runner wrote a report but could not verify all receiver budgets or confirm all guides were reusable. |
| `completed` | All guides passed and the runner verified the receiver budgets. Automatic plotting runs when `protocol.plots` is enabled. |

See [resuming an evaluation](../scripts/structural/README.md#resume-and-inspect-results)
for retry options and handling a lost batch submission response.

## Calculations

For threshold $b$, a run's curve is
$C_{t,r}(b)=N_t^{-1}\sum_q \mathbf{1}[\text{original answer correct}]\mathbf{1}[\text{completion tokens}\le b]$.
Here $N_t$ is the entire frozen exam size, including unsuccessful answers.
The x-axis is a **completion-token threshold per question**, and the y-axis is
the fraction of all questions answered correctly by that threshold.

Every response was generated with the same 10k cap. A point at 2k describes
which of those responses completed correctly within 2k; it is not a new
experiment with a 2k cap. Visible explanations count in completion tokens even
if an answer appeared earlier. No intermediate answer timestamps are inferred.

Compute the mean across repeats within each theory, then give all $T$ theories
equal weight: $\bar C(b)=T^{-1}\sum_t \bar C_t(b)$. A 34-question theory and a
26-question theory each contribute one-half when there are two theories.

Let $s_t^2(b)$ be the sample variance of that theory's run curves and $n_t$ its
number of independent runs. The standard error is
$\operatorname{SE}(b)=T^{-1}\sqrt{\sum_t s_t^2(b)/n_t}$.
Baseline and guided curves are estimated separately. This measures repetition
variability **conditional on the selected theories and questions**. It does not
estimate uncertainty over a population of unseen theories, and does not treat
questions within an exam as independent replicates. The exported SE uses the
formula above directly. If any included theory has only one run in a condition,
that condition’s SE is unavailable.

The equal-theory plot uses pointwise 95% hierarchical-bootstrap percentile
intervals (10,000 resamples, seed 0). Each resample draws theories with replacement,
then independently resamples whole runs within each occurrence of each theory and
condition. Theory draws are shared across conditions and models; all thresholds
use the same draws. Repeats are averaged within theories and theories are weighted
equally. The shaded intervals describe uncertainty in the mean, not individual-run
spread, and do not provide simultaneous coverage of the entire curve.
`bootstrap-intervals.csv` records means and 2.5th/97.5th percentile bounds for both
conditions and the paired guided-minus-baseline gain, in fraction units.
`curve-points.csv` retains SE and within-theory spread as supplementary statistics.
With a single theory, resampling only measures within-theory uncertainty.
The report uses SE for endpoint accuracy. Gain SE combines independent baseline
and guided mean variances. All curves are right-continuous steps at observed
completion token counts.

## Package API and outputs

`equational.evaluation.completion_curves` separates the stages:

1. `load_runs(paths)` validates native JSON and returns typed `ExamRun` objects,
   each containing its question `Answer` records.
2. `completion_curve(run, thresholds)` returns one run's raw fractions;
   `estimate(runs, thresholds)` returns equal-theory means and standard errors
   for a single model/condition.
3. `plot_by_theory(runs)` and `plot_combined(runs)` return Matplotlib Figures.
   Shared `COLORS`, `LABELS`, `RUN_STYLES`, `STYLE` and `_axes_style` control styling.
4. `write_completion_plots(paths, output=...)` performs the whole offline workflow.
   The experiment runner calls this automatically on successful completion.

```python
from equational.evaluation.completion_curves import load_runs, plot_combined

runs = load_runs(["path/to/run.json"])
figure = plot_combined(runs)
figure.savefig("my-figure.pdf", bbox_inches="tight")
```

`write_completion_plots` saves both figures as PNG and PDF, together with
`run-summary.csv`, `curve-points.csv`, `bootstrap-intervals.csv` and
`provenance.json`. The provenance file includes source paths and SHA-256 hashes.
