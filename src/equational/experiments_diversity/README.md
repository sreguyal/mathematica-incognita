# Checker exploration diversity

The experiment asks whether independent explorations submit the same formal
questions or investigate different parts of a theory. **Checker requests and
outcomes are the primary data.** Topic labels are optional descriptions of those
requests. The analysis uses the checker logs alone.

## Run checker explorations

Run `uv sync --locked` at the repository root. Supply a theory JSON or YAML
file from [theory selection](../theories/selection/README.md) or an existing
exam bank. The runner reads only the theory axioms from a bank. The
[experiment guide](../../../scripts/structural/README.md) shows how to
generate `output/my-corpus/theories.json`.

Set `OPENROUTER_API_KEY` and replace the model ID before starting paid
explorations. The following example runs 25 repetitions per theory and model.

```sh
uv run python -m equational.experiments_diversity run \
  --theories output/my-corpus/theories.json \
  --model provider/explorer-model \
  --repetitions 25 \
  --checker-quota 30 \
  --max-tokens 30000 \
  --concurrency 24 \
  --output output/checker-diversity
```

Repeat `--model` to compare models. `--concurrency` bounds
simultaneous independent explorations (default 1), interleaving theories across
repetitions. Calls within each exploration remain sequential. Each exploration
has its own conversation, checker session, and evidence cache. Manifest order
follows the planned order, independently of completion order. The output directory
must be new. The run command makes no judge calls.

To request Flex for GPT while leaving other models on their normal tier, add
`--service-tier openai/gpt-5.6-sol=flex`. The setting applies to every continuation
and transport retry. Requested tiers are saved in `plan.json` and analysis run
records; raw provider responses retain the tier actually served. There is no
automatic fallback from Flex to the default tier. The Python API accepts
`service_tiers={"openai/gpt-5.6-sol": "flex"}`.
Tiered requests retry explicit transient provider failures, including Flex
capacity errors, up to `--max-attempts`. Failed attempts stay in the audit and
generated responses are never retried.

The CLI defaults to two repetitions and **100 checks per run**, with a **60,000-token total
output budget** across all turns, including reasoning and tool arguments. The model
may stop early. A high quota does not force its use, reserve tokens for each check,
or guarantee a completed final account. Inspect `checks_used` and run status.
Malformed and repeated requests consume quota, following the shared checker behavior.

Solver defaults are the shared `CertificationSettings`: tables up to size 4, a
300 ms solver timeout, and a 3 s Vampire timeout, plus the existing rewrite-search
bounds. The first three can be set with `--max-carrier-size`, `--solver-timeout-ms`,
and `--vampire-timeout-seconds`; the Python API accepts all certification settings.
The shared exploration code and prompts are used directly.

```python
from equational.experiments_diversity import CheckerProtocol, run_checker_experiment
from equational.inference.policy import ModelPolicy
from equational.theories.artifacts import load_theories

report = run_checker_experiment(
    load_theories("output/my-corpus/theories.json"),
    explorers={"provider/explorer-model": ModelPolicy(max_tokens=30000)},
    protocol=CheckerProtocol(repetitions=25, checker_quota=30, concurrency=24),
    output="output/checker-diversity-python",
)
```

## Objective reports

`plan.json` records theory presentations, explorer policies, quotas, and solver
settings. `run.json` records collection status and usage. Artifacts and full checker
audits use the existing `artifacts/` and `responses/` layouts.

The `analysis/` directory contains:

| File | Contents |
| --- | --- |
| `report.md` | Readable run summaries and interpretation notes |
| `report.json` | All analysis records, source references, and run settings |
| `runs.csv` | Quota use, unique and repeated requests, distinct statements resolved, failures, reported token usage and cost |
| `query_sequence.csv` | Every logged submission in order, outcomes, repeat flags, cumulative distinct requests and resolutions |
| `query_counts.csv` | Each normalized request, its occurrence count, and the runs containing it |
| `query_overlap.csv` | Pairwise intersections and Jaccard overlap of requests, statements, and resolved statements |
| `statement_counts.csv` | Statement frequency across runs, merging tools and submitted tables; outcomes and source query IDs |
| `pooled_curve.csv` | Exact expected coverage and marginal additions at every pool size, for investigated/resolved/proved/refuted statements |
| `group_summary.csv` | Per-theory, condition and model totals, overlap, common/rare statements, and actual usage |
| `checker_summary_G*.png`, `.pdf` | Coverage, marginal contribution, statement-frequency histogram, and overlap heatmap for each group |
| `comparison_curves.csv` | Per-model resolved coverage using all calls and the first ten submissions of each run |
| `mixed_pools.csv` | Equal mixtures of five runs per model versus pure pools of the same total size, plus expected actual usage |
| `model_switches.csv` | Expected additional resolved statements when switching or continuing after five runs of one model |
| `frequency_spectrum.csv` | Number of statements resolved in exactly 0, 1, … runs of each model; zero means resolved only by other models |
| `model_comparison_T*.png`, `.pdf` | Coverage curves, frequency spectra, mixed-pool gains, and directional switching matrices |
| `statement_incidence_T*.csv`, `.png`, `.pdf` | Whole-pool statement-by-run matrices, with columns grouped by model |
| `call_rank_cells.csv` | Call totals, exclusions, pooled unique requests, and mean-profile eligibility for each theory/model/condition |
| `call_rank_frequency.csv` | Every distinct request ranked by occurrence count within its theory/model cell, with normalized call proportions |
| `call_rank_mean.csv` | Mean normalized rank-frequency profile per model, weighting shared theories equally and filling missing ranks with zero |
| `call_rank_mean_C*.png`, `.pdf` | Compact model comparison of mean call proportions against rank, separately for each condition |
| `call_rank_theories_C*.png`, `.pdf` | Per-theory panels showing occurrence count against call rank, with one line per model |

The `call_rank_*` reports pool calls across all recorded runs for each theory
and model. They count every occurrence, including repeated requests within a
run. Request identity includes the tool and any submitted table. Unresolved
requests and well-formed attempts with invalid countermodels count. The
reports exclude malformed and over-quota requests from both the frequencies
and their denominator.

For Figure 4C, the [paper analysis](../../../scripts/paper/diversity.py)
groups valid calls by statement across tools and submitted tables. The
[paper analysis guide](../../../scripts/paper/README.md) explains how to
reproduce it from the bundled data.

For the compact plot, each ranked count is divided by the total counted calls in
its cell before averaging across theories. Each theory has equal weight,
independently of its call volume. Missing ranks contribute zero. Model means use
the shared theories with nonempty call distributions for every model under the
same condition. For these cross-theory comparisons, `profile_condition_id`
matches the saved prompt with only its theory block replaced, along with budgets,
reasoning, and checker settings. The original condition IDs, which include the
theory-specific prompt hash, remain intact for within-theory comparisons.
Empty and unmatched cells remain in the cell-level tables and
per-theory output but do not enter those means. The legend and report give the
mean number of unique requests across all runs per theory. Rank alignment compares
distribution shape, not the identity of mathematical questions. The curves are
descriptive; no confidence interval or fitted distribution is implied.

A separate offline command adds exploratory theory-bootstrap intervals without
changing those reports or plots:

```bash
uv run python -m equational.experiments_diversity.rank_frequency_bootstrap \
  path/to/rank_frequency.json --output path/to/new-bootstrap-directory
```

The input can also be a full analysis report containing the `call_rank_*` tables.
The bootstrap resamples whole theories, retaining every recorded run within each
theory/model and using the same theory selections for all models. It enumerates
all ordered selections when their number fits within `--resamples` (default
10,000); otherwise it samples that many selections using `--seed` (default 0).
Five theories therefore use all 3,125 ordered selections. Separate PNG/PDF plots,
CSV bounds, and a JSON record of the method and source hash are written to a new
directory. The intervals are approximate 95% pointwise percentile intervals for
the mean empirical profile across theories at the recorded effort. Few theories
limit population generalization. These are not simultaneous bands or intervals
for rerunning the same fixed theories, and do not estimate unseen requests.

Each statement contributes at most once per run to frequency and coverage, even
after repeated calls or attempts with different tools. Zero-check and failed runs
remain in the denominators. Pooled coverage is computed exactly from the number
of runs containing each statement: the probability of missing it is the fraction
of size-k subsets drawn entirely from runs that did not contain it. Summing the
complementary probabilities gives the mean union over all possible run orders;
no Monte Carlo sampling or independence assumption between statements is needed.
The marginal curve is the difference between consecutive means. These curves
describe the observed runs and do not estimate discoveries in future runs.

For multiple models, all pairs use 5+5 runs and triples use 5+5+5, compared with
10 or 15 runs of one model. The strongest pure baseline is chosen from all
available comparable models, including those outside a particular mixture.
`gain_over_best_component` also retains the comparison limited to the mixture's
component models. Within-model subsets are sampled without replacement; across
models the subsets are chosen independently. Coverage sums each statement's
probability of appearing in at least one component pool. Switching compares
five A runs plus one B run with six distinct A runs.
Every component exploration is independent: switching here changes which model
supplies the next run, without showing it the existing pool's findings.

The first-ten-checks sensitivity view truncates by submission index before
deduplication or resolution. Partial, failed, and shorter runs remain included;
this imposes a common ceiling, not exactly ten successful checks. Usage columns
refer to complete runs even in this view. Equal run counts do not ensure equal
actual token usage or spend. Means are descriptive for the observed sample;
the reports do not attach confidence intervals or treat overlapping subsets as
independent experimental replicates. Statement-incidence cells are 0 (absent),
1 (investigated but unresolved in that run), or 2 (proved or refuted).

Usage fields keep reported totals and missing-entry counts separately. Completion
tokens already include reasoning; input/history tokens are additional usage.
Costs are provider-reported amounts, with missing reports explicitly counted.
Exploration accounts and reasoning text do not enter any of these statistics.

An **exact normalized request** includes the theory ID, tool type, conclusion,
additional assumptions, and any explorer-submitted table. Equations are normalized
for variable renaming and equality reversal. Assumptions are an unordered set of
normalized, independently universally quantified laws. This does not identify all
logically equivalent questions. Submitted tables retain their carrier labels;
isomorphism analysis is deferred.

A **statement** includes the theory, additional assumptions, and conclusion,
without tool type or submitted table. Different attempts to verify examples are
different requests but can resolve the same statement. A statement is counted as
resolved only once per run, after `proved` or a verified refutation. Resolving a
previously unresolved repeated request therefore adds a resolution without adding
a new request. This counts answers to submitted questions, not independent new
theorems or the mathematical value of the investigations.

All saved runs are included, including failures and runs using zero of their
available checks. Malformed requests and calls beyond quota remain in the sequence
but are excluded from normalized request/statement sets. A well-formed request
testing an invalid countermodel is still an investigation; it does not resolve
the statement. Timeouts and other unresolved results never mean false. The report
retains the public verdict separately from private status and diagnostics.

Solver-produced countermodels do not enter request identity or the topic prompt.
The checker exposes only verdicts to the explorer and retains evidence privately.
Its within-run evidence cache may reuse a model for different questions; that does
not merge those questions. Repetition alone is not evidence of wasted effort.

Comparisons require identical theory presentations, prompt hashes, reasoning
settings, checker quotas, certification settings, and total output token budgets.
Different conditions remain separate. Pooled curves are also separated by model.
Model and reasoning settings are retained for interpretation. Empty-set Jaccard
overlap is blank. Pairwise observations sharing a run are not independent samples.

Recompute reports offline, or combine comparable runs from several directories:

```sh
uv run python -m equational.experiments_diversity analyze \
  output/checker-diversity \
  --output output/checker-diversity-reanalysis
```

Inputs can also be explicit exploration artifact paths. Duplicate artifact IDs
count once. Labels E01, E02, etc. follow the recorded input order; artifact IDs are
the durable identities. This reader expects current checker logs with separate
public responses and private results. Completed artifacts remain available
after an interruption. The run command cannot resume a partial exploration.

## Optional query topic labels

After collection, provide a judge and its context-window size:

```sh
uv run python -m equational.experiments_diversity tag \
  output/checker-diversity/analysis/report.json \
  --model provider/judge-model \
  --context-tokens 128000 \
  --output output/checker-diversity/topics
```

Set `--context-tokens` for the selected model. The declared tokenizer, configurable
with `--token-encoding`, estimates input size. Output tokens and request overhead
are reserved; oversized inputs fail before sending any requests. The estimate is
not a guarantee for providers using a different tokenizer. Inputs are never
silently truncated or split into independently invented topic vocabularies.

There is one call per theory and comparison condition. Each distinct normalized
request is classified once, then labels are expanded to every occurrence. The
judge sees the theory and request contents, including explorer-submitted tables,
but no checker outcomes, final accounts, run frequencies, or model names. Requests
may have multiple topics or be explicitly unclassified. Invalid submissions are
excluded from tagging. Unknown IDs, incomplete coverage, and invalid JSON fail
validation and leave the audited response available for inspection.

`topics.json` records names, descriptions, request keys, and supporting query IDs.
`topic_counts.csv` counts each run once per topic, overall and by model, including
failed/zero-check runs in the denominators. `topic_sequence.csv` attaches labels to
the chronological requests and only then adds outcomes. Read those labels alongside
the referenced queries; topic membership does not certify correctness or depth.
Tagging can fail or be rerun in a new output directory without changing the objective
report or regenerating explorations.

## Query usefulness

Reproduce the supplement’s plot from the saved judgments in the
[analysis data](../../../data/README.md). This command runs offline.

```sh
uv run python scripts/paper/query_usefulness.py --output paper_results
```

The study uses the Figure 4C cohort. For each theory, normalized statement
and explorer model, it selects one run containing the statement and uses
the first valid submission of that statement in the run. Frequency counts
the distinct runs containing the statement across models within a theory.
The [judge rubric](prompts/llm-judge-usefulness.md) asks for a label based on
the evidence available to the explorer before the checker replied.

The full run contains 4,700 cases in 695 batches. Within each frequency band,
the plot includes theories represented by all three models. This leaves
4,673 cases. Each model’s label shares are calculated within each theory
and then averaged with equal weight across the included theories.

To prepare and judge new cases, follow the
[judging instructions](../../../scripts/paper/README.md#optional-new-query-usefulness-judgments).
Preparation requires a separate export with complete exploration transcripts.
After collecting reviews, render a batch for inspection with the following
command. The renderer joins cases by ID and validates labels, rationale quotes
and cited prior calls.

```sh
uv run python -m equational.experiments_diversity.render_usefulness \
  usefulness_run/batches/0001.json usefulness_run/reviews/0001.json review.md
```

## Offline validation

```sh
uv run python -m unittest discover -s src/equational/experiments_diversity/tests -v
```
