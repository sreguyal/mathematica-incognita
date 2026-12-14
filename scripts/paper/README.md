# Reproduce the paper analyses

Run `uv sync --locked` from the repository root. Each study reads the bundled
[analysis data](../../data/README.md) by default. Use `--data` for another
export and `--output` for the generated files. Keep the output outside the
input directory.

| Script | Outputs |
| --- | --- |
| `future_utility.py` | Figures 2 and 3 and Tables 2 and 9 |
| `theory_selection.py` | Table 3 |
| `diversity.py` | Figure 4, heatmap counts, statement frequencies, and bootstrap intervals |
| `preparation.py` | Figure S3 and its bootstrap intervals |
| `above_difficulty_cutoff.py` | Figure S4, individual trial curves, and threshold summaries |
| `query_usefulness.py` | The supplement’s query-usefulness plot and label shares |

```sh
uv run python scripts/paper/future_utility.py --output paper_results
uv run python scripts/paper/theory_selection.py --output paper_results
uv run python scripts/paper/diversity.py --output paper_results
uv run python scripts/paper/preparation.py --output paper_results
uv run python scripts/paper/above_difficulty_cutoff.py --output paper_results
uv run python scripts/paper/query_usefulness.py --output paper_results
```

The scripts recompute the numeric CSVs from the selected trials, checker calls,
judgments, and theory-filtering records in the export. The exam reader checks
the trial and prediction tables against their manifest hashes, derives grades
from the recorded labels, and checks token counts against the trial cap. The
completion curves include all exam questions in the denominator. Figure
membership comes from `manifest.json`, including all 30 theories for Figure 3B.
Bootstrap plots use the original
10,000 resamples and seed 0. The regenerated figures may differ in layout or
font rendering from the assembled paper PDFs.

## Optional new query-usefulness judgments

The plot above uses the saved judgments. To run the judge again, pass
`prepare --data` a full export with `diversity/transcripts.jsonl.gz`.
The bundled subset omits those transcripts.

`prepare` reads the Figure 4c cohort in the export. It selects one submission
per theory, statement, and explorer model, retaining the pilot's selected
occurrences where available. A saved seed determines the other selections and
the mixed-theory batch order. Each masked packet contains the checker history
and rationale available when the explorer submitted the query.

`judge` uses the Codex CLI on macOS or Linux with ChatGPT sign-in. Choose an
available judge model and set its reasoning effort. Each CLI call has a
600-second timeout by default. Set `--timeout-seconds` to change it. On resume,
the runner validates saved attempt responses before sending the remaining cases.

```sh
uv run python scripts/paper/judge_query_usefulness.py prepare \
  --data /path/to/full-export --output usefulness_run
uv run python scripts/paper/judge_query_usefulness.py judge --run usefulness_run \
  --model gpt-6.2-astra --reasoning high --workers 3
uv run python scripts/paper/query_usefulness.py --data usefulness_run --output paper_results
```

Use `--theory pair-0049` during preparation to select a theory, and repeat the
flag for more. Use `--batch-size 1` for a separate Codex session per case. The
default is up to 10 cases per session, with smaller batches for long packets.
Each batch contains at most one case from any given transcript.
The seed sets the case order, and the case count, character limit, and transcript
rule determine the batch boundaries. Collected judgments reference their batch ID
in `batch-metadata.json`, which records the seed and ordered case IDs per batch.
Pass `prepare --results-dir` with a destination such as
`usefulness_export/full-run` to also export the completed
judgments as `judgments.jsonl.gz` alongside the batch metadata.
The run directory contains the fixed rubric, private case mapping, and validated
reviews. Each CLI attempt keeps its settings, structured final response, and
process logs under `attempts/`. Each collected CLI judgment records a
`judge_attempt` path, settings, and submitted case IDs. For manual judging,
insert a packet array from `batches/` at `<<packet>>` in `rubric.md`. Ask for
one judgment per case in a JSON array and save it to the matching name in
`reviews/`. Run
`judge_query_usefulness.py collect --run usefulness_run` to validate and combine
completed reviews. The plot uses the same participating theories for all three
models in each frequency band.

`query_usefulness.py` prefers the completed `full-run` archive included in
`data/`. When given an export with only the pilot judgments, it plots those
judgments instead.

## Optional decompression

The scripts read `.jsonl.gz` directly. To browse the JSONL in an editor or work
with tools that expect plain files, make an uncompressed copy using Python’s
standard library.

```sh
python3 scripts/paper/unpack.py --output output_unpacked
uv run python scripts/paper/diversity.py --data output_unpacked --output paper_results
```

The unpacker streams the files into a new directory and preserves the rest of
the layout. Allow about 230 MiB for the unpacked analysis subset. Its manifest
still describes the filenames and checksums of the compressed export.
