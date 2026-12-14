# Paper analysis data

The [paper scripts](../scripts/paper/README.md) read this directory directly,
including the compressed JSONL files. Each JSONL line is a single JSON object.
The [manifest](manifest.json) lists the input paths, file sizes, SHA-256
checksums, and trial or session IDs used in each analysis. Paths are relative
to this directory. Cohorts overlap, so adding the counts across figures would
double-count some trials and sessions.

## Exam results

Join [trials.csv](future-utility/trials.csv) and
[predictions.csv](future-utility/predictions.csv) on `trial_id`. The 1,386
trials contain 57,060 question-level predictions. Each prediction records
the reference label, parsed answer, correctness, answer status, and token
usage. Invalid and truncated answers stay in the denominator. The
[selection records](future-utility/selection/) supply the counts for Table 3.

## Checker queries

Join [sessions.csv](diversity/sessions.csv) and
[checker-calls.jsonl.gz](diversity/checker-calls.jsonl.gz) on `session_id`.
The 975 sessions contain 20,670 checker calls. Figure 4A–B uses 375 sessions
and Figure 4C uses 900. The two cohorts share 300 sessions.

## Query usefulness

The [judgments](supplement/query-usefulness/full-run/judgments.jsonl.gz)
link to checker calls by `call_id`. They include masked excerpts of explorer
reasoning, prior checker feedback, and the judge's decision and explanation.
The [batch metadata](supplement/query-usefulness/full-run/batch-metadata.json)
records the case order and packet hashes for all 695 batches. Its
`export_manifest_sha256` identifies the original export and matches
`source_manifest_sha256` in this subset's manifest.

The full run covers 4,700 cases. Within each frequency band, the plot uses
only theories represented by all three models. This leaves 4,673 cases for
the comparison. The scripts compute each label's share within a theory
before averaging across theories with equal weight.

The subset omits raw exam answers and complete exploration transcripts.
Recreating the plots uses the saved judgments. Preparing new judging
packets requires the separate transcripts.
