# Theory selection

Run the certified catalogue filters with:

```console
python -m equational.theories.selection --output selection.json
```

The selection artifact records every retained theory in `survivors`, every
filter decision in `decisions`, and mirror removal in `mirror_duplicates`.
`mirror_duplicates` maps the removed structure ID to the retained structure
ID. Mirror deduplication reverses both arguments at every operation node; it
does not claim that arbitrary alternative axiom bases are equivalent.

Characterize the bounded rewrite graphs of the survivors with:

```console
python -m equational.theories.selection.bounded_rewrites \
  --selection selection.json --output bounded-rewrites.json
```

The characterization reports the largest-class and pairwise collapse metrics,
as well as the exact number of reachable bounded equations that are not direct
root substitution instances of an input axiom. Contextual rewrites therefore
count as nontrivial consequences even when they take one rewrite step.

The default selection requires at least 50 nontrivial consequences and requires
the last distance producing a new consequence to be at least 6. Intermediate
terms contain at most 11 nodes. The output retains every characterization in
`results` and writes theories passing both filters to `selected`.

Select a certified distinct subset using sampled model-table Jaccard distance with:

```console
python -m equational.theories.selection.model_diversity \
  --input bounded-rewrites.json --output diverse-theories.json
```

The default selects ten theories using eight canonical nonisomorphic model
samples at each of carrier sizes 4 and 5. For each pair, Jaccard distance is
estimated on the union of both theories' samples, evaluating both theories on
that shared table set. This is a diversity heuristic, not exact enumeration of
the enormous size-4 and size-5 model spaces.

Before adding a theory, the selector requires a distinguishing finite model
against every previously selected theory. It first compares exact size-2/3
model masks, then checks the sampled size-4/5 tables. Pairs still indistinguishable
go through mutual entailment checking with the shared certifier, including its
Vampire fallback. A refuted entailment supplies a distinguishing model; proofs
in both directions establish equivalence. Only proved equivalents are removed.
Matching finite-model profiles alone never establish equivalence.

Unresolved comparisons remain explicitly unresolved, and prevent those two
theories from being selected together. The output records `shortfall` if the
requested count cannot be reached, `equivalent_candidates`, fallback evidence
in `pairwise_screening.entailment_checks`, and a checked witness for every
selected pair. A zero sampled Jaccard distance is allowed when an exact small
model or the entailment search supplies a distinction.
