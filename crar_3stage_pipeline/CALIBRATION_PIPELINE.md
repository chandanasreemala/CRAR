# Classifier calibration and cascaded threshold selection

The executable commands are in [README.md](README.md). This document records
the statistical separation enforced by the implementation.

## Data roles

For each of WQA and MQA, `prepare_splits.py` creates these disjoint query-group
sets:

| Set | Queries | Permitted use |
|---|---:|---|
| train | 2,000 | fit the three stage-specific correctness classifiers |
| calibration | 500 | measure reliability/ECE and, when necessary, fit post-hoc sigmoid calibration |
| dev | 500 | choose τ1, τ2, and τ3 |
| validation | 500 | report final classifier and cascade behavior |
| test | 1,200 WQA / 1,252 MQA | final end-to-end evaluation |

The test sets are fixed prefixes, not randomized samples. Related-query
connected components are kept intact, and components touching test are removed
from the candidate development pool. The candidate results carry their
`query_group`; `fit_calibrator.py` rejects both ID overlap and group overlap.

## Classifiers

Candidate collection forces all three stages for every training question. One
selected classifier (standardized logistic regression or XGBoost) is fitted
per stage using the same 2,000 training queries:

- C1: one closed-book candidate per query;
- C2: one initially retrieved candidate per query;
- C3: all NAR-round candidates from those queries.

With 2,000 training queries and five NAR rounds, this gives 2,000 C1 examples,
2,000 C2 examples, and 10,000 C3 examples. XGBoost boosters are embedded in
the saved calibrator JSON, so inference still uses one `--calibrator` path.

Each candidate uses token confidence, answer consistency, evidence support,
and maximum ranker relevance. Correctness is Cover-EM against the gold answer.

## Reliability decision

The base classifiers are evaluated on the separate calibration set with
equal-width reliability bins. The report contains:

- full-range ECE;
- ECE restricted to probabilities at or above the target-precision boundary;
- bin count, mean confidence, and empirical accuracy;
- before/after reliability diagrams.

By default, post-hoc sigmoid calibration is fitted independently for a stage
when full-range ECE exceeds `0.05`, or when at least 20 high-confidence
examples exist and their ECE exceeds `0.05`. These limits are CLI options.
Nothing is fitted on dev, validation, or test.

## Cascaded tuning

Threshold selection on dev simulates deployment:

1. Tune τ1 on all 500 dev queries, maximizing accepted queries subject to the
   precision target and minimum accepted count.
2. Route only queries with `p1 < τ1`; tune τ2 on that subset.
3. Route only queries with both `p1 < τ1` and `p2 < τ2`; tune τ3 on that
   subset. NAR candidates are considered in round order and the configured
   stability rule is applied.

If no threshold reaches the requested precision/minimum count, that stage is
assigned a finite threshold above all observed probabilities, disabling its
early exit.

The report also includes dev-only precision/coverage diagnostics for the
queries actually routed to each stage: maximum attainable precision at
configured minimum accepted counts, maximum coverage at configured precision
targets, and every meaningful threshold point. These diagnostics do not alter
the selected thresholds.

## Validation

After the mappings and thresholds are frozen, validation reports stage-wise
reliability plus the number reaching and accepted at each point in the actual
cascade. Validation is diagnostic only and cannot alter the saved calibrator.
