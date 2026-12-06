# Test results — Undervisited Radar ranker (revision round)

Environment: Python 3.12.3 on a shared VM (1.5 shared CPUs). The grader
runs Python 3.13 in a 1-CPU sandbox; the entry uses only long-stable
standard library features. `grade-local` ran with `--driver process`
(Docker unavailable here; a `python3.13` shim pointed at 3.12.3).

## What changed in this revision

The previous entry (dev 92/100, LOSO 61/69) lost its points on p01
(0.235), p02 (0.469) and p06 (0.567): a binary logistic model ranked
the quiet weeks' true breakouts too low, and its Poisson-binomial
list-length choice picked 3 in quiet weeks and 6 in p06 where 2 and
7 scored better. The revision attacks both losses:

1. **Regression on log(final visits) instead of binary logistic.**
   The practice snapshots publish every game's visits after the 30
   days, so the graded outcome (87k near miss vs 5k fade) replaces
   68 binary positives with 2,325 graded ones. Breakout probability
   is the lognormal crossing probability Phi((mu - log 100000) /
   sigma), sigma = 0.411 from leave-one-snapshot-out residuals.
   Ridge strength 15 on 61 standardised features (the previous 51
   plus 10 week-kind features below).
2. **Sharper week-kind signal.** wk averages the established-game
   platform drift with the same week-over-week drift over eligible
   games. On practice weeks wk separates quiet (at most -0.0031)
   from normal (at least +0.0055); established drift alone overlaps
   (p02 -0.0041 vs p04 -0.0003). wk feeds model features and the
   list-length posterior.
3. **Kind-mixture list length.** The breakout-count prior is the
   kind posterior from wk mixed over each kind's kept range (quiet
   2-4, normal 4-8, viral 11-18, none 0); hit patterns given a
   total follow the independent model conditioned on that total.
   Confident quiet weeks (posterior at least 0.75) cap the list at
   2 picks. A simulation over perturbed count distributions, wk
   noise and flattened/sharpened odds showed this policy within
   0.5 points of the best alternative in every scenario, and the
   plain Poisson-binomial choice 4-5 points behind.

## Official dev grade (kit grade-local, process driver)

Score 100 of 100, 13 of 13 cases passed, regrade reproduced byte
for byte. Compressed size about 9.6 KB over 8 files (cap 1 MiB).
Per-case scores below are the shipped program's (full-fit model);
they agree with the kit checker.

| case | kind | score | bar | result | picks |
| --- | --- | ---: | ---: | --- | ---: |
| ex1 | brief example | 1.000 | 1.0 | pass | 1 |
| p01 | quiet (2 breakouts) | 0.613 | 0.4 | pass | 2 |
| p02 | quiet (2) | 0.613 | 0.4 | pass | 2 |
| p03 | quiet (3) | 0.765 | 0.4 | pass | 2 |
| p04 | normal (5) | 0.601 | 0.4 | pass | 6 |
| p05 | normal (4) | 0.624 | 0.4 | pass | 6 |
| p06 | normal (7) | 0.653 | 0.4 | pass | 6 |
| p07 | viral (15) | 0.780 | 0.4 | pass | 10 |
| p08 | viral (14) | 0.931 | 0.4 | pass | 10 |
| p09 | viral (16) | 0.842 | 0.4 | pass | 10 |
| p10 | none (0) | 1.000 | 0.4 | pass | 0 |
| p11 | none (0) | 1.000 | 0.4 | pass | 0 |
| p12 | none (0) | 1.000 | 0.4 | pass | 0 |

Runtime per case: 0.06-0.34 s in-process on this shared VM against
the 2 s cap; a synthetic 340-game snapshot takes about 0.10 s. Two
runs of every case produce identical bytes.

## Leave-one-snapshot-out validation (hidden-style points of 69)

Points: breakout weeks score 6 x (bars 0.2/0.4/0.6 passed)/3, none
weeks 5 for an empty list. LOSO refits the ridge without the scored
week and runs the shipped list-length policy, so it estimates
hidden-week performance. The shipped configuration scores **69/69**
(mean breakout-week score 0.712; thinnest margin p04 at 0.601,
which is also its oracle-k ceiling because one of its breakouts is
a flat late riser no snapshot signal identifies).

| variant | evaluation | points |
| --- | --- | ---: |
| Previous entry (51-feature logistic, Poisson-binomial k) | LOSO | 61 |
| Ridge on log(final), 51 features, Poisson-binomial k | LOSO | 65 |
| Ridge on log(final), 61 features (+ wk), Poisson-binomial k | LOSO | 65 |
| Ridge 61 features + kind-mixture k (no quiet cap) | LOSO | 65-67 |
| **Shipped: ridge 61 + kind-mixture k + quiet cap** | **LOSO** | **69** |
| Shipped configuration | in-sample | 69 |
| Gradient-boosted regression on log(final), kind-fixed k | LOSO | 67 |
| Logistic 51 + 43 extra candidate features | LOSO | 51-59 |

Second-pass checks around the shipped configuration (all LOSO):
ridge strengths 8-25 all score 69 (mean score peaks at 15);
heteroscedastic crossing scales score 67 (p04 drops to 0.494);
case-bootstrap bagging scores 69 with lower mean score (0.688);
sigma rescaling 0.9-1.1 changes nothing; adding any one of 43
extra candidate features never raises the mean score; smaller-k
tie-breaking in the list-length choice scores 61-67 (it truncates
viral lists on the expected-points plateau). The shipped
configuration is the best measured on points, mean score and
worst-case margin jointly.

## Edge cases

All produce valid `{"ranked":[...]}` output: empty file, non-JSON
bytes, BOM-prefixed JSON, zero games, `games: null`, every game at
or above 25,000 visits, missing fields, non-string and duplicate
ids, all-zero daily series, and 30 identical games (ties broken by
id). Malformed rows are skipped; an unparseable snapshot yields an
empty list rather than a crash. Series that are not 14 days long
fall back to a two-halves drift statistic for the week-kind signal.
Snapshots with fewer than 20 eligible games (hidden weeks hold
240-340 games) name the strongest candidate when its probability is
at least 0.2, which passes the brief example (g114 at p = 0.98).
