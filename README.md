# Undervisited Radar — Roblox breakout ranker

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/LewisZhang02/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/LewisZhang02/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty **Undervisited Radar: Rank the Next
Roblox Breakout**
(u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) on
[make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (Python 3.13, standard library only) reads the snapshot in
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`:
at most 10 ids of games under 25,000 visits, likeliest to pass 100,000
visits within 30 days first. An empty list means "nothing breaks out".

## How it works

- **Spike-proof trends.** A peak day at least 4x the median of the
  three days before it is truncated to the pre-spike baseline, so a
  one-day spike that fades cannot look like growth. Slopes are
  Theil-Sen medians of pairwise log slopes, shrunk toward a prior for
  short histories; brand-new launches are scored mainly on level,
  staying power (favorites share, session length) and week kind.
- **Projections + regression on final visits.** Three 30-day visit
  projections (growth decaying toward the platform drift at three
  rates) feed a ridge regression on log(final visits) with level,
  headroom to 100k, consistency, spike, launch and week-kind
  features. Training on the graded 30-day outcome (a near miss at
  87k vs a fade to 5k) carries far more signal than the binary
  breakout label alone; each game's breakout probability is the
  lognormal crossing probability of 100k. Weights were fitted on
  the kit's 12 public practice snapshots and validated
  leave-one-snapshot-out.
- **Week kind from averaged drift.** The week signal averages the
  median log growth of established games with the same statistic
  over eligible games, which separates quiet weeks from normal
  weeks far more cleanly than established games alone (practice
  gap: quiet at most -0.0031, normal at least +0.0055, viral about
  +0.03, nothing-breaks-out about -0.018).
- **Kind-mixture list length.** The breakout-count distribution is
  the week-kind posterior mixed over each kind's count range
  (quiet 2-4, normal 4-8, viral 11-18, none 0), because the
  simulation keeps a week only when its count falls in range. The
  program enumerates every pick subset under the independent model
  conditioned on each total and chooses the list length maximising
  expected points over the 0.2/0.4/0.6 pass bars and the empty-list
  case; confident quiet weeks cap the list at 2 picks.

## Local results (kit grade-local, process driver)

All 13 public cases pass: dev score 100 of 100, regrade reproduced
byte for byte. Leave-one-snapshot-out on the 12 practice weeks
scores 69 of 69 hidden-style points (every breakout week clears the
0.6 bar out of sample; the thinnest margin is p04 at 0.601).
Runtime is about 0.06-0.34 s per case against the 2 s cap. See
`test-results.md` for the full run and the variant comparison.
MIT licensed.
