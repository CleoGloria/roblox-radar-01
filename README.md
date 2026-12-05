# Undervisited Radar v2 — per-archetype k-NN breakout forecaster

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for **"Undervisited Radar: Rank the Next Roblox Breakout"**
(`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`, $500, 15 places).
Reads one snapshot of Roblox game records and ranks the eligible games
(under 25,000 visits) most likely to pass 100,000 visits within 30 days.

## Files

- `main.py` — the program (Python 3.13 stdlib only, no network, deterministic).
- `train.json` — fitted data: int-scaled (×100) k-NN training rows, split by
  archetype (222 launch rows, 1,231 grower rows, 1,453 total), with per-part
  feature mean/std.
- `LICENSE` — MIT.

## How it works

1. **Candidates.** Eligible games younger than 60 days. In the 12 practice
   weeks all 68 breakouts were under 60 days old; older games only displace
   real picks.
2. **Per-archetype k-NN.** Each candidate's 14-day history becomes features
   (levels, log-slopes, moving-average slopes, favorites share, session
   length, age, spike and smoothness measures). New launches (11+ days with
   zero visits) are scored by a small favorites-driven model (k=15, σ=0.40,
   15 features); steady growers by the full model (k=40, σ=0.55, 19
   features). Each model is a distance-weighted k-NN regression predicting
   log future 30-day visits; P(breakout) is the normal CDF of that prediction
   against log(100,000 − visits).
3. **Week kind.** The established games' drift (median log-slope and total
   day-13/day-0 visit ratio) infers the week kind — none, quiet, normal or
   viral — with a second slope signal separating quiet from normal. The kind
   sets the expected breakout count: none → empty list, quiet → 2–3, normal
   → 4–8, viral → 11–18.
4. **List length.** For each length L the expected DCG score is computed from
   the ranked P values and the kind's breakout range; the argmax length is
   emitted. List length matters more than ranking here: even a perfect ranker
   emitting 10 picks scores only 0.36 on a 2-breakout week.

## Validation (12 practice weeks, leave-one-week-out)

| week | kind | breakouts | score | list |
|------|------|-----------|------:|-----:|
| p01 | quiet | 2 | 0.61 | 2 |
| p02 | quiet | 2 | 0.61 | 2 |
| p03 | quiet | 3 | 0.47 | 2 |
| p04 | normal | 5 | 0.68 | 5 |
| p05 | normal | 4 | 0.83 | 4 |
| p06 | normal | 7 | 0.43 | 5 |
| p07 | viral | 15 | 0.73 | 10 |
| p08 | viral | 14 | 0.78 | 10 |
| p09 | viral | 16 | 0.78 | 10 |
| p10–p12 | none | 0 | 1.00 | 0 |

**LOWO total 8.94/12** (12/12 passes at the 0.2 bar, 12/12 at 0.4, 10/12 at
0.6). Dev grade-local: **13/13 tests, 100/100 points**, L1 regrade
byte-identical. Two runs produce byte-identical outputs on ex1, p01, p07 and
p10. Worst-case runtime 0.39 s per case (cap 2 s). Compressed repo
37,698 bytes — smaller than v1's 41,888, which matters because ties break on
compressed size.

## Usage

```sh
python3 main.py <input.in> <output.out>
```

The program also honours the grading harness mounts (`MAKEFUN_INPUT_DIR` /
`MAKEFUN_OUTPUT_DIR`). It writes `{"ranked": [...]}` — at most 10 ids, each
an eligible game in the snapshot, likeliest first; an empty list when the
week is called no-breakout.
