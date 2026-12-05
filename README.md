[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — rank the next Roblox breakout

**Per-archetype k-NN forecasters that rank the under-25k-visit games most likely to pass 100,000 visits in the next 30 days — and, crucially, decide how many to list.**

A game is eligible when it has under 25,000 visits; it breaks out when it reaches 100,000 within 30 days. The score rewards correct picks, rewards them more the higher they sit, and punishes extra wrong picks once the list is longer than the breakout count — so on a quiet week (2 breakouts) even a perfect ranker emitting 10 picks scores only 0.36. List length is the biggest lever in this bounty, not ranking.

## How it works

1. **Candidates.** Eligible games younger than 60 days. In the 12 practice weeks all 68 breakouts were under 60 days old (872 eligible games aged 60+ produced zero breakouts); older games with spikes only displace real picks.
2. **Per-archetype k-NN forecasters.** A new launch (11+ days with zero visits in the 14-day window) is scored by its own k-NN (k = 15, σ = 0.40) over the 222 launch practice games, using 15 launch-suited features — favorites/session/level driven, with the non-zero-window slope and growth-from-first-non-zero-day features doing the work that a launch ramp's slope cannot. Every other young eligible game is scored by the grower k-NN (k = 40, σ = 0.55) over the 1,231 grower practice games with 19 features — recent level (`log_last7`, `log_recent3`), growth (`slope`, `slope7`, `slope_ma3`, `accel`), shape (`log_ratio`, `log_r3`, `mono`, `spike`, `last3_vs_max7`), staying power (`fav`, `session`, `fav_x_slope`), and age (`log_age`, `age_lt30`, `zeros`). Each regression predicts log future 30-day visits; P(breakout) = Φ((pred − log(100000 − visits)) / σ). Splitting the archetypes is worth +0.27 LOWO over the single k-NN of v1.
3. **Week-kind inference.** From the established games (visits ≥ 25,000): the median per-game log-slope and the day-13/day-0 visit ratio. Practice weeks: none 0.81–0.82 / −0.022…−0.025; quiet 0.93–1.03 / −0.012…−0.003; normal 1.02–1.21 / −0.0002…+0.003; viral 1.36–1.71 / +0.026…+0.027. A no-breakout call needs BOTH signals to agree (slope < −0.018 AND ratio < 0.88); if they disagree the week is treated as quiet — a short list, never an empty one.
4. **List-length choice.** For L = 0..10 the expected score is computed from the picks' P values and the inferred kind's breakout-count range (quiet 2–3, normal 4–8, viral 11–18, none 0); the argmax L is emitted. A perfect ranker on a 2-breakout week wants L = 2, on a viral week L = 10.
5. **Compact training data.** `train.json` stores each feature and target as an integer scaled by 100 (two decimals of precision) instead of a float, shrinking the dossier from 167,585 bytes (v1) to 97,502 bytes (−42%) at a LOWO cost of ~0.06.

## Why this shape

Breakouts are games that **accelerate**, not games already running hot: the median breakout's recent daily visits are only 20% of the daily rate it needs to reach 100k, so level alone is useless. What separates future breakouts from look-alikes is smooth sustained growth (high `mono`, low `spike`) plus staying power (favorites share 0.07 vs 0.05, sessions 17 vs 13 min). New launches are a different animal — a launch ramp's slope measures the ramp, not growth, so launches get their own model keyed on favorites and first-day level. About 6% of breakouts are flat at snapshot and start rising only afterwards — accepted as irreducible misses.

## Validation

Leave-one-week-out of the shipped program (model refit on 11 weeks, tested on the held-out week):

| week | kind | breakouts | score | list | pass @0.4 |
|------|------|----------:|------:|-----:|-----------|
| p01 | quiet | 2 | 0.30 | 3 | no |
| p02 | quiet | 2 | 0.47 | 3 | yes |
| p03 | quiet | 3 | 0.77 | 3 | yes |
| p04 | normal | 5 | 0.70 | 4 | yes |
| p05 | normal | 4 | 0.83 | 4 | yes |
| p06 | normal | 7 | 0.57 | 5 | yes |
| p07 | viral | 15 | 0.81 | 10 | yes |
| p08 | viral | 14 | 0.80 | 10 | yes |
| p09 | viral | 16 | 0.85 | 10 | yes |
| p10 | none | 0 | 1.00 | 0 | yes |
| p11 | none | 0 | 1.00 | 0 | yes |
| p12 | none | 0 | 1.00 | 0 | yes |

**LOWO total 9.09/12, 11/12 passes @0.4, 12/12 @0.2, 9/12 @0.6** (v1: 8.88/12). No-breakout detection 3/3 with both drift signals agreeing; no false empty on any breakout week.

Dev grade (`grade-local`, in-sample): **13/13 tests passed, 100/100 points**. Runtime 0.04–0.23 s per case locally including interpreter start (cap 2 s); two runs produce byte-identical outputs.

## Files

- `main.py` — the forecaster (Python 3.13, stdlib only)
- `train.json` — fitted data: 222 launch + 1,231 grower practice games with standardisation params (integer-scaled, ×100)
- `README.md` — this file
- `LICENSE` — MIT

## Run it

```sh
python3 main.py snapshot.in ranked.out
# or with the grading harness env vars:
#   MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## License

MIT — see `LICENSE`.
