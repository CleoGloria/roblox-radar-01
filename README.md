[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — rank the next Roblox breakout

**A k-NN forecaster that ranks the under-25k-visit games most likely to pass 100,000 visits in the next 30 days — and, crucially, decides how many to list.**

A game is eligible when it has under 25,000 visits; it breaks out when it reaches 100,000 within 30 days. The score rewards correct picks, rewards them more the higher they sit, and punishes extra wrong picks once the list is longer than the breakout count — so on a quiet week (2 breakouts) even a perfect ranker emitting 10 picks scores only 0.36. List length is the biggest lever in this bounty, not ranking.

## How it works

1. **Candidates.** Eligible games younger than 60 days. In the 12 practice weeks all 68 breakouts were under 60 days old (872 eligible games aged 60+ produced zero breakouts); older games with spikes only displace real picks.
2. **k-NN forecaster.** Each candidate's 14-day history becomes 19 features — recent level (`log_last7`, `log_recent3`), growth (`slope`, `slope7`, `slope_ma3`, `accel`), shape (`log_ratio`, `log_r3`, `mono`, `spike`, `last3_vs_max7`), staying power (`fav`, `session`, `fav_x_slope`), and age (`log_age`, `age_lt30`, `zeros`) — standardised with the practice weeks' mean/std. A distance-weighted k-NN regression (k = 40, weight `1/(d² + 0.5)`) over the 1,453 young eligible practice games in `train.json` predicts log future 30-day visits; P(breakout) = Φ((pred − log(100000 − visits)) / 0.55).
3. **Week-kind inference.** From the established games (visits ≥ 25,000): the median per-game log-slope and the day-13/day-0 visit ratio. Practice weeks: none 0.81–0.82 / −0.022…−0.025; quiet 0.93–1.03 / −0.012…−0.003; normal 1.02–1.21 / −0.0002…+0.003; viral 1.36–1.71 / +0.026…+0.027. A no-breakout call needs BOTH signals to agree (slope < −0.018 AND ratio < 0.88); if they disagree the week is treated as quiet — a short list, never an empty one.
4. **List-length choice.** For L = 0..10 the expected score is computed from the picks' P values and the inferred kind's breakout-count range (quiet 2–4, normal 4–8, viral 11–18, none 0); the argmax L is emitted. A perfect ranker on a 2-breakout week wants L = 2, on a viral week L = 10.

## Why this shape

Breakouts are games that **accelerate**, not games already running hot: the median breakout's recent daily visits are only 20% of the daily rate it needs to reach 100k, so level alone is useless. What separates future breakouts from look-alikes is smooth sustained growth (high `mono`, low `spike`) plus staying power (favorites share 0.07 vs 0.05, sessions 17 vs 13 min). About 6% of breakouts are flat at snapshot and start rising only afterwards — accepted as irreducible misses.

## Validation

Leave-one-week-out (model refit on 11 weeks, tested on the held-out week):

| week | kind | breakouts | score | list | pass @0.4 |
|------|------|----------:|------:|-----:|-----------|
| p01 | quiet | 2 | 0.47 | 3 | yes |
| p02 | quiet | 2 | 0.39 | 4 | no (just under) |
| p03 | quiet | 3 | 0.77 | 3 | yes |
| p04 | normal | 5 | 0.70 | 5 | yes |
| p05 | normal | 4 | 0.64 | 4 | yes |
| p06 | normal | 7 | 0.52 | 5 | yes |
| p07 | viral | 15 | 0.78 | 10 | yes |
| p08 | viral | 14 | 0.80 | 10 | yes |
| p09 | viral | 16 | 0.82 | 10 | yes |
| p10 | none | 0 | 1.00 | 0 | yes |
| p11 | none | 0 | 1.00 | 0 | yes |
| p12 | none | 0 | 1.00 | 0 | yes |

**LOWO total 8.88/12, 11/12 passes @0.4.** For comparison, the same pipeline with a logistic regression instead of k-NN scored 3.96/12, and a plain 10-list with the k-NN ranking scored 4.69/12 — the list-length policy is worth more than the ranker. No-breakout detection 3/3 with both drift signals agreeing; no false empty on any breakout week.

Dev grade (`grade-local`, in-sample): **13/13 tests passed, 100/100 points**. Runtime 0.23–0.36 s per case locally including interpreter start (cap 2 s); two runs produce byte-identical outputs.

## Files

- `main.py` — the forecaster (Python 3.13, stdlib only)
- `train.json` — fitted data: 1,453 practice games × 19 features + target log future 30-day visits, with standardisation params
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
