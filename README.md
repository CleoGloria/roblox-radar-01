[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/CleoGloria/roblox-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — rank the next Roblox breakout

A forecaster for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox
Breakout"**. Given one snapshot of Roblox games (total visits, favorites, session
length, age, and 14 days of daily visits), it ranks the under-25,000-visit games
most likely to pass 100,000 visits within the next 30 days.

## How it works

1. **Candidates.** Only games with `visits < 25,000` are eligible. Games 60+ days
   old are never picked: in all 12 public practice weeks, every breakout was
   younger than 60 days.
2. **k-NN forecaster.** Each candidate is scored by a k-nearest-neighbour
   regression (k = 40) over 19 features of its 14-day history — growth slopes
   (raw, last-7, 3-day-smoothed), recent level, favorites ratio, session length,
   age, launch shape, spike/fade shape, and interactions — fitted on the 12
   public practice snapshots (1,453 young eligible games; target = log of the
   visits gained in the 30 days after the snapshot, from the kit's published
   outcomes). The prediction becomes P(breakout) via a normal residual model
   (σ = 0.55).
3. **Week-kind inference + list length.** The platform's week kind (quiet /
   normal / viral / no-breakout) is inferred from the drift of the established
   games (visits ≥ 25,000): their median log-slope and day-13/day-0 visit ratio.
   The list length (0–10, including the empty list on a likely no-breakout
   week) is chosen to maximise the expected checker score under that
   week-kind's breakout-count distribution — list length, not ranking, is the
   biggest lever in this bounty, because every pick past the breakout count
   only grows the score's denominator.

## Files

- `main.py` — the entry (Python 3.13, standard library only). Reads
  `/input/<id>.in`, writes `{"ranked": [...]}` to `/output/<id>.out`.
  Deterministic, no network, ~0.3 s per case.
- `train.json` — the fitted k-NN training rows (19 features + target) with
  standardisation constants, derived from the kit's public practice examples.
- `LICENSE` — MIT.

## Validation

- `grade-local` (process driver): **13/13 dev examples pass, 100/100 points**;
  L1 regrade reproduced byte for byte.
- Leave-one-week-out validation (honest estimate, model refit on 11 weeks and
  tested on the held-out week): **11/12 practice weeks pass at the 0.4 bar**,
  mean score 0.74; no-breakout detection 3/3. See `BUILD.md` for the full table.
