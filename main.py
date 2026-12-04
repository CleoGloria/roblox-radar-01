#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} (at most 10
eligible game ids, likeliest breakout first) to /output/<id>.out.

Method (see BUILD.md for the full write-up):
  * Eligible games are those with visits < 25,000.  In the 12 public practice
    weeks every breakout was younger than 60 days, so games 60+ days old are
    never picked (they are still read, just filtered from the ranking).
  * Each candidate is scored by a k-nearest-neighbour regression (k=40) over
    19 features of its 14-day visit history, fitted on the 12 public practice
    snapshots (1,453 young eligible games, target = log of the visits gained
    in the 30 days after the snapshot).  The prediction is turned into
    P(breakout) = P(visits + next-30-days >= 100,000) with a normal residual
    model (sigma = 0.55).
  * The platform's week kind (quiet / normal / viral / no-breakout) is inferred
    from the drift of the established games (visits >= 25,000): their median
    log-slope and their day-13 vs day-0 and last-3 vs first-3 visit ratios.
    The list length (0..10, including the empty list on a likely no-breakout
    week) is chosen to maximise the expected checker score under that
    week-kind distribution.
  * Pure standard library, deterministic (fixed tie-breaks, no randomness),
    no network, no reads outside this repository and /input.

Usage (as the grader runs it):  python3 main.py
  Input dir:  $MAKEFUN_INPUT_DIR or /input   (one <id>.in file)
  Output dir: $MAKEFUN_OUTPUT_DIR or /output (writes <id>.out)
  For local testing: python3 main.py <input.in> [<output.out>]
"""

import json
import math
import os
import statistics
import sys
from operator import mul

# --- fitted constants (from the 12 public practice snapshots) -----------------
K = 40                 # k-NN neighbours
SIGMA = 0.55           # residual std of log future visits (k-NN, practice data)
AGE_LIMIT = 60         # days since release; no practice breakout was this old
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
W = [1.0 / math.log2(i + 2) for i in range(10)]  # checker rank weights

# Week-kind breakout-count ranges, from the bounty rules.
KIND_B = {
    "quiet": [2, 3, 4],
    "normal": [4, 5, 6, 7, 8],
    "viral": list(range(11, 19)),
    "none": [0],
}


def log_slope(vals):
    """Log-linear slope of daily visits over the days with visits > 0."""
    pts = [(i, math.log(v)) for i, v in enumerate(vals) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def moving_avg3(d):
    return [sum(d[max(0, i - 1):i + 2]) / len(d[max(0, i - 1):i + 2])
            for i in range(len(d))]


def features(g, drift_l3):
    """19 features of one game. Must match the order in train.json."""
    d = g["daily_visits"]
    n = len(d)
    last7 = sum(d[-7:]) / 7.0 if n >= 7 else sum(d) / max(1, n)
    first7 = sum(d[:7]) / 7.0 if n >= 7 else sum(d) / max(1, n)
    recent3 = sum(d[-3:]) / 3.0 if n >= 3 else sum(d) / max(1, n)
    age = g["days_since_release"]
    nz = [i for i, v in enumerate(d) if v > 0]
    m3 = moving_avg3(d)
    mono = (sum(1 for i in range(1, n) if m3[i] >= m3[i - 1]) / max(1, n - 1)) if n > 1 else 0.0
    s_ma3 = log_slope(m3)
    return {
        "log_last7": math.log(max(1, last7)),
        "log_recent3": math.log(max(1, recent3)),
        "slope": log_slope(d),
        "slope7": log_slope(d[-7:]),
        "slope_ma3": s_ma3,
        "slope_ma3_7": log_slope(m3[-7:]),
        "log_ratio": math.log(max(0.02, last7 / max(1, first7))),
        "log_r3": math.log(max(0.02, recent3 / max(1, sum(d[:3]) / 3.0))),
        "fav": g["favorites"] / max(1, g["visits"]),
        "session": g["avg_session_min"],
        "log_age": math.log(max(1, age)),
        "age_lt30": 1.0 if age < 30 else 0.0,
        "zeros": float(sum(1 for v in d if v == 0)),
        "mono": mono,
        "last3_vs_max7": recent3 / max(1, max(d[-7:])) if n else 0.0,
        "spike": max(d) / max(1, sum(d) / n) if n else 0.0,
        "accel": log_slope(d[-7:]) - log_slope(d),
        "growth_x_level": s_ma3 * math.log(max(1, last7)),
        "fav_x_slope": (g["favorites"] / max(1, g["visits"])) * s_ma3,
    }


def drift_stats(snap):
    """Platform drift from the established games (visits >= 25,000)."""
    games = snap["games"]
    est = [g for g in games if g["visits"] >= ELIGIBLE_VISITS] or games
    d0 = sum(g["daily_visits"][0] for g in est if g["daily_visits"])
    d13 = sum(g["daily_visits"][-1] for g in est if g["daily_visits"])
    f3 = sum(sum(g["daily_visits"][:3]) for g in est)
    l3 = sum(sum(g["daily_visits"][-3:]) for g in est)
    med_slope = statistics.median([log_slope(g["daily_visits"]) for g in est]) if est else 0.0
    return d13 / max(1, d0), l3 / max(1, f3), med_slope


def kind_probs(d13, l3, med_slope):
    """P(week kind) from the three drift signals.

    Practice weeks: no-breakout d13 0.81-0.82 / med-slope -0.022..-0.025;
    quiet d13 0.93-1.03 / med-slope -0.012..-0.003; normal d13 1.02-1.21 /
    med-slope -0.0002..+0.003; viral d13 1.36-1.71 / med-slope +0.026..+0.027.
    Both signals must agree for a no-breakout call: a week whose median slope
    is very negative but whose day-13/day-0 ratio is not is treated as quiet.
    """
    if med_slope < -0.018 and d13 < 0.88:
        return {"none": 0.94, "quiet": 0.06}
    if med_slope > 0.015:
        return {"viral": 0.92, "normal": 0.08}
    if l3 < 1.0 and d13 < 1.05:
        return {"quiet": 0.75, "normal": 0.22, "none": 0.03}
    if l3 < 1.20 and d13 < 1.28:
        return {"normal": 0.72, "quiet": 0.25, "viral": 0.03}
    return {"normal": 0.55, "viral": 0.40, "quiet": 0.05}


def expected_score(probs, length, kp):
    """Expected checker score for a list of `length` picks with sorted
    breakout probabilities `probs`, under week-kind probabilities `kp`."""
    if length == 0:
        return kp.get("none", 0.0)
    gain = sum(probs[i] * W[i] for i in range(min(length, len(probs))))
    denom = 0.0
    for kind, pk in kp.items():
        bs = KIND_B[kind]
        for b in bs:
            denom += pk / len(bs) * sum(W[:max(length, min(b, 10))])
    return gain / max(denom, 1e-9)


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "train.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def fallback_rank(games):
    """If the fitted model cannot load, rank by a simple growth heuristic."""
    def key(g):
        d = g["daily_visits"]
        last7 = sum(d[-7:]) / 7.0 if len(d) >= 7 else sum(d) / max(1, len(d))
        return math.log(max(1, last7)) + 12.0 * log_slope(moving_avg3(d))
    ranked = sorted(
        (g for g in games
         if g["visits"] < ELIGIBLE_VISITS and g["days_since_release"] < AGE_LIMIT),
        key=lambda g: (-key(g), g["id"]))
    return [g["id"] for g in ranked[:10]]


def rank_games(snap):
    d13, l3, med_slope = drift_stats(snap)
    kp = kind_probs(d13, l3, med_slope)
    games = snap["games"]
    try:
        model = load_model()
        feat_names = model["features"]
        mu = model["mu"]
        sd = model["sd"]
        train = []
        for row in model["rows"]:
            flat = row[0] + [row[1]] if isinstance(row[0], list) else row
            x = tuple((flat[j] - mu[j]) / sd[j] for j in range(len(feat_names)))
            train.append((x, flat[-1], sum(v * v for v in x)))
    except Exception:
        return fallback_rank(games)

    cand = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS or g["days_since_release"] >= AGE_LIMIT:
            continue
        f = features(g, l3)
        x = tuple((f[name] - mu[j]) / sd[j] for j, name in enumerate(feat_names))
        xn = sum(v * v for v in x)
        # k-NN: distance-weighted mean of log future visits.
        # dist^2 = |x|^2 + |t|^2 - 2 x.t  (dot product via C-speed map/mul)
        dists = sorted(
            (xn + tn - 2.0 * sum(map(mul, x, tx)), ty) for tx, ty, tn in train)
        num = den = 0.0
        for dist, ty in dists[:K]:
            wgt = 1.0 / (dist + 0.5)
            num += wgt * ty
            den += wgt
        pred = num / den if den else 0.0
        need = math.log(max(1, BREAKOUT_VISITS - g["visits"]))
        z = (pred - need) / SIGMA
        p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        cand.append((p, pred, g["id"]))
    cand.sort(key=lambda c: (-c[0], -c[1], c[2]))
    probs = [c[0] for c in cand]
    best_len = max(range(0, 11), key=lambda L: expected_score(probs, L, kp))
    return [c[2] for c in cand[:best_len]]


def find_input(input_dir):
    try:
        names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if not names:
        return None
    return os.path.join(input_dir, names[0])


def main():
    if len(sys.argv) >= 2:
        in_path = sys.argv[1]
        out_path = sys.argv[2] if len(sys.argv) >= 3 else None
    else:
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        in_path = find_input(input_dir)
        if in_path is None:
            return 0
        stem = os.path.splitext(os.path.basename(in_path))[0]
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, stem + ".out")
    if out_path is None:
        out_path = os.path.splitext(in_path)[0] + ".out"
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
    except Exception:
        snap = {"games": []}
    ranked = rank_games(snap) if snap.get("games") else []
    # Defensive validation: the checker fails the whole test on an invalid
    # answer, so drop anything ineligible, duplicated or unknown.
    eligible = {g["id"] for g in snap.get("games", [])
                if g.get("visits", 10 ** 9) < ELIGIBLE_VISITS}
    seen = set()
    clean = []
    for gid in ranked:
        if gid in eligible and gid not in seen:
            seen.add(gid)
            clean.append(gid)
    ranked = clean[:10]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
