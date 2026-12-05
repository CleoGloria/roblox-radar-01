#!/usr/bin/env python3
"""Undervisited Radar v2 — rank the next Roblox breakout.

Reads one snapshot (games with 14 days of daily visits) and writes the
ranked shortlist of eligible games (visits < 25,000, younger than 60 days)
most likely to reach 100,000 visits within the next 30 days.

Method (v2 changes vs v1)
--------------------------
1. Candidates: eligible games younger than 60 days. In the 12 practice
   weeks every breakout was < 60 days old; older games with spikes only
   displace real picks.
2. Per-archetype k-NN forecasters: a new launch (11+ days with zero
   visits in the 14-day window) is scored by its own k-NN (k = 15,
   sigma = 0.40) over the 222 launch practice games, using 15
   launch-suited features (favorites/session/level driven; the slope
   features of a launch ramp are noise, so the non-zero-window slope
   and growth-from-first-non-zero-day features do that work instead).
   Every other young eligible game is scored by the grower k-NN
   (k = 40, sigma = 0.55) over the 1,231 grower practice games with
   the v1 19-feature set. Each k-NN regression predicts log(future
   30-day visits); P(breakout) = Phi((pred - log(100000 - visits))
   / sigma). Splitting the archetypes is worth +0.27 LOWO over the
   single v1 k-NN (8.88 -> 9.15 unquantized).
3. Week-kind inference: from the established games (visits >= 25,000)
   the median per-game log-slope and the day-13/day-0 visit ratio. A
   no-breakout call needs BOTH signals to agree (slope < -0.018 AND
   ratio < 0.88); if they disagree the week is treated as quiet.
4. List-length choice: for L = 0..10 the expected score is computed
   from the picks' P values and the inferred kind's breakout-count
   range (quiet 2-3, normal 4-8, viral 11-18, none 0); the argmax L
   is emitted. The quiet range narrowed from v1's 2-4 to 2-3: quiet
   weeks have 2-4 breakouts, but the expected-score choice with the
   wider range over-emitted on 2-breakout weeks. List length, not
   ranking, is the biggest lever in this bounty.
5. Compact training data: train.json stores each feature and target
   as an integer scaled by 100 (two decimals of precision) instead of
   a float, shrinking the dossier from 167,585 bytes to ~99 KB
   (-41%) at a LOWO cost of ~0.06 (9.15 -> 9.09).

Usage
-----
    python3 main.py                # reads MAKEFUN_INPUT_DIR/<id>.in,
                                   # writes MAKEFUN_OUTPUT_DIR/<id>.out
                                   # (defaults /input and /output)
    python3 main.py in.json out.json

Python 3.13, standard library only. Deterministic: fixed tie-breaks,
no randomness, no wall-clock or environment dependence in the output.
"""
import json
import math
import os
import sys
from operator import mul

MAX_VISITS = 25000
MAX_AGE = 60
BREAKOUT = 100000
LAUNCH_ZEROS = 11

W = [1.0 / math.log2(i + 2) for i in range(10)]
KB = {"quiet": (2, 3), "normal": (4, 5, 6, 7, 8),
      "viral": tuple(range(11, 19)), "none": (0,)}

GROW_FEATS = ["log_last7", "log_recent3", "slope", "slope7", "slope_ma3",
              "slope_ma3_7", "log_ratio", "log_r3", "fav", "session",
              "log_age", "age_lt30", "zeros", "mono", "last3_vs_max7",
              "spike", "accel", "growth_x_level", "fav_x_slope"]
LAUNCH_FEATS = ["log_last7", "log_recent3", "fav", "session", "log_age",
                "zeros", "mono", "spike", "slope_nz", "growth_nz",
                "fav_x_launch", "last3share", "log_first_nz_val",
                "log_ratio", "log_r3"]
# (k, sigma) per archetype.
PARAMS = {"launch": (15, 0.40), "grow": (40, 0.55)}


def log_slope(vals):
    pts = [(i, math.log(v)) for i, v in enumerate(vals) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0


def ma3(d):
    return [sum(d[max(0, i - 1):i + 2]) / len(d[max(0, i - 1):i + 2])
            for i in range(len(d))]


def feats(g):
    """Feature dict of one game's 14-day history (superset for both groups)."""
    d = g["daily_visits"]
    n = len(d)
    last7 = sum(d[-7:]) / 7
    first7 = sum(d[:7]) / 7
    recent3 = sum(d[-3:]) / 3
    age = g["days_since_release"]
    nz = [i for i, v in enumerate(d) if v > 0]
    nnz = len(nz)
    m3 = ma3(d)
    mono = sum(1 for i in range(1, n) if m3[i] >= m3[i - 1]) / max(1, n - 1)
    first3nz = (sum(d[i] for i in nz[:3]) / max(1, min(3, nnz))
                if nnz else 0.0)
    f = {
        "log_last7": math.log(max(1, last7)),
        "log_recent3": math.log(max(1, recent3)),
        "slope": log_slope(d),
        "slope7": log_slope(d[-7:]),
        "slope_ma3": log_slope(m3),
        "slope_ma3_7": log_slope(m3[-7:]),
        "log_ratio": math.log(max(0.02, last7 / max(1, first7))),
        "log_r3": math.log(max(0.02, recent3 / max(1, sum(d[:3]) / 3))),
        "fav": g["favorites"] / max(1, g["visits"]),
        "session": g["avg_session_min"],
        "log_age": math.log(max(1, age)),
        "age_lt30": 1.0 if age < 30 else 0.0,
        "zeros": sum(1 for v in d if v == 0),
        "mono": mono,
        "last3_vs_max7": recent3 / max(1, max(d[-7:])),
        "spike": max(d) / max(1, sum(d) / n),
        "slope_nz": log_slope([d[i] for i in nz]) if nnz >= 2 else 0.0,
        "growth_nz": math.log(max(0.02, recent3 / max(1, first3nz))),
        "last3share": sum(d[-3:]) / max(1, sum(d)),
        "log_first_nz_val": math.log(max(1, d[nz[0]])) if nz else 0.0,
    }
    # Interactions: sustained acceleration and staying power x growth.
    f["accel"] = f["slope7"] - f["slope"]
    f["growth_x_level"] = f["slope_ma3"] * f["log_last7"]
    f["fav_x_slope"] = f["fav"] * f["slope_ma3"]
    f["fav_x_launch"] = f["fav"] * (1.0 if f["zeros"] >= LAUNCH_ZEROS else 0.0)
    return f


def drift_of(snap):
    """Established games' drift: (day-13/day-0 ratio, last-3/first-3 ratio)."""
    est = [g for g in snap["games"] if g["visits"] >= MAX_VISITS]
    if not est:
        return 1.0, 1.0
    d0 = sum(g["daily_visits"][0] for g in est)
    d13 = sum(g["daily_visits"][-1] for g in est)
    f3 = sum(sum(g["daily_visits"][:3]) for g in est)
    l3 = sum(sum(g["daily_visits"][-3:]) for g in est)
    return d13 / max(1, d0), l3 / max(1, f3)


def kind_probs(d13, l3, med_slope):
    """Week-kind probabilities from the established games' drift.

    Practice weeks (3 per kind): none d13 0.81-0.82 / slope -0.022..-0.025;
    quiet 0.93-1.03 / -0.012..-0.003; normal 1.02-1.21 / -0.0002..+0.003;
    viral 1.36-1.71 / +0.026..+0.027. A no-breakout call needs BOTH
    signals to agree (slope < -0.018 AND d13 < 0.88); if they disagree
    the week is treated as quiet (short list, never empty).
    """
    if med_slope < -0.018 and d13 < 0.88:
        return {"none": 0.94, "quiet": 0.06}
    if med_slope < -0.018:
        return {"quiet": 0.75, "normal": 0.22, "none": 0.03}
    if med_slope > 0.015:
        return {"viral": 0.92, "normal": 0.08}
    if l3 < 1.0 and d13 < 1.05:
        return {"quiet": 0.75, "normal": 0.22, "none": 0.03}
    if l3 < 1.20 and d13 < 1.28:
        return {"normal": 0.72, "quiet": 0.25, "viral": 0.03}
    return {"normal": 0.55, "viral": 0.40, "quiet": 0.05}


def expected_score(probs, length, kp):
    """Expected checker score of emitting the top `length` picks."""
    if length == 0:
        return kp.get("none", 0.0)
    gain = sum(probs[i] * W[i] for i in range(min(length, len(probs))))
    denom = 0.0
    for kind, pk in kp.items():
        for b in KB[kind]:
            denom += pk / len(KB[kind]) * sum(W[:max(length, min(b, 10))])
    return gain / max(denom, 1e-9)


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def resolve_paths(argv):
    """Return (input_path, output_path) from argv or the MAKEFUN env."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) == 2:
        return argv[1], argv[1] + ".out"
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in %s" % in_dir)
    case = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, case + ".out")


def load_group(model, key, feat_names):
    """Standardised training rows for one archetype.

    Rows are stored as integers scaled by model['scale'] (two decimals
    of precision); mu/sd are plain floats. Returns (train, mu, sd).
    """
    grp = model[key]
    scale = model["scale"]
    mu, sd = grp["mu"], grp["sd"]
    train = []
    for r in grp["rows"]:
        x = tuple((r[j] / scale - mu[j]) / sd[j]
                  for j in range(len(feat_names)))
        train.append((x, r[-1] / scale, sum(v * v for v in x)))
    return train, mu, sd


def main(argv):
    in_path, out_path = resolve_paths(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "train.json"), encoding="utf-8") as fh:
        model = json.load(fh)
    launch_train, launch_mu, launch_sd = load_group(model, "launch", LAUNCH_FEATS)
    grow_train, grow_mu, grow_sd = load_group(model, "grow", GROW_FEATS)

    with open(in_path, encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    d13, l3 = drift_of(snap)
    est = [g for g in games if g["visits"] >= MAX_VISITS]
    if est:
        slopes = sorted(log_slope(g["daily_visits"]) for g in est)
        m = len(slopes)
        med_slope = (slopes[m // 2] if m % 2 else
                     (slopes[m // 2 - 1] + slopes[m // 2]) / 2.0)
    else:
        med_slope = 0.0
    kp = kind_probs(d13, l3, med_slope)

    cand = []
    for g in games:
        if g["visits"] >= MAX_VISITS or g["days_since_release"] >= MAX_AGE:
            continue
        f = feats(g)
        if f["zeros"] >= LAUNCH_ZEROS:
            train, feat_names = launch_train, LAUNCH_FEATS
            mu, sd = launch_mu, launch_sd
            k, sigma = PARAMS["launch"]
        else:
            train, feat_names = grow_train, GROW_FEATS
            mu, sd = grow_mu, grow_sd
            k, sigma = PARAMS["grow"]
        x = tuple((f[kk] - mu[j]) / sd[j]
                  for j, kk in enumerate(feat_names))
        xn = sum(v * v for v in x)
        # Distance-weighted k-NN regression; dist^2 = |x|^2 + |t|^2 - 2 x.t
        dists = []
        for tx, ty, tn in train:
            dists.append((xn + tn - 2.0 * sum(map(mul, x, tx)), ty))
        dists.sort(key=lambda t: t[0])
        num = den = 0.0
        for dist, ty in dists[:k]:
            wgt = 1.0 / (dist + 0.5)
            num += wgt * ty
            den += wgt
        pred = num / den
        need = math.log(max(1, BREAKOUT - g["visits"]))
        cand.append((phi((pred - need) / sigma), g["id"]))
    # Highest P first; game id breaks ties deterministically.
    cand.sort(key=lambda c: (-c[0], c[1]))
    probs = [c[0] for c in cand]
    best_l = max(range(0, min(10, len(cand)) + 1),
                 key=lambda L: expected_score(probs, L, kp))
    ranked = [c[1] for c in cand[:best_l]]
    # Defensive: only eligible, unique, at most 10 ids.
    seen = set()
    clean = []
    eligible = {g["id"] for g in games if g["visits"] < MAX_VISITS}
    for gid in ranked:
        if gid in eligible and gid not in seen:
            seen.add(gid)
            clean.append(gid)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": clean[:10]}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
