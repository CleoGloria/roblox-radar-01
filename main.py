#!/usr/bin/env python3
"""Undervisited Radar v2 — per-archetype k-NN breakout forecaster.

Reads one snapshot (JSON: {"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [...]} — at most 10 eligible game ids (visits < 25,000, younger
than 60 days), likeliest breakout first. A breakout is an eligible game
whose visits reach 100,000 within 30 days after the snapshot.

Model: distance-weighted k-NN regression over the practice weeks, predicting
log(future 30-day visits) from 14-day history features, split by archetype —
new launches (11+ zero days) get their own small, favorites-driven model,
steady growers get the full 19-feature model. P(breakout) is the normal CDF
of the predicted log-visits against log(100000 - visits). The week kind is
inferred from the established games' drift (none/quiet/normal/viral) and
sets the expected breakout count, which picks the list length by expected
DCG score. Python 3.13 stdlib only, no network, deterministic.
"""

import json
import math
import os
import sys
from operator import mul

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
MAX_AGE = 60
LAUNCH_ZEROS = 11

K_GROW, SIGMA_GROW = 40, 0.55
K_LAUNCH, SIGMA_LAUNCH = 15, 0.40

# Expected breakout-count ranges per week kind (from the practice weeks).
KB = {
    "none": (0,),
    "quiet": (2, 3),
    "normal": (4, 5, 6, 7, 8),
    "viral": tuple(range(11, 19)),
}

# Rank weights w_i = 1/log2(i+1); W[k] is their cumulative sum.
W = [0.0]
for _i in range(1, 19):
    W.append(W[-1] + 1.0 / math.log2(_i + 1))


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _ls_slope(ys):
    """Least-squares slope of ys against 0..n-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    sx = n * (n - 1) / 2.0
    sxx = (n - 1) * n * (2 * n - 1) / 6.0
    sy = sum(ys)
    sxy = sum(i * y for i, y in enumerate(ys))
    den = n * sxx - sx * sx
    if den == 0.0:
        return 0.0
    return (n * sxy - sx * sy) / den


def _ls_slope_xy(xs, ys):
    """Least-squares slope of ys against the given xs."""
    n = len(xs)
    if n < 2:
        return 0.0
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if den == 0.0:
        return 0.0
    return (n * sxy - sx * sy) / den


def game_stats(g):
    """Shared per-game quantities from the 14-day (or 7-day) history."""
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    logd = [math.log1p(x) for x in d]
    last7 = sum(d[-7:])
    last3 = sum(d[-3:])
    first7 = sum(d[:7])
    first3 = sum(d[:3])
    total = sum(d)
    zeros = sum(1 for x in d if x == 0.0)
    nz = [i for i, x in enumerate(d) if x > 0.0]
    slope = _ls_slope(logd)
    slope7 = _ls_slope(logd[-7:])
    # 3-day moving average of log-daily, and its slopes.
    ma = []
    for i in range(n - 2):
        ma.append((logd[i] + logd[i + 1] + logd[i + 2]) / 3.0)
    slope_ma3 = _ls_slope(ma)
    slope_ma3_7 = _ls_slope(ma[-7:])
    # Smoothed (3-day centred) log-daily, for the monotonicity share.
    sm = []
    for i in range(n):
        lo = i - 1 if i > 0 else 0
        hi = i + 2 if i + 2 <= n else n
        sm.append(sum(logd[lo:hi]) / (hi - lo))
    mono = 0.0
    if n >= 2:
        mono = sum(1 for i in range(n - 1) if sm[i + 1] >= sm[i]) / (n - 1)
    slope_nz = 0.0
    if len(nz) >= 2:
        slope_nz = _ls_slope_xy([float(i) for i in nz], [logd[i] for i in nz])
    first_nz = [d[i] for i in nz[:3]]
    growth_nz = 0.0
    if first_nz:
        growth_nz = math.log1p(last3 / (sum(first_nz) / len(first_nz)))
    return {
        "d": d,
        "n": n,
        "log_last7": math.log1p(last7),
        "log_recent3": math.log1p(last3),
        "slope": slope,
        "slope7": slope7,
        "slope_ma3": slope_ma3,
        "slope_ma3_7": slope_ma3_7,
        "log_ratio": math.log((last7 + 1.0) / (first7 + 1.0)),
        "log_r3": math.log((last3 + 1.0) / (first3 + 1.0)),
        "fav": g["favorites"] / max(g["visits"], 1),
        "session": float(g["avg_session_min"]),
        "log_age": math.log1p(g["days_since_release"]),
        "age_lt30": 1.0 if g["days_since_release"] < 30 else 0.0,
        "zeros": float(zeros),
        "mono": mono,
        "last3_vs_max7": last3 / max(d[-7:]) if d[-7:] and max(d[-7:]) > 0 else 0.0,
        "spike": (max(d) / (total / n)) if n and total > 0 else 0.0,
        "accel": slope7 - slope,
        "growth_x_level": slope_ma3 * math.log1p(last7),
        "fav_x_slope": (g["favorites"] / max(g["visits"], 1)) * slope,
        "slope_nz": slope_nz,
        "growth_nz": growth_nz,
        "fav_x_launch": (g["favorites"] / max(g["visits"], 1))
        * (1.0 if g["days_since_release"] <= 4 else 0.0),
        "last3share": last3 / total if total > 0 else 0.0,
        "log_first_nz_val": math.log1p(d[nz[0]]) if nz else 0.0,
    }


def features_grow(g):
    """19-feature vector for steady growers (v1 FEATS2 order)."""
    s = game_stats(g)
    return [
        s["log_last7"],
        s["log_recent3"],
        s["slope"],
        s["slope7"],
        s["slope_ma3"],
        s["slope_ma3_7"],
        s["log_ratio"],
        s["log_r3"],
        s["fav"],
        s["session"],
        s["log_age"],
        s["age_lt30"],
        s["zeros"],
        s["mono"],
        s["last3_vs_max7"],
        s["spike"],
        s["accel"],
        s["growth_x_level"],
        s["fav_x_slope"],
    ]


def features_launch(g):
    """15-feature vector for new launches (favorites-driven, non-zero window)."""
    s = game_stats(g)
    return [
        s["log_last7"],
        s["log_recent3"],
        s["fav"],
        s["session"],
        s["log_age"],
        s["zeros"],
        s["mono"],
        s["spike"],
        s["slope_nz"],
        s["growth_nz"],
        s["fav_x_launch"],
        s["last3share"],
        s["log_first_nz_val"],
        s["log_ratio"],
        s["log_r3"],
    ]


def load_model(path):
    """train.json: {"launch": {"mean","std","rows"}, "grow": {...}}; rows are
    int-scaled (x100) feature vectors with the int-scaled target last."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    model = {}
    for part in ("launch", "grow"):
        blk = raw[part]
        mean = blk["mean"]
        std = [s if s != 0.0 else 1.0 for s in blk["std"]]
        rows = []
        norms = []
        targets = []
        for r in blk["rows"]:
            feats = [v / 100.0 for v in r[:-1]]
            z = [(x - m) / s for x, m, s in zip(feats, mean, std)]
            rows.append(z)
            norms.append(sum(v * v for v in z))
            targets.append(r[-1] / 100.0)
        model[part] = (rows, norms, targets)
    return model


def _standardise(feats, mean, std):
    return [(x - m) / s for x, m, s in zip(feats, mean, std)]


def knn_prob(q, part, k, sigma, need_log):
    """Distance-weighted k-NN regression of log future visits, then the
    normal CDF against log(100000 - visits)."""
    rows, norms, targets = part
    q2 = sum(v * v for v in q)
    dists = []
    for row, rn in zip(rows, norms):
        d2 = q2 + rn - 2.0 * sum(map(mul, q, row))
        dists.append(d2 if d2 > 0.0 else 0.0)
    order = sorted(range(len(dists)), key=dists.__getitem__)[:k]
    num = 0.0
    den = 0.0
    for j in order:
        w = 1.0 / (dists[j] + 0.5)
        num += w * targets[j]
        den += w
    pred = num / den if den else 0.0
    return 0.5 * (1.0 + math.erf((pred - need_log) / (sigma * math.sqrt(2.0))))


def week_kind(games):
    """Infer the week kind from the established games' (visits >= 25k)
    median log-slope and total day-13/day-0 visit ratio (sum of day-13
    visits over sum of day-0 visits across the established games)."""
    slopes = []
    d0_total = 0.0
    d13_total = 0.0
    for g in games:
        if g["visits"] < ELIGIBLE_MAX:
            continue
        d = g["daily_visits"]
        logd = [math.log1p(x) for x in d]
        slopes.append(_ls_slope(logd))
        d0_total += d[0]
        d13_total += d[-1]
    if not slopes:
        return "quiet"
    med_slope = _median(slopes)
    ratio = d13_total / d0_total if d0_total > 0 else 0.0
    # A no-breakout call needs BOTH drift signals to agree.
    if med_slope < -0.018 and ratio < 0.88:
        return "none"
    if ratio >= 1.25:
        return "viral"
    # Quiet vs normal: the ratio separates most weeks, but the median
    # slope is a second, structurally independent signal — quiet weeks
    # drift down (median slope <= -0.003) while normal weeks are flat
    # (median slope >= -0.0002), so either signal calling normal wins.
    if ratio >= 1.05 or med_slope > -0.0015:
        return "normal"
    return "quiet"


def rank_games(games, model, raw_model):
    """Return the ranked list of game ids for one snapshot."""
    kind = week_kind(games)
    if kind == "none":
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        if g["days_since_release"] >= MAX_AGE:
            continue
        zeros = sum(1 for x in g["daily_visits"] if x == 0)
        need_log = math.log(BREAKOUT_TARGET - g["visits"])
        if zeros >= LAUNCH_ZEROS:
            feats = features_launch(g)
            mean = raw_model["launch"]["mean"]
            std = raw_model["launch"]["std"]
            q = _standardise(feats, mean, std)
            p = knn_prob(q, model["launch"], K_LAUNCH, SIGMA_LAUNCH, need_log)
        else:
            feats = features_grow(g)
            mean = raw_model["grow"]["mean"]
            std = raw_model["grow"]["std"]
            q = _standardise(feats, mean, std)
            p = knn_prob(q, model["grow"], K_GROW, SIGMA_GROW, need_log)
        scored.append((p, g["id"]))
    # Highest P first; ties break by id so the output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    kb = KB[kind]
    best_l = 0
    best_s = -1.0
    top = min(10, len(scored))
    for length in range(1, top + 1):
        num = 0.0
        for i in range(length):
            num += scored[i][0] * (W[i + 1] - W[i])
        den = sum(W[length if length > b else b] for b in kb) / len(kb)
        s = num / den if den else 0.0
        if s > best_s + 1e-12:
            best_s = s
            best_l = length
    return [gid for _, gid in scored[:best_l]]


def resolve_io():
    """Input/output paths: argv pair, then MAKEFUN_*_DIR mounts, else stdio."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2], False
    idir = os.environ.get("MAKEFUN_INPUT_DIR")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if idir and odir:
        names = sorted(f for f in os.listdir(idir) if f.endswith(".in"))
        name = names[0]
        return os.path.join(idir, name), os.path.join(odir, name[:-3] + ".out"), False
    return None, None, True


def main():
    inp, outp, use_stdio = resolve_io()
    if use_stdio:
        snap = json.load(sys.stdin)
    else:
        with open(inp, "r", encoding="utf-8") as f:
            snap = json.load(f)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "train.json"), "r", encoding="utf-8") as f:
        raw_model = json.load(f)
    model = load_model(os.path.join(here, "train.json"))
    ranked = rank_games(snap["games"], model, raw_model)
    text = json.dumps({"ranked": ranked}) + "\n"
    if use_stdio:
        sys.stdout.write(text)
    else:
        with open(outp, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
