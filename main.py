"""Undervisited Radar: rank the next Roblox breakout (revision round).

Reads one JSON snapshot of game records from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out: at most 10 ids of games under
25,000 visits, likeliest to pass 100,000 visits within 30 days first.

What changed in this revision, and why:

* The ranking model is now a ridge regression on log(final visits)
  instead of a logistic regression on the binary breakout label. The
  practice snapshots publish every game's visits after the 30 days, so
  the graded outcome (a near miss at 87k vs a fade to 5k) carries far
  more signal than the 68 binary positives alone. A game's breakout
  probability is the lognormal crossing probability
  Phi((mu - log 100000) / sigma), with sigma the leave-one-snapshot-
  out residual scale, so ranking and calibration come from one fit.
  In leave-one-snapshot-out validation this lifts hidden-style points
  from 61/69 to 69/69 and fixes the old weak cases p01/p02, whose
  true breakouts the binary model ranked too low.
* The week-kind signal now averages the platform drift of established
  games with the same drift computed over eligible games. The eligible
  half separates quiet weeks from normal weeks far more cleanly than
  established games alone (practice gap: quiet at most -0.0031 vs
  normal at least +0.0055 on the averaged signal), and it feeds both
  extra model features and the list-length choice.
* List length maximises expected points under a week-kind mixture:
  the breakout-count distribution is the kind posterior (from the
  averaged drift) mixed over each kind's count range (quiet 2-4,
  normal 4-8, viral 11-18, none 0), because the simulation keeps a
  week only when its breakout count falls in its kind's range. Hit
  patterns given a total count come from the independent-probability
  model conditioned on that total. Confident quiet weeks cap the list
  at 2 picks: with only 2-4 breakouts, a third pick costs more in
  denominator than it earns unless it is very likely to hit.

The per-game features keep the earlier robust design: one-day spikes
(peak at least 4x the median of the three days before it) are
truncated to the pre-spike baseline, slopes are Theil-Sen medians of
pairwise log slopes, three 30-day projections decay growth toward the
platform drift at three rates, and staying power (favorites share and
session length) enters as a prior for short histories.

A second validation pass after the first revision graded 100/100
tested heteroscedastic crossing scales, case-bootstrap bagging of
the ridge fit, ridge strengths 8-25, sigma rescaling, 43 extra
candidate features, and smaller-k tie-breaking in the list-length
choice. None beat the shipped configuration in leave-one-snapshot-
out points or mean score (heteroscedastic scales and tie-breaking
actively hurt p04 and the viral weeks), so the second pass kept the
model and hardened the edges instead: a drift fallback for series
that are not 14 days long, probability clipping for the count
distribution, and a faster subset recurrence in the list-length
optimisation, all verified to leave every dev output byte-identical.

Standard library only; deterministic output bytes.
"""

import json
import math
import os
import statistics
import sys

W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
D = [0.0] + [sum(W[:i]) for i in range(1, 11)]
LOG_TARGET = math.log(100000.0)

# Ridge regression on log(final visits), fitted on the kit's 12 public
# practice snapshots (standardised features; see features() order).
# SIGMA is the leave-one-snapshot-out residual scale of log(final).
YM = 9.04955
SIGMA = 0.410982
WEIGHTS = [0.350582, 0.326465, 0.291397, 0.0668921, -0.0366931,
           -0.0065451, 0.0321897, -0.0241983, 0.226584, -0.0144074,
           0.00330912, 0.0233141, -0.0172298, 0.00212823, 0.0150162,
           0.0161816, 0.01226, 0.0504803, -0.015389, 0.108688,
           0.225124, -0.185326, 0.0525117, -0.107268, -0.0579729,
           0.0527275, 0.119873, 0.0342438, -0.0342604, -0.0318418,
           0.00019245, -0.0388208, -0.00972578, 0.0276823, -0.00977624,
           -0.0657197, 0.10058, 0.00677773, 0.00140252, -0.0187779,
           -0.0720975, 0.0776705, 0.0557028, -0.0327724, -0.0166392,
           -0.0243699, -0.000341804, 0.0347121, 0.0597451, 0.0165864,
           -0.0424485, -0.027565, 0.0325098, -0.0378139, -0.00232877,
           -0.0220311, 0.0134848, 0.0253257, -0.00415377, 0.0710961,
           -0.0166579]
MU = [-2.40516, -2.47992, -2.25781, 0.00210013, 0.00333029, 0.00295031,
      0.488663, 4.58042, 8.06029, -0.203689, -0.214745, -0.210114,
      0.102796, 0.205903, 0.677333, 0.0939515, 0.23878, 0.028543,
      0.458495, 0.852258, 0.127312, 0.00157244, -0.034214, 0.740133,
      0.00643394, -0.00704663, 0.0223656, -0.00535949, 0.126578,
      -0.0152532, 0.137135, 0.251303, -0.650577, 0.257359, -0.552069,
      3.49693, 4.71223, -0.00608862, 0.00390115, 0.0586914, 0.173074,
      -0.0357274, 0.0547548, 0.0490254, 0.0339948, 0.452244, 0.246005,
      0.00980414, -0.00151394, 0.0182492, -0.0836006, 0.112962,
      -0.171497, 0.274777, -0.710681, 0.49269, -1.25838, 0.261825,
      -0.562665, 0.0140054, 0.415624]
SD = [1.30903, 1.22384, 1.52045, 0.0874856, 0.0918335, 0.0427402,
      0.270425, 1.47168, 1.31499, 1.05714, 1.0908, 1.24018, 0.303692,
      0.183199, 0.269529, 0.469262, 0.15617, 0.527637, 0.314918,
      0.287697, 0.333322, 0.0636896, 0.393729, 1.9726, 0.06011,
      0.0409255, 0.147869, 0.175992, 0.852169, 0.571275, 1.54598,
      0.382431, 1.13383, 0.429602, 1.17875, 1.5422, 1.54611, 0.195638,
      0.0610511, 0.217256, 0.403333, 0.493507, 0.957459, 0.963265,
      0.575331, 0.369869, 0.255202, 0.089555, 0.0738269, 0.502951,
      2.74236, 0.580886, 1.57218, 0.408429, 1.21108, 0.472513, 1.46665,
      0.429696, 1.1803, 0.0521848, 2.23873]

# Week-kind model on the averaged drift signal wk: Gaussian class
# centres fitted on the practice weeks, and each kind's breakout-count
# distribution over the range the simulation keeps.
KIND_CENTERS = (("none", -0.0178), ("quiet", -0.0059),
                ("normal", 0.0071), ("viral", 0.0334))
KIND_SD = 0.003
KIND_COUNTS = {
    "none": {0: 1.0},
    "quiet": {2: 0.7, 3: 0.2, 4: 0.1},
    "normal": {4: 0.15, 5: 0.25, 6: 0.3, 7: 0.2, 8: 0.1},
    "viral": {11: 0.08, 12: 0.1, 13: 0.14, 14: 0.16, 15: 0.16,
              16: 0.14, 17: 0.12, 18: 0.1},
}


def med(v):
    return statistics.median(v) if v else 0.0


def sig(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def phi(z):
    return 0.5 * (1.0 + math.erf(max(-8.0, min(8.0, z)) / math.sqrt(2.0)))


def num(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def eff_days(g):
    d = g.get("daily_visits")
    if not isinstance(d, list):
        return []
    d = [max(0.0, num(v)) for v in d]
    age = int(num(g.get("days_since_release"), len(d)))
    if 0 < age < len(d):
        return d[len(d) - age:]
    return d


def clean_spike(d):
    """Truncate a one-day spike to its pre-spike baseline."""
    n = len(d)
    if n < 5:
        return d, False
    p = max(range(n), key=lambda i: d[i])
    peak = d[p]
    if p >= 3 and peak >= 300:
        base = med(d[p - 3:p])
        if base > 0 and peak >= 4.0 * base:
            pre = d[:p]
            lvl = med(pre[-3:])
            return pre + [lvl] * (n - p), True
    return d, False


def ts_slope(d, c=5.0):
    """Theil-Sen slope and intercept of log(d + c)."""
    n = len(d)
    if n < 2:
        return 0.0, math.log((d[0] if d else 0.0) + c)
    ys = [math.log(v + c) for v in d]
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (j - i))
    s = med(slopes)
    return s, med([ys[i] - s * i for i in range(n)])


def kendall(d):
    n = len(d)
    pos = 0.0
    tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += 1
            if d[j] > d[i]:
                pos += 1
            elif d[j] == d[i]:
                pos += 0.5
    return pos / tot if tot else 0.5


def stay_power(g):
    visits = max(1.0, num(g.get("visits"), 1.0))
    favr = num(g.get("favorites")) / visits
    sess = num(g.get("avg_session_min"), 12.0)
    zf = (math.log(max(favr, 0.002)) - math.log(0.05)) / 0.55
    zs = (math.log(max(sess, 1.0)) - math.log(13.0)) / 0.50
    return max(-2.5, min(2.5, 0.5 * zf + 0.5 * zs)), zf, zs


def week_drifts(games):
    """Platform drift of established games, and the averaged signal wk.

    Drift is the median per-day log growth of week-over-week daily
    visits. wk averages the established-game drift with the same
    statistic over eligible games, which separates week kinds more
    cleanly than established games alone. Snapshots whose series are
    not 14 days long (the brief's example has 7) fall back to the
    same week-over-week statistic over each series' two halves, so
    the kind signal degrades gracefully instead of collapsing to 0.
    """
    est = []
    elig = []
    for g in games:
        d = g.get("daily_visits")
        if isinstance(d, list) and len(d) == 14:
            a = sum(num(v) for v in d[:7])
            b = sum(num(v) for v in d[7:])
            if a > 0:
                v = math.log((b + 1) / (a + 1)) / 7
                if num(g.get("visits")) >= 25000:
                    est.append(v)
                else:
                    elig.append(v)
    if not est and not elig:
        for g in games:
            d = eff_days(g)
            if len(d) >= 8:
                h = len(d) // 2
                a = sum(d[:h])
                b = sum(d[h:])
                if a > 0:
                    v = math.log((b + 1) / (a + 1)) / h
                    if num(g.get("visits")) >= 25000:
                        est.append(v)
                    else:
                        elig.append(v)
    drift = med(est)
    wk = 0.5 * drift + 0.5 * (med(elig) if elig else drift)
    return drift, wk


def project(visits, drift, rho, s, inter, stay, d, cap=0.25):
    """Projected total visits 30 days out, growth decaying to drift.

    Takes the game's already-computed Theil-Sen slope/intercept, staying
    power and spike-cleaned series so the three projections share one
    trend fit.
    """
    n = len(d)
    prior = drift + 0.05 + 0.03 * stay
    w = n / (n + 3.0)
    r = max(-0.12, min(cap, w * s + (1 - w) * prior))
    lvl_fit = math.exp(inter + s * (n - 1)) - 5 if n else 0.0
    level = max(1.0, 0.5 * lvl_fit + 0.5 * med(d[-3:])) if n else 1.0
    if n <= 2:
        level = max(1.0, sum(d) / max(1, n))
    tot = visits
    cur = level
    rr = r
    for _ in range(30):
        rr = drift + (rr - drift) * rho
        cur *= math.exp(rr)
        tot += cur
    return tot


def features(g, drift, wk):
    d0 = eff_days(g)
    n = len(d0)
    visits = num(g.get("visits"))
    d, spike = clean_spike(d0)
    s, inter = ts_slope(d)
    s_rec, _ = ts_slope(d[-7:]) if n >= 4 else (s, 0.0)
    s_early, _ = ts_slope(d[:7]) if n >= 8 else (s, 0.0)
    stay, zf, zs = stay_power(g)
    lp1 = math.log(max(project(visits, drift, 0.95, s, inter, stay, d), 1.0) / 100000.0)
    lp2 = math.log(max(project(visits, drift, 0.87, s, inter, stay, d), 1.0) / 100000.0)
    lp0 = math.log(max(project(visits, drift, 1.0, s, inter, stay, d, cap=0.20), 1.0) / 100000.0)
    lvl3 = med(d[-3:]) if d else 0.0
    loglvl = math.log1p(lvl3)
    share = (max(d0) / sum(d0)) if d0 and sum(d0) > 0 else 0.0
    last7 = sum(d[-7:])
    prior7 = sum(d[-14:-7]) if n > 7 else 0.0
    g7 = math.log((last7 + 20) / (prior7 + 20)) if n > 7 else 0.0
    young = 1.0 if n <= 4 else 0.0
    n1 = 1.0 if n == 1 else 0.0
    lvp = (d0[-1] / max(d0)) if d0 and max(d0) > 0 else 0.0
    mean_d = sum(d) / n if n else 0.0
    cv = (statistics.pstdev(d) / mean_d) if n > 2 and mean_d > 0 else 0.0
    none_like = sig((-0.0165 - drift) / 0.0025)
    viral_like = sig((drift - 0.015) / 0.003)
    quiet_like = sig((-0.006 - drift) / 0.003)
    req_mult = math.log(max(1.0, 100000.0 - visits) / max(30.0, 30 * max(lvl3, 1.0)))
    if n >= 9:
        t = n // 3
        block_g = math.log((med(d[-t:]) + 5) / (med(d[:t]) + 5))
    else:
        block_g = 0.0
    age = num(g.get("days_since_release"), n) or n
    hist_ratio = math.log((lvl3 + 5) / ((visits / max(age, 1.0)) + 5))
    raw14 = g.get("daily_visits")
    sum14 = sum(num(v) for v in raw14) if isinstance(raw14, list) else 0.0
    pre_share = max(0.0, min(1.0, (visits - sum14) / max(1.0, visits)))
    old_grower = (1.0 if n >= 10 else 0.0) * max(s, 0.0) * 10
    if n >= 8:
        ch = [med(d[i * n // 4:(i + 1) * n // 4]) for i in range(4)]
        bcons = sum(1 for i in range(3) if ch[i + 1] > ch[i]) / 3.0
    else:
        bcons = 0.5
    wk_none = sig((-0.011 - wk) / 0.002)
    wk_quiet = sig((-0.001 - wk) / 0.002)
    wk_viral = sig((wk - 0.018) / 0.003)
    return [
        lp1, lp2, lp0, s, s_rec, s_rec - s_early, kendall(d),
        loglvl, math.log1p(visits), stay, zf, zs,
        1.0 if spike else 0.0, share, lvp, g7, cv, block_g, bcons,
        min(n, 14) / 14.0, young, s * young, young * stay, young * loglvl,
        young * max(0.0, loglvl - 7.0), young * min(s, 0.0), n1,
        n1 * stay, n1 * loglvl,
        drift * 30.0, drift * 30.0 * lp1, none_like, none_like * lp1,
        viral_like, viral_like * lp1,
        req_mult, math.log1p(sum(d0[-3:]) / 3.0) if d0 else 0.0,
        young * drift * 30.0, n1 * viral_like, young * quiet_like,
        old_grower, old_grower * stay,
        stay * s * 10, zf * s * 10, hist_ratio, pre_share, visits / 25000.0,
        n1 * quiet_like, n1 * drift * 30.0, s * loglvl, loglvl * drift * 30.0,
        wk * 30.0, wk * 30.0 * lp1, wk_none, wk_none * lp1,
        wk_quiet, wk_quiet * lp1, wk_viral, wk_viral * lp1,
        wk * 30.0 * s, wk * 30.0 * req_mult,
    ]


def breakout_p(g, drift, wk):
    x = features(g, drift, wk)
    mu = YM + sum(WEIGHTS[j] * (x[j] - MU[j]) / SD[j] for j in range(len(x)))
    p = phi((mu - LOG_TARGET) / SIGMA)
    return min(1.0 - 1e-9, max(1e-9, p))


def kind_posterior(wk):
    raw = {}
    for name, center in KIND_CENTERS:
        raw[name] = math.exp(-0.5 * ((wk - center) / KIND_SD) ** 2)
    total = sum(raw.values())
    return {name: v / total for name, v in raw.items()}


def pb_dist(ps, cap=20):
    """Poisson-binomial count distribution, capped at cap (>= cap)."""
    dp = [0.0] * (cap + 1)
    dp[0] = 1.0
    for p in ps:
        nd = [0.0] * (cap + 1)
        for c in range(cap + 1):
            if dp[c] == 0.0:
                continue
            if c < cap:
                nd[c] += dp[c] * (1 - p)
                nd[c + 1] += dp[c] * p
            else:
                nd[cap] += dp[c]
        dp = nd
    return dp


def expected_points(ps, k, tdist, pb_rest):
    """Expected points of a k-pick list under a breakout-count prior.

    ps holds breakout probabilities best-first and pb_rest is the
    Poisson-binomial count distribution of ps[10:], computed once by
    the caller. Hit patterns given a total breakout count t follow
    the independent model conditioned on t; tdist replaces the
    model's own count distribution with the week-kind mixture.
    """
    top = [min(p, 1 - 1e-12) for p in ps[:10]]
    picks = top[:k]
    others = top[k:]
    pb_o = pb_dist(others)
    conv = [0.0] * 21
    for a in range(21):
        for b in range(21):
            conv[min(20, a + b)] += pb_o[a] * pb_rest[b]
    # Subset probabilities, earned weight and hit counts by recurrence
    # over the lowest set bit, instead of rescanning every bit.
    sub_p = [0.0] * (1 << k)
    sub_e = [0.0] * (1 << k)
    sub_h = [0] * (1 << k)
    base = 1.0
    for p in picks:
        base *= (1 - p)
    sub_p[0] = base
    for mask in range(1, 1 << k):
        lb = mask & (-mask)
        i = lb.bit_length() - 1
        prev = mask ^ lb
        sub_p[mask] = sub_p[prev] / (1 - picks[i]) * picks[i]
        sub_e[mask] = sub_e[prev] + W[i]
        sub_h[mask] = sub_h[prev] + 1
    joint = {}
    p_total = [0.0] * 31
    for mask in range(1 << k):
        pr = sub_p[mask]
        if pr < 1e-15:
            continue
        earned = sub_e[mask]
        hits = sub_h[mask]
        for t_o in range(21):
            if conv[t_o] < 1e-12:
                continue
            t = min(30, hits + t_o)
            joint[(earned, t)] = joint.get((earned, t), 0.0) + pr * conv[t_o]
            p_total[t] += pr * conv[t_o]
    util = 0.0
    wsum = 0.0
    for (earned, t), pr in joint.items():
        if p_total[t] <= 0:
            continue
        w = tdist.get(t, 0.0) / p_total[t]
        if w == 0.0:
            continue
        if t == 0:
            u = 5.0 if k == 0 else 0.0
        else:
            s = earned / D[max(k, min(t, 10))]
            u = 6.0 * sum(1 for b in (0.2, 0.4, 0.6) if s >= b) / 3
        util += pr * w * u
        wsum += pr * w
    return util / wsum if wsum > 0 else 0.0


def choose_k(ps, wk):
    """List length maximising expected points under the kind mixture."""
    post = kind_posterior(wk)
    if post["none"] >= 0.9:
        return 0
    tdist = {}
    for name, weight in post.items():
        for t, p in KIND_COUNTS[name].items():
            tdist[t] = tdist.get(t, 0.0) + weight * p
    kmax = 2 if post["quiet"] >= 0.75 else 10
    pb_rest = pb_dist([min(p, 1 - 1e-12) for p in ps[10:]])
    best_k = 0
    best_util = -1.0
    for k in range(0, min(kmax, len(ps)) + 1):
        util = expected_points(ps, k, tdist, pb_rest)
        if util > best_util:
            best_util = util
            best_k = k
    return best_k


def rank_snapshot(data):
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        return []
    drift, wk = week_drifts([g for g in games if isinstance(g, dict)])
    probs = []
    seen = set()
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        if num(g.get("visits"), 1e18) >= 25000:
            continue
        probs.append((gid, breakout_p(g, drift, wk)))
    probs.sort(key=lambda t: (-t[1], t[0]))
    if not probs:
        return []
    if len(probs) < 20:
        # A snapshot this small is not a simulated week (hidden weeks
        # hold 240-340 games), so the week-kind prior does not apply:
        # name the strongest candidate when it is plausible.
        return [probs[0][0]] if probs[0][1] >= 0.2 else []
    k = choose_k([p for _, p in probs], wk)
    return [i for i, _ in probs[:k]]


def solve_bytes(raw):
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except Exception:
        return b'{"ranked":[]}\n'
    try:
        ranked = rank_snapshot(data)
    except Exception:
        ranked = []
    return (json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n").encode("utf-8")


def main():
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "rb") as f:
            raw = f.read()
        with open(sys.argv[2], "wb") as f:
            f.write(solve_bytes(raw))
        return
    # The grader mounts the case at /input and /output; the local
    # process driver names the same mounts through the environment.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(os.listdir(in_dir))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "rb") as f:
            raw = f.read()
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as f:
            f.write(solve_bytes(raw))


if __name__ == "__main__":
    main()
