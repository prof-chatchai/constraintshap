"""R4: exact verification of the sharp Shapley error bound under one-sided coalition errors.

Theorem (box information only). If e_S in [0, g_S] independently for every coalition S, then
  err_i in [-A_i, B_i],  A_i = sum_{S not i} w_S g_S,  B_i = sum_{S not i} w_S g_{S+i},
both ends attained; hence sup |err_i| = max(A_i, B_i) and the interval width A_i + B_i equals the
interval Shapley value width (Alparslan Gok, Branzei & Tijs 2010). B1 = sum w max(g_S, g_{S+i}) >= max(A,B).
Checks: constructive attainment (exact), 4000 independent random trials (new seed, exact), B1 strictness,
reproduction of the R3 JSON numbers.
Usage: python -I r4_sharp_bound.py <bnb_json> <r3_sharp_json> <out_json>
"""
import json
import random
import sys
from fractions import Fraction as F

from certlib import G, IDX, SUBSETS, W, cvec, load

bnb, r3path, out = sys.argv[1:4]
co, obj, lb = load(bnb)
gap = {s: obj[s] - lb[s] for s in SUBSETS}
r3 = json.load(open(r3path, encoding="utf-8"))["bounds"]


def err(i, e):
    c = cvec(i)
    return sum(c[k] * e[s] for k, s in enumerate(SUBSETS))


res, rng = {}, random.Random(20261227)
trials, viol, attained_hi, attained_lo = 4000, 0, 0, 0
for i in G:
    A = sum(W[len(s)] * gap[s] for s in SUBSETS if i not in s)
    B = sum(W[len(s)] * gap[s | {i}] for s in SUBSETS if i not in s)
    B1 = sum(W[len(s)] * max(gap[s], gap[s | {i}]) for s in SUBSETS if i not in s)
    e_lo = {s: (gap[s] if i not in s else F(0)) for s in SUBSETS}   # constructive minimiser
    e_hi = {s: (gap[s] if i in s else F(0)) for s in SUBSETS}       # constructive maximiser
    lo_ok, hi_ok = err(i, e_lo) == -A, err(i, e_hi) == B
    attained_lo += lo_ok
    attained_hi += hi_ok
    res[i] = {"A": float(A), "B": float(B), "sharp": float(max(A, B)), "width": float(A + B), "B1": float(B1),
              "B1_strictly_larger": B1 > max(A, B), "attained_lo": lo_ok, "attained_hi": hi_ok,
              "matches_R3": abs(float(A) - r3[i]["A_sum_w_gT"]) < 1e-12 and abs(float(B) - r3[i]["B_sum_w_gTi"]) < 1e-12
              and abs(float(B1) - r3[i]["B1_sum_w_max"]) < 1e-12}
    for t in range(trials // len(G) + (1 if G.index(i) < trials % len(G) else 0)):
        if t % 2:   # random vertex of the box
            e = {s: gap[s] * rng.randint(0, 1) for s in SUBSETS}
        else:       # random rational interior point
            e = {s: gap[s] * F(rng.randint(0, 1000), 1000) for s in SUBSETS}
        x = err(i, e)
        viol += not (-A <= x <= B)
n_trials = sum(trials // len(G) + (1 if k < trials % len(G) else 0) for k in range(len(G)))
summary = {"groups": res, "trials": n_trials, "violations": viol, "attained_lo": attained_lo, "attained_hi": attained_hi,
           "seed": 20261227, "assumptions": ["obj_S from a verified feasible point (e_S >= 0)",
                                             "lb_S a certified lower bound (e_S <= g_S)",
                                             "no further information linking coalitions (box only)"]}
json.dump(summary, open(out, "w", encoding="utf-8"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "groups"}))
for i in G:
    r = res[i]
    print(f"{i:8s} A {r['A']:7.3f} B {r['B']:7.3f} sharp {r['sharp']:7.3f} B1 {r['B1']:7.3f} R3match {r['matches_R3']}")
