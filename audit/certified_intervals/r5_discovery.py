"""R5: lightweight, exact tests of candidate contributions C-RD01..05 on the archived R7 certificates.

RD04 monotone LP (exact dual) on raw gaps and on closed gaps;
RD03 certificate reuse by closure (obj' = min over supersets, lb' = max over subsets);
RD02/05 value of refinement: certified width reduction if one open coalition were closed (g_S := 0),
        compared with the naive priority w-weighted gap;
RD04b convexity (supermodularity) test with certified counterexamples -> can convexity be assumed?
Usage: python -I r5_discovery.py <bnb_json> <out_json>
"""
import json
import sys
from fractions import Fraction as F
from itertools import combinations

from certlib import G, SUBSETS, W, MonotoneLP, box_range, closure, key, load

bnb, out = sys.argv[1:3]
co, obj, lb = load(bnb)
gap = {s: obj[s] - lb[s] for s in SUBSETS}
TAU = lambda s: F(1, 10 ** 6) * max(F(1), abs(obj[s]))


def widths(o, g):
    lp = MonotoneLP(o, g)
    box, mono = {}, {}
    for i in G:
        lo, hi = box_range(i, g)
        r = lp.range(i)
        box[i], mono[i] = hi - lo, r["hi_cert"] - r["lo_cert"]
    return box, mono


def cat(g, s):
    return "closed" if g[s] <= TAU(s) else "open"


R = {}
# RD04 on raw gaps
box0, mono0 = widths(obj, gap)
R["RD04_raw"] = {i: {"box": float(box0[i]), "mono": float(mono0[i]), "narrow_pct": float(100 * (1 - mono0[i] / box0[i]))} for i in G}

# RD03 closure
obj2, lb2 = closure(obj, lb)
gap2 = {s: obj2[s] - lb2[s] for s in SUBSETS}
changed_obj = [key(s) for s in SUBSETS if obj2[s] < obj[s]]
changed_lb = [key(s) for s in SUBSETS if lb2[s] > lb[s]]
cats0 = {c: sum(cat(gap, s) == c for s in SUBSETS) for c in ("closed", "open")}
cats2 = {c: sum(cat(gap2, s) == c for s in SUBSETS) for c in ("closed", "open")}
box2, mono2 = widths(obj2, gap2)
R["R7_labels"] = {c: sum(co[key(s)]["category"] == c for s in SUBSETS) for c in set(v["category"] for v in co.values())}
R["RD03_closure"] = {"obj_improved": changed_obj, "lb_improved": changed_lb, "categories_before": cats0,
                     "categories_after": cats2,
                     "sum_gap_before": float(sum(gap.values())), "sum_gap_after": float(sum(gap2.values())),
                     "widths": {i: {"box": float(box2[i]), "mono": float(mono2[i])} for i in G}}

# RD02/05 value of refinement (best case: closing one open coalition), on closed gaps
open_s = [s for s in SUBSETS if cat(gap2, s) == "open"]
tot0 = sum(mono2.values())
vor = []
for s in open_s:
    g3 = dict(gap2)
    g3[s] = F(0)
    o3 = dict(obj2)
    _, m3 = widths(o3, g3)
    # naive priority: gap times total Shapley weight with which e_S enters all groups' errors
    naive = gap2[s] * (sum(W[len(s) - 1] for i in s) + sum(W[len(s)] for i in G if i not in s))
    vor.append({"coalition": key(s), "gap": float(gap2[s]), "naive_priority": float(naive),
                "width_reduction": float(tot0 - sum(m3.values()))})
vor.sort(key=lambda d: -d["width_reduction"])
rank_lp = [d["coalition"] for d in vor]
rank_naive = [d["coalition"] for d in sorted(vor, key=lambda d: -d["naive_priority"])]
k = len(vor)
pos = {c: n for n, c in enumerate(rank_naive)}
rho = 1 - 6 * sum((n - pos[c]) ** 2 for n, c in enumerate(rank_lp)) / (k * (k * k - 1)) if k > 1 else None


def joint(names):
    g3 = dict(gap2)
    for s in open_s:
        if key(s) in names:
            g3[s] = F(0)
    return float(tot0 - sum(widths(obj2, g3)[1].values()))


top5 = joint(set(rank_lp[:5]))
top5_naive = joint(set(rank_naive[:5]))
R["RD05_value_of_refinement"] = {"n_open": k, "total_cert_width": float(tot0), "ranked": vor,
                                 "spearman_lp_vs_naive": rho, "top5_joint_reduction_lp_rank": top5, "top5_joint_reduction_naive_rank": top5_naive,
                                 "top5_overlap_with_naive": len(set(rank_lp[:5]) & set(rank_naive[:5]))}

# RD04b supermodularity v(S+i)+v(S+j) <= v(S+i+j)+v(S); certified violation if it holds for all values in the boxes
cert_viol, cert_ok, undecided = [], 0, 0
for s in SUBSETS:
    for i, j in combinations([g for g in G if g not in s], 2):
        a, b, ab = s | {i}, s | {j}, s | {i, j}
        # worst/best case of lhs - rhs over boxes [lb2, obj2]
        dmin = lb2[a] + lb2[b] - obj2[ab] - obj2[s]
        dmax = obj2[a] + obj2[b] - lb2[ab] - lb2[s]
        if dmin > 0:
            cert_viol.append({"S": key(s), "i": i, "j": j, "violation_lb": float(dmin)})
        elif dmax <= 0:
            cert_ok += 1
        else:
            undecided += 1
R["RD04b_supermodularity"] = {"certified_violations": len(cert_viol), "certified_holds": cert_ok, "undecided": undecided,
                              "examples": sorted(cert_viol, key=lambda d: -d["violation_lb"])[:5]}
json.dump(R, open(out, "w", encoding="utf-8"), indent=1, default=str)
print("RD04 raw narrow %:", {i: round(R["RD04_raw"][i]["narrow_pct"], 1) for i in G})
print("RD03 cats", cats0, "->", cats2, "sum gap", round(float(sum(gap.values())), 2), "->", round(float(sum(gap2.values())), 2))
print("RD03 mono widths", {i: round(float(mono2[i]), 2) for i in G})
print("RD05 open", k, "rho", rho, "top5 overlap", R["RD05_value_of_refinement"]["top5_overlap_with_naive"], "top5 joint lp/naive", round(top5, 2), round(top5_naive, 2), "of", round(float(tot0), 2))
print("RD04b supermod: viol", len(cert_viol), "holds", cert_ok, "undecided", undecided)
