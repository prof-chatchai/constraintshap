"""R7: publication figure from R4/R5 JSON (replaces the inline R3 figure code).
Usage: python r7_figures.py <bnb_json> <r5_json> <out_prefix>
"""
import json
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from certlib import G, MonotoneLP, SUBSETS, box_range, load, shapley  # noqa: E402

bnb, r5p, outp = sys.argv[1:4]
co, obj, lb = load(bnb)
gap = {s: obj[s] - lb[s] for s in SUBSETS}
phi = shapley(obj)
r5 = json.load(open(r5p, encoding="utf-8"))
cnt = Counter(v["category"] for v in co.values())
after = r5["RD03_closure"]["categories_after"]
lp = MonotoneLP(obj, gap)

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.4]})
lab = ["exact", "tolerance-\nbounded", "open\n(45 s budget)"]
vals = [cnt["EXACT OPTIMALITY CERTIFIED"], cnt["TOLERANCE-BOUNDED OPTIMALITY"], cnt["VERIFIED FEASIBLE"]]
a1.bar(lab, vals, color=["#1b7837", "#7fbf7b", "#bdbdbd"], edgecolor="black", linewidth=0.5)
a1.axhline(after["open"], color="black", ls="--", lw=0.8)
a1.text(1, after["open"] + 0.8, f"open after reuse: {after['open']}", ha="center", fontsize=7)
a1.set_ylabel("coalitions (of 64)")
a1.set_title("Certificate coverage")
for k, i in enumerate(G):
    lo, hi = box_range(i, gap)
    r = lp.range(i)
    p = float(phi[i])
    a2.plot([p - float(hi), p - float(lo)], [k + 0.15] * 2, color="#9e9e9e", lw=4, solid_capstyle="butt",
            label="gaps only (interval Shapley)" if k == 0 else None)
    a2.plot([p - float(r["hi_cert"]), p - float(r["lo_cert"])], [k - 0.15] * 2, color="#2166ac", lw=4,
            solid_capstyle="butt", label="with monotonicity (exact dual)" if k == 0 else None)
    a2.plot([p, p], [k - 0.3, k + 0.3], color="black", lw=1)
a2.set_yticks(range(len(G)))
a2.set_yticklabels(G)
a2.set_xlabel(r"$\varphi_g$ (cost units)")
a2.set_title("Certified intervals")
a2.legend(fontsize=6.5, loc="lower right")
fig.tight_layout()
fig.savefig(outp + ".pdf")
fig.savefig(outp + ".png", dpi=300)
print("ok", outp)
