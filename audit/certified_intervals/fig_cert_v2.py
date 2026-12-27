"""Figure for SoftwareX v2: certificate categories and certified attribution intervals.
Same data and routines as R4R8 r7_figures.py, without the R5 'open after reuse' line (R5 is not in the manuscript).
Usage: python r13_fig_cert_v2.py <certlib_dir> <bnb_json> <budget_s> <out_prefix>
"""
import sys
from collections import Counter

sys.path.insert(0, sys.argv[1])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from certlib import G, MonotoneLP, SUBSETS, box_range, load, shapley  # noqa: E402

bnb, budget, outp = sys.argv[2], sys.argv[3], sys.argv[4]
co, obj, lb = load(bnb)
gap = {s: obj[s] - lb[s] for s in SUBSETS}
phi = shapley(obj)
cnt = Counter(v["category"] for v in co.values())
lp = MonotoneLP(obj, gap)

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.4]})
lab = ["proved\noptimal", "within\ntolerance", f"open\n({budget} s limit)"]
vals = [cnt["EXACT OPTIMALITY CERTIFIED"], cnt["TOLERANCE-BOUNDED OPTIMALITY"], cnt["VERIFIED FEASIBLE"]]
bars = a1.bar(lab, vals, color=["#1b7837", "#7fbf7b", "#bdbdbd"], edgecolor="black", linewidth=0.5)
for b, v in zip(bars, vals):
    a1.text(b.get_x() + b.get_width() / 2, v + 0.6, str(v), ha="center", fontsize=7)
a1.set_ylim(0, max(vals) * 1.15)
a1.set_ylabel("coalitions (of 64)")
a1.set_title("(a) Optimality certificates")
for k, i in enumerate(G):
    lo, hi = box_range(i, gap)
    r = lp.range(i)
    p = float(phi[i])
    a2.plot([p - float(hi), p - float(lo)], [k + 0.15] * 2, color="#9e9e9e", lw=4, solid_capstyle="butt",
            label="gaps only (interval Shapley)" if k == 0 else None)
    a2.plot([p - float(r["hi_cert"]), p - float(r["lo_cert"])], [k - 0.15] * 2, color="#2166ac", lw=4,
            solid_capstyle="butt", label="with monotone order (rational dual)" if k == 0 else None)
    a2.plot([p, p], [k - 0.3, k + 0.3], color="black", lw=1)
a2.set_yticks(range(len(G)))
a2.set_yticklabels(G)
a2.set_xlabel(r"attribution $\varphi_g$ (cost units); tick = $\hat\varphi_g$")
a2.set_title("(b) Certified attribution intervals")
a2.legend(fontsize=6.5, loc="lower right")
fig.tight_layout()
fig.savefig(outp + ".pdf")
fig.savefig(outp + ".png", dpi=300)
print("ok", outp, vals)
