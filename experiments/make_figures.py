"""Figures for the manuscript (vector PDF, greyscale-safe)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from constraintshap.model import GROUPS
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
df = pd.read_csv("results/benchmark.csv")
P = sorted(df.n_params.unique()); mk = {"dense": "o", "sparse": "s", "mixed": "^"}; ls = {"dense": "-", "sparse": "--", "mixed": ":"}

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for col, a, lab in (("t_gen", ax[0], "Generate + registry fill (s)"), ("t_explain", ax[1], "Explain: exact+LOO+MC (s)"), ("peak_mb", ax[2], "Peak Python memory (MiB)")):
    for pf in mk:
        g = df[df.profile == pf].groupby("n_params")[col]
        a.errorbar(P, g.median(), yerr=[g.median() - g.quantile(.025), g.quantile(.975) - g.median()], marker=mk[pf], ls=ls[pf], color="k", ms=4, capsize=2, lw=1, label=pf)
    a.set_xscale("log"); a.set_xlabel("Delphi-derived parameters"); a.set_ylabel(lab)
ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("figures/fig_scaling.pdf"); plt.close(fig)

m = df[df.n_params == 4000]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
data = [m[f"phi_{g}"].values for g in GROUPS]
ax.boxplot(data, tick_labels=GROUPS, showfliers=False, medianprops=dict(color="k"))
ax.set_ylabel("Attribution (cost units)"); ax.tick_params(axis="x", rotation=40)
fig.tight_layout(); fig.savefig("figures/fig_shapley.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.4))
for pf in mk:
    g = df[df.profile == pf].groupby("n_params")["mc_err"]
    ax.errorbar(P, g.median(), yerr=[g.median() - g.quantile(.025), g.quantile(.975) - g.median()], marker=mk[pf], ls=ls[pf], color="k", ms=4, capsize=2, lw=1, label=pf)
ax.set_xscale("log"); ax.set_xlabel("Delphi-derived parameters"); ax.set_ylabel(r"MC $L_1$ error / $c(G)$"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("figures/fig_mcerror.pdf"); plt.close(fig)
import json
S = json.load(open("results/summary.json"))
c = S["mc_conv"]; T = [x["T"] for x in c]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
ax[0].errorbar(T, [x["err"][0] for x in c], yerr=[[x["err"][0] - x["err"][1] for x in c], [x["err"][2] - x["err"][0] for x in c]],
               marker="o", color="k", ms=4, capsize=2, lw=1)
ax[0].plot(T, [c[0]["err"][0] / t ** 0.5 for t in T], ls="--", color="0.5", lw=1, label=r"$\propto T^{-1/2}$")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Permutations $T$"); ax[0].set_ylabel("Relative $L_1$ error"); ax[0].legend(frameon=False, fontsize=7)
ax[1].errorbar(T, [x["tau"][0] for x in c], yerr=[[x["tau"][0] - x["tau"][1] for x in c], [x["tau"][2] - x["tau"][0] for x in c]],
               marker="o", color="k", ms=4, capsize=2, lw=1, label="Monte Carlo")
ax[1].axhline(S["mean_tau_loo"], ls=":", color="k", lw=1, label="leave-one-out")
ax2 = ax[1].twinx(); ax2.plot(T, [x["used"] for x in c], ls="--", color="0.5", lw=1); ax2.set_ylabel("Distinct optimisations", color="0.4")
ax2.spines["top"].set_visible(False)
ax[1].set_xscale("log"); ax[1].set_xlabel("Permutations $T$"); ax[1].set_ylabel(r"Kendall $\tau_b$ with exact"); ax[1].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig("figures/fig_conv.pdf"); plt.close(fig)
print("ok")
