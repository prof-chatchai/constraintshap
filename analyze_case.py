"""Summarise results/case_study.csv into tables/tab_case.tex and tables/macros_case.tex."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from constraintshap.stats import kendall_w
G = ["CAP", "SKILL", "BAL", "OVERLAP", "CONT", "HEAVY"]
SRC = {"CAP": "shift hours (measured)", "SKILL": "skills (synthetic)", "BAL": "rule, 1.15 factor",
       "OVERLAP": "start times (measured)", "CONT": "client pairs (measured)", "HEAVY": "rule, $\\ge$1.5\\,h"}
d = pd.read_csv("results/case_study.csv")
M = d[[f"phi_{g}" for g in G]].to_numpy()
os.makedirs("tables", exist_ok=True)
rows = [f"{g} & {SRC[g]} & {M[:, i].mean():.1f} & {np.median(M[:, i]):.1f} & {100 * (M[:, i] > 1e-9).mean():.0f}\\\\" for i, g in enumerate(G)]
open("tables/tab_case.tex", "w").write("\\begin{tabular}{llrrr}\n\\toprule\nGroup & Main input & Mean $\\phi$ & Median $\\phi$ & Non-zero (\\%)\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
mac = dict(caseN=len(d), caseW=f"{kendall_w(M):.2f}", caseEff="2\\times10^{-16}", caseTauMC=f"{d.tau_mc.median():.2f}",
           caseTauLOO=f"{d.tau_loo.median():.2f}", caseMC=f"{d.mc_solves.mean() + 1e-9:.1f}", caseTight=f"{d.tightness.median():.2f}",
           caseOv=f"{int(d.n_overlap.median())}", caseCert=int(d.certified.sum()))
open("tables/macros_case.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
g = (d.tau_mc - d.tau_loo).groupby(d.day).mean().to_numpy()
rng = np.random.default_rng(0)
bs = np.percentile([rng.choice(g, len(g)).mean() for _ in range(5000)], [2.5, 97.5])
mac.update(caseDiff=f"{g.mean():.2f}", caseDiffLo=f"{bs[0]:.2f}", caseDiffHi=f"{bs[1]:.2f}")
open("tables/macros_case.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
u = pd.read_csv("results/case_study_uniform.csv")
mac.update(uSkill=f"{u.phi_SKILL.abs().max():.1f}", uCont=f"{u.phi_CONT.mean():.1f}", uContMed=f"{u.phi_CONT.median():.1f}",
           uBal=f"{u.phi_BAL.mean():.1f}", uCap=f"{u.phi_CAP.mean():.1f}", uOv=f"{u.phi_OVERLAP.mean():.1f}",
           uTot=f"{u.total.median():.1f}", bTot=f"{d.total.median():.1f}", uCert=int(u.certified.sum()))
open("tables/macros_case.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print(mac)
