"""Summarise the case-study results into tables/tab_case.tex, tab_penalty.tex, tab_prov.tex and macros_case.tex."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from constraintshap.stats import kendall_w, tau
G = ["CAP", "SKILL", "BAL", "OVERLAP", "CONT", "HEAVY"]
SRC = {"CAP": "shift hours (measured)", "SKILL": "skills (synthetic)", "BAL": "rule, 1.15 factor",
       "OVERLAP": "start times (measured)", "CONT": "client pairs (measured)", "HEAVY": "rule, $\\ge$1.5\\,h"}
os.makedirs("../tables", exist_ok=True)
d = pd.read_csv("results/case_study.csv")
Mx = d[[f"phi_{g}" for g in G]].to_numpy()
rows = [f"{g} & {SRC[g]} & {Mx[:, i].mean():.1f} & {np.median(Mx[:, i]):.1f} & {d[f'pen_{g}'].mean():.1f} & {100 * (Mx[:, i] > 1e-6).mean():.0f}\\\\" for i, g in enumerate(G)]
open("../tables/tab_case.tex", "w").write("\\begin{tabular}{llrrrr}\n\\toprule\nGroup & Main input & Mean $\\varphi_g$ & Median $\\varphi_g$ & Mean penalty part & Non-zero (\\%)\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
g = (d.tau_mc - d.tau_loo).groupby(d.day).mean().to_numpy()
rng = np.random.default_rng(0)
bs = np.percentile([rng.choice(g, len(g)).mean() for _ in range(5000)], [2.5, 97.5])
effmax = float(d.shap_eff_err.max())
mac = dict(caseN=len(d), caseW=f"{kendall_w(Mx):.2f}", caseEff=("0" if effmax == 0 else f"{effmax:.0e}".replace("e-", "\\times10^{-") + "}"),
           caseTauMC=f"{d.tau_mc.median():.2f}", caseTauLOO=f"{d.tau_loo.median():.2f}", caseMC=f"{d.mc_solves.mean():.1f}",
           caseTight=f"{d.tightness.median():.2f}", caseOv=f"{int(d.n_overlap.median())}", caseCert=int(d.certified.sum()),
           caseDiff=f"{g.mean():.2f}", caseDiffLo=f"{bs[0]:.2f}", caseDiffHi=f"{bs[1]:.2f}",
           caseUnass=f"{d.unassigned_full.mean():.1f}",
           casePenShare=f"{100 * d[[f'pen_{x}' for x in G]].sum(axis=1).sum() / Mx.sum():.0f}")
u = pd.read_csv("results/case_study_uniform.csv")
mac.update(uSkill=f"{u.phi_SKILL.abs().max():.1f}", uCont=f"{u.phi_CONT.mean():.1f}", uContMed=f"{u.phi_CONT.median():.1f}",
           uBal=f"{u.phi_BAL.mean():.1f}", uCap=f"{u.phi_CAP.mean():.1f}", uOv=f"{u.phi_OVERLAP.mean():.1f}",
           uTot=f"{u.total.median():.1f}", bTot=f"{d.total.median():.1f}", uCert=int(u.certified.sum()))
# penalty sweep: ranking against M = 50 on the same instances
p = pd.read_csv("results/case_penalty.csv")
ref = p[p.penalty == 50].set_index("seed")
prow, taus_all = [], {}
for m, gm in p.groupby("penalty"):
    gm = gm.set_index("seed")
    ts = [tau(ref.loc[s, [f"phi_{x}" for x in G]].to_numpy(float), gm.loc[s, [f"phi_{x}" for x in G]].to_numpy(float)) for s in gm.index]
    top = np.mean([np.argmax(ref.loc[s, [f"phi_{x}" for x in G]].to_numpy(float)) == np.argmax(gm.loc[s, [f"phi_{x}" for x in G]].to_numpy(float)) for s in gm.index])
    share = 100 * gm[[f"pen_{x}" for x in G]].to_numpy().sum() / gm[[f"phi_{x}" for x in G]].to_numpy().sum()
    taus_all[m] = float(np.mean(ts))
    prow.append(f"{m:.0f} & {gm.total.median():.1f} & {gm.unassigned_full.mean():.2f} & {share:.0f} & {np.mean(ts):.2f} & {min(ts):.2f} & {100*top:.0f} & {int(gm.certified.sum())}\\\\")
open("../tables/tab_penalty.tex", "w").write("\\begin{tabular}{rrrrrrrr}\n\\toprule\n$M$ & Median $c(G)$ & Unassigned & Penalty share (\\%) & Mean $\\tau_b$ vs $M{=}50$ & Min $\\tau_b$ & Same top (\\%) & Certified\\\\\n\\midrule\n" + "\n".join(prow) + "\n\\bottomrule\n\\end{tabular}\n")
mac.update(penTauLow=f"{min(taus_all.values()):.2f}")
prov = json.load(open("results/case_provenance.json"))
NAMES = dict(dur="visit durations $d_v$", overlap="overlap set $\\Omega$ (from start times)", pairs="client visit pairs (CONT)",
             cap="capacities $C_n$ (shift hours)", travel="travel costs $\\tau_{vn}$", req="required skills $r_v$", skill="skill levels $s_n$",
             hits="criterion indices $H_{vn}$", max_visits="balance limits $B_n$", heavy="heavy-visit flag and limit", weights="weights $w_p$ (Delphi items)")
NOTE = dict(travel="measured times from a synthetic carer base", weights="100 synthetic Likert items", max_visits="$\\lceil 1.15\\,V/N\\rceil$", heavy="$d_v\\ge1.5$\\,h, at most 2 per carer")
open("../tables/tab_prov.tex", "w").write("\\begin{tabular}{lll}\n\\toprule\nModel input & Label & Note\\\\\n\\midrule\n" +
    "\n".join(f"{NAMES[k]} & {v.replace('_', chr(92)+'_')} & {NOTE.get(k, '')}\\\\" for k, v in prov.items()) + "\n\\bottomrule\n\\end{tabular}\n")
mac.update(provMeasured=sum(v == "MEASURED" for v in prov.values()), provTotal=len(prov))
open("../tables/macros_case.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print(mac)
