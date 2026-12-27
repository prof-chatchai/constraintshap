"""Summaries, LaTeX macros/tables, surrogate (pre-solve features only) + SHAP, McCabe approximation.
v0.2: intervals for quantities pooled over profiles and P resample seeds (clusters); Monte Carlo
convergence replayed from stored coalition tables; penalty decomposition; quality numbers read from
results/quality.json (written by run_quality.py) instead of being typed in."""
import ast, json, pathlib
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import r2_score
import shap
from constraintshap.stats import bootstrap_ci, cluster_bootstrap_ci, kendall_w, spearman_ci, tau
from constraintshap.model import GROUPS
from constraintshap.explain import mc_replay

df = pd.read_csv("results/benchmark.csv")
sz = pd.read_csv("results/sizes.csv")
sen = pd.read_csv("results/sensitivity.csv")
S = {"n_runs": len(df), "certified_rate": float(df.certified.mean()), "max_eff_err": float(df.shap_eff_err.max()),
     "certified_all": float(pd.concat([df, sz]).certified.mean())}
rows = []
for p, g in df.groupby("n_params"):
    r = {"n_params": int(p), "n": len(g), "cert": float(g.certified.mean())}
    for col in ("t_gen", "t_build", "t_explain", "peak_mb", "mc_err", "tau_mc", "tau_loo"):
        r[col] = bootstrap_ci(g[col].values, seed=1)
    rows.append(r)
S["by_params"] = rows
rho = {pf: {c: spearman_ci(g.n_params, g[c], seed=3) for c in ("t_build", "peak_mb", "t_explain")} for pf, g in df.groupby("profile")}
S["rho"] = rho
S["mc_solves_mean"], S["exact_solves"] = float(df.mc_solves.mean()), int(df.exact_solves.iloc[0])
d = (df.tau_mc - df.tau_loo).values
S["tau_diff"] = cluster_bootstrap_ci(d, df.seed.values, seed=4)            # seeds are the independent units
S["tau_diff_naive"] = bootstrap_ci(d, stat=np.mean, seed=4)
S["tau_diff_zero_frac"] = float((d == 0).mean())
S["mean_tau_mc"], S["mean_tau_loo"] = float(df.tau_mc.mean()), float(df.tau_loo.mean())
W = {pf: kendall_w(g[[f"phi_{x}" for x in GROUPS]].values) for pf, g in df[df.n_params == 4000].groupby("profile")}
S["kendall_w_by_profile"] = W
S["mean_phi"] = {x: float(df[f"phi_{x}"].mean()) for x in GROUPS}
S["mean_pen"] = {x: float(df[f"pen_{x}"].mean()) for x in GROUPS}
tot = df[[f"phi_{x}" for x in GROUPS]].sum(axis=1)
pen = df[[f"pen_{x}" for x in GROUPS]].sum(axis=1)
S["pen_share"] = cluster_bootstrap_ci((pen / tot).values, df.seed.values, seed=11)
S["unassigned_full"] = float(df.unassigned_full.mean())
# Monte Carlo convergence replayed from the stored coalition tables (no new optimisations)
TS, REPS = (1, 2, 5, 10, 20, 50, 100), 50
conv = {T: dict(err=[], tau=[], used=[]) for T in TS}
rng = np.random.default_rng(12)
for _, r in df.iterrows():
    tab = {int(k): v for k, v in json.loads(r.table).items()}
    ex = np.array([r[f"phi_{g}"] for g in GROUPS]); den = max(abs(tab[63]), 1e-9)
    for T in TS:
        e_, t_, u_ = [], [], []
        for _ in range(REPS):
            est, used = mc_replay(tab, T, rng)
            e_.append(np.abs(est - ex).sum() / den); t_.append(tau(ex, est)); u_.append(used)
        conv[T]["err"].append(np.mean(e_)); conv[T]["tau"].append(np.mean(t_)); conv[T]["used"].append(np.mean(u_))
S["mc_conv"] = [dict(T=T, err=cluster_bootstrap_ci(conv[T]["err"], df.seed.values, seed=13),
                     tau=cluster_bootstrap_ci(conv[T]["tau"], df.seed.values, seed=14), used=float(np.mean(conv[T]["used"]))) for T in TS]
loo_tau = float(df.tau_loo.mean())
S["mc_T_beats_loo"] = next((c["T"] for c in S["mc_conv"] if c["tau"][1] > loo_tau), None)
S["total_cost_by_profile"] = {k: bootstrap_ci(g.total_cost.values, seed=2) for k, g in df.groupby("profile")}
szr = []
for (V, N), g in sz.groupby(["n_visits", "n_staff"]):
    szr.append(dict(V=int(V), N=int(N), n=len(g), overlap=float(g.n_overlap.median()), t_explain=bootstrap_ci(g.t_explain.values, seed=5),
                    mc_err=bootstrap_ci(g.mc_err.values, seed=6), tau_mc=bootstrap_ci(g.tau_mc.values, seed=7), cert=float(g.certified.mean())))
S["sizes"] = szr
srr = []
for (w, p), g in sen.groupby(["widen", "n_params"]):
    srr.append(dict(widen=float(w), P=int(p), n=len(g), width=float(g.width_mean.mean()), tau_mean=bootstrap_ci(g.tau_mean.values, stat=np.mean, seed=8),
                    tau_min=float(g.tau_min.min()), top=float(g.top_same.mean()), rel=bootstrap_ci(g.rel_cost_change_max.values, seed=9)))
S["sensitivity"] = srr
X = pd.get_dummies(df[["profile"]]).astype(float)
X["logP"] = np.log10(df.n_params); X["n_overlap"] = df.n_overlap; X["mean_w"] = df.mean_w
X["tightness"] = df.tightness; X["mean_travel"] = df.mean_travel
y = df.total_cost
gb = GradientBoostingRegressor(random_state=0, n_estimators=150, max_depth=3)
folds = list(GroupKFold(5).split(X, y, groups=df.seed))
S["surrogate_cv_r2"] = float(r2_score(y, cross_val_predict(gb, X, y, cv=folds)))
gb.fit(X, y)
sv = shap.TreeExplainer(gb).shap_values(X)
S["shap_mean_abs"] = {c: float(v) for c, v in sorted(zip(X.columns, np.abs(sv).mean(0)), key=lambda t: -t[1])}
cc = {}
for f in pathlib.Path("constraintshap").glob("*.py"):
    for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        if isinstance(n, ast.FunctionDef):
            cc[f"{f.stem}.{n.name}"] = 1 + sum(isinstance(m, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.BoolOp, ast.IfExp, ast.comprehension)) for m in ast.walk(n))
S["mccabe_max"] = max(cc.items(), key=lambda t: t[1]); S["mccabe_mean"] = float(np.mean(list(cc.values()))); S["n_functions"] = len(cc)
S["loc"] = sum(len([l for l in f.read_text(encoding="utf-8").splitlines() if l.strip() and not l.strip().startswith("#")]) for f in pathlib.Path("constraintshap").glob("*.py"))
json.dump(S, open("results/summary.json", "w"), indent=1, default=float)

# ---- LaTeX macros and tables ----
def f(x, d=2): return f"{x:.{d}f}"
def ci(t, d=3): return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"
rp = json.load(open("results/repro.json")); q = json.load(open("results/quality.json"))
conv_by = {c["T"]: c for c in S["mc_conv"]}
M = {"nRuns": S["n_runs"], "nSize": len(sz), "nSens": len(sen), "certRate": f(100 * S["certified_all"], 1),
     "effErr": (lambda m, e: f"${m}\\times10^{{{int(e)}}}$")(*f"{S['max_eff_err']:.1e}".split("e")),
     "mcSolves": f(S["mc_solves_mean"], 1), "exSolves": S["exact_solves"], "tauMC": f(S["mean_tau_mc"]), "tauLOO": f(S["mean_tau_loo"]),
     "tauDiff": f(S["tau_diff"][0], 3), "tauDiffLo": f(S["tau_diff"][1], 3), "tauDiffHi": f(S["tau_diff"][2], 3),
     "tauDiffNaiveLo": f(S["tau_diff_naive"][1], 3), "tauDiffNaiveHi": f(S["tau_diff_naive"][2], 3), "tauZero": f(100 * S["tau_diff_zero_frac"], 0),
     "penShare": f(100 * S["pen_share"][0], 0), "penShareLo": f(100 * S["pen_share"][1], 0), "penShareHi": f(100 * S["pen_share"][2], 0),
     "unassFull": f(S["unassigned_full"], 1),
     "convErrTen": f(conv_by[10]["err"][0]), "convErrHundred": f(conv_by[100]["err"][0]), "convTauHundred": f(conv_by[100]["tau"][0]),
     "convUsedHundred": f(conv_by[100]["used"], 1), "mcBeatsLoo": S["mc_T_beats_loo"] if S["mc_T_beats_loo"] else "none",
     "surrR": f(S["surrogate_cv_r2"]), "ccMean": f(S["mccabe_mean"], 1), "ccMax": S["mccabe_max"][1], "ccMaxName": S["mccabe_max"][0].replace("_", r"\_"),
     "nFunc": S["n_functions"], "loc": S["loc"], "rerun": rp["n_rerun"], "identical": rp["identical"],
     "nTests": q["n_tests"], "nPassed": q["n_passed"], "covPct": f(q["coverage_pct"], 0)}
for k, v in W.items(): M["kw" + k.capitalize()] = f(v)
for c, nm in (("t_build", "Build"), ("peak_mb", "Mem"), ("t_explain", "Expl")):
    vals = [rho[pf][c][0] for pf in rho]; M["rho" + nm + "Min"], M["rho" + nm + "Max"] = f(min(vals)), f(max(vals))
wide = [r for r in srr if r["widen"] > 1]
M["sensWideTauMin"] = f(min(r["tau_min"] for r in wide)); M["sensWideTop"] = f(100 * min(r["top"] for r in wide), 0)
M["sensWideWidth"] = f(max(r["width"] for r in wide))
with open("../tables/macros.tex", "w", encoding="utf-8") as fh:
    for k, v in M.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
with open("../tables/tab_scaling.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{rrcccc}\n\\toprule\n$P$ & $n$ & Generate (s) & Assemble (s) & Explain (s) & Peak mem.\\ (MiB)\\\\\n\\midrule\n")
    for r in rows:
        fh.write(f"{r['n_params']} & {r['n']} & {ci(r['t_gen'])} & {ci(r['t_build'])} & {ci(r['t_explain'],2)} & {ci(r['peak_mb'],2)}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_rho.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lccc}\n\\toprule\nProfile & $\\rho$(assemble, $P$) & $\\rho$(memory, $P$) & $\\rho$(explain, $P$)\\\\\n\\midrule\n")
    for pf, v in rho.items():
        fh.write(f"{pf} & {ci(v['t_build'],2)} & {ci(v['peak_mb'],2)} & {ci(v['t_explain'],2)}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_shapley.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lrrr}\n\\toprule\nGroup & Mean $\\varphi_g$ & Share (\\%) & Penalty part of $\\varphi_g$\\\\\n\\midrule\n")
    tt = sum(S["mean_phi"].values())
    for g, v in S["mean_phi"].items(): fh.write(f"{g} & {v:.2f} & {100*v/tt:.1f} & {S['mean_pen'][g]:.2f}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_conv.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{rccc}\n\\toprule\n$T$ & Distinct optimisations & Relative $L_1$ error & Kendall $\\tau_b$ with exact\\\\\n\\midrule\n")
    for c in S["mc_conv"]: fh.write(f"{c['T']} & {c['used']:.1f} & {ci(c['err'],3)} & {ci(c['tau'],3)}\\\\\n")
    fh.write(f"\\midrule\nLOO & 7 & -- & {loo_tau:.3f}\\\\\n\\bottomrule\n\\end{{tabular}}\n")
with open("../tables/tab_sizes.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{rrrrcc}\n\\toprule\n$V$ & $N$ & $n$ & Overlap pairs & Explain (s) & MC error\\\\\n\\midrule\n")
    for r in szr:
        fh.write(f"{r['V']} & {r['N']} & {r['n']} & {r['overlap']:.0f} & {ci(r['t_explain'],1)} & {ci(r['mc_err'],2)}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_sens.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{rrrcccc}\n\\toprule\nWidening & $P$ & $n$ & Mean width & Mean $\\tau_b$ vs nominal & Min $\\tau_b$ & Same top group (\\%)\\\\\n\\midrule\n")
    for r in srr:
        fh.write(f"{r['widen']:.0f}$\\times$ & {r['P']} & {r['n']} & {r['width']:.3f} & {ci(r['tau_mean'],2)} & {r['tau_min']:.2f} & {100*r['top']:.0f}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print("ok", json.dumps({k: S[k] for k in ("tau_diff", "tau_diff_naive", "pen_share", "mc_conv", "sensitivity", "surrogate_cv_r2")}, default=float)[:3000])
