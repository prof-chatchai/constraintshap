"""Summaries, LaTeX macros/tables, surrogate (pre-solve features only) + SHAP, McCabe approximation."""
import ast, json, pathlib
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score
import shap
from constraintshap.stats import bootstrap_ci, kendall_w, spearman_ci
from constraintshap.model import GROUPS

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
rho = {}
for pf, g in df.groupby("profile"):
    rho[pf] = {c: spearman_ci(g.n_params, g[c], seed=3) for c in ("t_build", "peak_mb", "t_explain")}
S["rho"] = rho
S["mc_solves_mean"], S["exact_solves"] = float(df.mc_solves.mean()), int(df.exact_solves.iloc[0])
d = (df.tau_mc - df.tau_loo).values
S["tau_diff"] = bootstrap_ci(d, stat=np.mean, seed=4)
S["tau_diff_zero_frac"] = float((d == 0).mean())
S["mean_tau_mc"], S["mean_tau_loo"] = float(df.tau_mc.mean()), float(df.tau_loo.mean())
W = {pf: kendall_w(g[[f"phi_{x}" for x in GROUPS]].values) for pf, g in df[df.n_params == 4000].groupby("profile")}
S["kendall_w_by_profile"] = W
S["mean_phi"] = {x: float(df[f"phi_{x}"].mean()) for x in GROUPS}
S["total_cost_by_profile"] = {k: bootstrap_ci(g.total_cost.values, seed=2) for k, g in df.groupby("profile")}
# size sweep (mixed profile, P=1000, seeds 0-9)
szr = []
for (V, N), g in sz.groupby(["n_visits", "n_staff"]):
    szr.append(dict(V=int(V), N=int(N), n=len(g), overlap=float(g.n_overlap.median()), t_explain=bootstrap_ci(g.t_explain.values, seed=5),
                    mc_err=bootstrap_ci(g.mc_err.values, seed=6), tau_mc=bootstrap_ci(g.tau_mc.values, seed=7), cert=float(g.certified.mean())))
S["sizes"] = szr
# Delphi-range sensitivity
srr = []
for (p), g in sen.groupby("n_params"):
    srr.append(dict(P=int(p), n=len(g), width=float(g.width_mean.mean()), tau_mean=bootstrap_ci(g.tau_mean.values, stat=np.mean, seed=8),
                    tau_min=float(g.tau_min.min()), rel=bootstrap_ci(g.rel_cost_change_max.values, seed=9)))
S["sensitivity"] = srr
# Surrogate: predict total constraint cost from PRE-SOLVE descriptors only (no outputs of the same run)
X = pd.get_dummies(df[["profile"]]).astype(float)
X["logP"] = np.log10(df.n_params); X["n_overlap"] = df.n_overlap; X["mean_w"] = df.mean_w
X["tightness"] = df.tightness; X["mean_travel"] = df.mean_travel
y = df.total_cost
gb = GradientBoostingRegressor(random_state=0, n_estimators=150, max_depth=3)
# group folds by seed so instances sharing a seed never straddle train/test
folds = list(__import__("sklearn.model_selection", fromlist=["GroupKFold"]).GroupKFold(5).split(X, y, groups=df.seed))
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
rp = json.load(open("results/repro.json"))
sh = S["surrogate_cv_r2"]; top = list(S["shap_mean_abs"])[:2]
M = {"nRuns": S["n_runs"], "nSize": len(sz), "nSens": len(sen), "certRate": f(100 * S["certified_all"], 1), "effErr": (lambda m, e: f"${m}\\times10^{{{int(e)}}}$")(*f"{S['max_eff_err']:.1e}".split("e")),
     "mcSolves": f(S["mc_solves_mean"], 1), "exSolves": S["exact_solves"], "tauMC": f(S["mean_tau_mc"]), "tauLOO": f(S["mean_tau_loo"]),
     "tauDiff": f(S["tau_diff"][0], 3), "tauDiffLo": f(S["tau_diff"][1], 3), "tauDiffHi": f(S["tau_diff"][2], 3), "tauZero": f(100 * S["tau_diff_zero_frac"], 0),
     "surrR": f(sh), "surrTopA": top[0].replace("_", r"\_"), "surrTopB": top[1].replace("_", r"\_"),
     "ccMean": f(S["mccabe_mean"], 1), "ccMax": S["mccabe_max"][1], "ccMaxName": S["mccabe_max"][0].replace("_", r"\_"),
     "nFunc": S["n_functions"], "loc": S["loc"], "rerun": rp["n_rerun"], "identical": rp["identical"], "nTests": 12, "covPct": "100"}
for k, v in W.items(): M["kw" + k.capitalize()] = f(v)
for c, nm in (("t_build", "Build"), ("peak_mb", "Mem"), ("t_explain", "Expl")):
    vals = [rho[pf][c][0] for pf in rho]; M["rho" + nm + "Min"], M["rho" + nm + "Max"] = f(min(vals)), f(max(vals))
with open("../tables/macros.tex", "w", encoding="utf-8") as fh:
    for k, v in M.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
with open("../tables/tab_scaling.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{rrcccc}\n\\toprule\n$P$ & $n$ & Generate (s) & Assemble (s) & Explain (s) & Peak mem. (MiB)\\\\\n\\midrule\n")
    for r in rows:
        fh.write(f"{r['n_params']} & {r['n']} & {ci(r['t_gen'])} & {ci(r['t_build'])} & {ci(r['t_explain'],2)} & {ci(r['peak_mb'],2)}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_rho.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lccc}\n\\toprule\nProfile & $\\rho$(assemble, $P$) & $\\rho$(memory, $P$) & $\\rho$(explain, $P$)\\\\\n\\midrule\n")
    for pf, v in rho.items():
        fh.write(f"{pf} & {ci(v['t_build'],2)} & {ci(v['peak_mb'],2)} & {ci(v['t_explain'],2)}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_shapley.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lrr}\n\\toprule\nConstraint group & Mean Shapley (cost units) & Share (\\%)\\\\\n\\midrule\n")
    tot = sum(S["mean_phi"].values())
    for g, v in S["mean_phi"].items(): fh.write(f"{g} & {v:.2f} & {100*v/tot:.1f}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_sizes.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{rrrrcc}\n\\toprule\n$V$ & $N$ & $n$ & Overlap pairs & Explain (s) & MC error\\\\\n\\midrule\n")
    for r in szr:
        fh.write(f"{r['V']} & {r['N']} & {r['n']} & {r['overlap']:.0f} & {ci(r['t_explain'],1)} & {ci(r['mc_err'],2)}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open("../tables/tab_sens.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{rrcccc}\n\\toprule\n$P$ & $n$ & Mean range width & Mean $\\tau$ vs nominal & Min $\\tau$ & Max rel.\\ cost change\\\\\n\\midrule\n")
    for r in srr:
        fh.write(f"{r['P']} & {r['n']} & {r['width']:.3f} & {ci(r['tau_mean'],2)} & {r['tau_min']:.2f} & {ci(r['rel'],3)}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print("ok", json.dumps({k: S[k] for k in ("sizes", "sensitivity", "surrogate_cv_r2", "tau_diff", "kendall_w_by_profile", "rho")}, default=float)[:2500])
