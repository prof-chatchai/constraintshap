"""R6: diagnose the R7 exact verifier from archived evidence + one root-node micro-benchmark (no B&B run).

(a) archive: nodes, seconds, throughput, open nodes and relative gap per R7 category;
(b) root LP of one coalition: time of HiGHS LP vs the exact weak-duality bound computed
    (i) with fractions.Fraction as in R7 and (ii) with a candidate dyadic-integer kernel
    (every IEEE double is m*2^e, so all terms share the denominator 2^K: exact, integer-only);
    both bounds must be identical (regression);
(c) relaxation strength at the root: certified LP bound vs incumbent for the 33 open coalitions' hardest case.
Usage: python r6_verifier.py <bnb_json> <constraintshap_code_dir> <out_json> [coalition]
"""
import json
import math
import statistics as st
import sys
import time
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import vstack

bnb, code, out = sys.argv[1:4]
coal = frozenset(sys.argv[4].split("|")) if len(sys.argv) > 4 else frozenset({"BAL", "CONT", "SKILL"})
sys.path.insert(0, code)
from constraintshap.instance import InstanceGenerator  # noqa: E402
from constraintshap.model import AssignmentModel  # noqa: E402

co = json.load(open(bnb, encoding="utf-8"))
R = {"archive": {}}
for cat in sorted(set(v["category"] for v in co["coalitions"].values())):
    rs = [v for v in co["coalitions"].values() if v["category"] == cat]
    nodes = [r.get("nodes", 0) for r in rs]
    secs = [r["seconds"] for r in rs]
    d = {"n": len(rs), "median_nodes": st.median(nodes), "median_seconds": st.median(secs),
         "nodes_per_sec_median": st.median([n / max(s, 1e-3) for n, s in zip(nodes, secs)])}
    if cat == "VERIFIED FEASIBLE":
        d["median_open"] = st.median(r.get("open", 0) for r in rs)
        d["median_rel_gap"] = st.median(r["certified_abs_gap"] / r["obj"] for r in rs)
    R["archive"][cat] = d

prof, P, seed = co["instance"].split("|")
m = AssignmentModel(InstanceGenerator(prof).generate(int(seed), int(P)))
blocks = [m._blocks["cover"]] + [m._blocks[g] for g in m.groups if g in coal and g != "SKILL"]
A = vstack([b[0] for b in blocks]).tocsr()
lb = np.concatenate([b[1] for b in blocks])
ub = np.concatenate([b[2] for b in blocks])
fu, fl = np.isfinite(ub), np.isfinite(lb)
Aub = vstack([A[fu], -A[fl]]).tocsr()
bub = np.concatenate([ub[fu], -lb[fl]])
xl, xu = np.zeros(m.nvar), m._skill_ub(coal)
c = np.asarray(m.c, float)

t0 = time.perf_counter()
for _ in range(10):
    res = linprog(c, A_ub=Aub, b_ub=bub, bounds=list(zip(xl, xu)), method="highs")
t_lp = (time.perf_counter() - t0) / 10
mu = np.maximum(-res.ineqlin.marginals, 0.0)


def bound_fraction():
    r = [F(float(v)) for v in c]
    const = F(0)
    for t in np.nonzero(mu)[0]:
        w = F(float(mu[t]))
        const -= w * F(float(bub[t]))
        for q in range(Aub.indptr[t], Aub.indptr[t + 1]):
            r[Aub.indices[q]] += w * F(float(Aub.data[q]))
    return const + sum((rj * F(float(xl[j])) if rj > 0 else rj * F(float(xu[j]))) for j, rj in enumerate(r) if rj != 0)


def dyadic(x):
    mant, ex = math.frexp(float(x))
    return int(mant * 2 ** 53), ex - 53   # exact: x = M * 2^E


K = 2260  # h = K/2 = 1130 >= 1126 = 1074 + 52: every double (incl. subnormals, mantissa scaled 2^53) is an exact integer


def timed(f, k=5):
    t0 = time.perf_counter()
    for _ in range(k):
        v = f()
    return v, (time.perf_counter() - t0) / k


def bound_dyadic():
    """Same bound in integers: doubles scaled by 2^h exactly; r at 2^K, bounds at 2^h, total at 2^(K+h)."""
    h = K // 2
    sc = lambda x: (lambda M, E: M << (E + h))(*dyadic(x))
    r = [sc(v) << h for v in c]
    const = 0
    for t in np.nonzero(mu)[0]:
        w = sc(mu[t])
        const -= w * sc(bub[t])
        for q in range(Aub.indptr[t], Aub.indptr[t + 1]):
            r[Aub.indices[q]] += w * sc(Aub.data[q])
    tot = const << h
    for j, rj in enumerate(r):
        if rj > 0:
            tot += rj * sc(xl[j])
        elif rj < 0:
            tot += rj * sc(xu[j])
    return F(tot, 1 << (K + h))


vF, tF = timed(bound_fraction)
vD, tD = timed(bound_dyadic)
inc = F(co["coalitions"]["|".join(sorted(coal))]["obj"])
R["root_benchmark"] = {"coalition": "|".join(sorted(coal)), "n_vars": int(m.nvar), "n_rows": int(Aub.shape[0]),
                       "nnz": int(Aub.nnz), "nonzero_multipliers": int(np.count_nonzero(mu)),
                       "t_lp_s": t_lp, "t_bound_fraction_s": tF, "t_bound_dyadic_s": tD,
                       "speedup_dyadic": tF / tD, "bounds_identical": vF == vD,
                       "root_bound": float(vF), "incumbent": float(inc), "root_rel_gap": float((inc - vF) / inc),
                       "lp_float_value": float(res.fun)}
json.dump(R, open(out, "w", encoding="utf-8"), indent=1)
print(json.dumps(R, indent=1))
