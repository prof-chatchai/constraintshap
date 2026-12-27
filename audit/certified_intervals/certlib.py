"""Shared exact routines for the R4-R8 audit of Manuscript C (isolated; never imported by production code).

Model (one instance, 6 constraint groups, 64 coalitions):
  obj_S : objective of a verified feasible incumbent  -> obj_S >= v_S
  lb_S  : certified lower bound from exact B&B         -> lb_S  <= v_S
  e_S   = obj_S - v_S in [0, g_S], g_S = obj_S - lb_S
  err_i = phihat_i - phi_i = sum_{S not containing i} w(|S|) (e_{S+i} - e_S)
Monotonicity (adding a group only adds rows, objective fixed): v_S <= v_{S+j}.
All arithmetic that supports a claim is exact (fractions.Fraction); floats only seed LP multipliers.
"""
import json
from fractions import Fraction as F
from itertools import combinations
from math import factorial, ulp

import numpy as np
from scipy.optimize import linprog

G = ("CAP", "SKILL", "BAL", "OVERLAP", "CONT", "HEAVY")
N_G = len(G)
SUBSETS = [frozenset(c) for r in range(N_G + 1) for c in combinations(G, r)]
IDX = {s: k for k, s in enumerate(SUBSETS)}
W = {s: F(factorial(s) * factorial(N_G - s - 1), factorial(N_G)) for s in range(N_G)}
ROWS = [(s, s | {j}) for s in SUBSETS for j in G if j not in s]


def key(s):
    return "EMPTY" if not s else "|".join(sorted(s))


def load(path):
    """Return (raw coalition dict, obj, lb) as sound Fractions.

    The archive stores float(exact value), rounded to nearest (error <= 0.5 ulp). To stay sound:
    obj uses the exact rational 'obj_exact' when stored, else float + 1 ulp (never below the incumbent);
    lb uses float - 1 ulp (never above the certified bound)."""
    co = json.load(open(path, encoding="utf-8"))["coalitions"]

    def o(r):
        return F(r["obj_exact"]) if "obj_exact" in r else F(r["obj"]) + F(ulp(r["obj"]))

    obj = {s: o(co[key(s)]) for s in SUBSETS}
    lb = {s: F(co[key(s)]["certified_lb"]) - F(ulp(co[key(s)]["certified_lb"])) for s in SUBSETS}
    assert all(obj[s] >= lb[s] for s in SUBSETS)
    return co, obj, lb


def shapley(val):
    return {i: sum(W[len(s)] * (val[s | {i}] - val[s]) for s in SUBSETS if i not in s) for i in G}


def cvec(i):
    """Coefficients of err_i in e (length 64)."""
    c = [F(0)] * len(SUBSETS)
    for s in SUBSETS:
        if i not in s:
            c[IDX[s | {i}]] += W[len(s)]
            c[IDX[s]] -= W[len(s)]
    return c


def box_range(i, gap):
    c = cvec(i)
    hi = sum(max(F(0), v) * gap[SUBSETS[k]] for k, v in enumerate(c))
    lo = -sum(max(F(0), -v) * gap[SUBSETS[k]] for k, v in enumerate(c))
    return lo, hi


def closure(obj, lb):
    """Certificate reuse across coalitions (exact, free):
    an incumbent of T (T superset of S) is feasible for S  -> obj'_S = min_{T>=S} obj_T;
    a lower bound of R (R subset of T) is valid for T         -> lb'_T  = max_{R<=T} lb_R."""
    obj2 = {s: min(obj[t] for t in SUBSETS if s <= t) for s in SUBSETS}
    lb2 = {t: max(lb[r] for r in SUBSETS if r <= t) for t in SUBSETS}
    return obj2, lb2


class MonotoneLP:
    """max / min of err_i over {0<=e<=g, e_T - e_S <= obj_T - obj_S}; outer bound certified by a rational dual."""

    def __init__(self, obj, gap):
        self.obj, self.gap = obj, gap
        m, n = len(ROWS), len(SUBSETS)
        self.M = np.zeros((m, n))
        self.b = []
        for r, (s, t) in enumerate(ROWS):
            self.M[r, IDX[t]], self.M[r, IDX[s]] = 1.0, -1.0
            self.b.append(obj[t] - obj[s])
        self.bf = np.array([float(x) for x in self.b])
        self.bounds = [(0.0, float(gap[s])) for s in SUBSETS]

    def outer(self, c, y):
        r = list(c)
        for k, (s, t) in enumerate(ROWS):
            if y[k]:
                r[IDX[t]] -= y[k]
                r[IDX[s]] += y[k]
        return (sum(max(F(0), r[k]) * self.gap[SUBSETS[k]] for k in range(len(SUBSETS)))
                + sum(y[k] * self.b[k] for k in range(len(ROWS))))

    def inner(self, c, x):
        xe = [min(max(F(v), F(0)), self.gap[SUBSETS[k]]) for k, v in enumerate(x)]
        if any(xe[IDX[t]] - xe[IDX[s]] > self.b[k] for k, (s, t) in enumerate(ROWS)):
            return None
        return sum(c[k] * xe[k] for k in range(len(SUBSETS)))

    def maximise(self, c):
        res = linprog(-np.array([float(v) for v in c]), A_ub=self.M, b_ub=self.bf, bounds=self.bounds, method="highs")
        assert res.status == 0, res.message
        y = [max(F(0), F(-float(v))) for v in res.ineqlin.marginals]
        return -res.fun, self.outer(c, y), self.inner(c, res.x)

    def range(self, i):
        c = cvec(i)
        hf, hc, hin = self.maximise(c)
        lf, lc, lin = self.maximise([-v for v in c])
        return {"lo_cert": -lc, "hi_cert": hc, "lo_float": -lf, "hi_float": hf,
                "lo_inner": None if lin is None else -lin, "hi_inner": hin}
