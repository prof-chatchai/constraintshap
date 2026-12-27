"""Deterministic regression + adversarial tests for the R4-R8 audit code (pytest or `python test_r4r8.py`)."""
import json
import math
import os
import random
import sys
from fractions import Fraction as F
from itertools import combinations, product
from math import factorial

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certlib as C  # noqa: E402

BNB = os.path.join(HERE, "..", "..", "evidence", "certified_bnb_dense10s0.json")


def _small_game(n, rng):
    sub = [frozenset(c) for r in range(n + 1) for c in combinations(range(n), r)]
    g = {s: F(rng.randint(0, 50), 7) for s in sub}
    w = {k: F(factorial(k) * factorial(n - k - 1), factorial(n)) for k in range(n)}
    return sub, g, w


def test_sharp_bound_bruteforce_vertices():
    """For n=3 enumerate every vertex of the error box: max |err| equals max(A, B) exactly."""
    rng = random.Random(1)
    for _ in range(20):
        sub, g, w = _small_game(3, rng)
        for i in range(3):
            A = sum(w[len(s)] * g[s] for s in sub if i not in s)
            B = sum(w[len(s)] * g[s | {i}] for s in sub if i not in s)
            best_lo, best_hi = F(0), F(0)
            for bits in product((0, 1), repeat=len(sub)):
                e = {s: g[s] * b for s, b in zip(sub, bits)}
                x = sum(w[len(s)] * (e[s | {i}] - e[s]) for s in sub if i not in s)
                best_lo, best_hi = min(best_lo, x), max(best_hi, x)
            assert best_lo == -A and best_hi == B


def test_load_is_conservative():
    co, obj, lb = C.load(BNB)
    for s in C.SUBSETS:
        r = co[C.key(s)]
        assert lb[s] < F(r["certified_lb"]) and obj[s] >= F(r["obj"]) - F(math.ulp(r["obj"]))


def test_closure_sound_and_monotone():
    _, obj, lb = C.load(BNB)
    o2, l2 = C.closure(obj, lb)
    for s in C.SUBSETS:
        assert l2[s] >= lb[s] and o2[s] <= obj[s] and l2[s] <= o2[s]
    for s, t in C.ROWS:
        assert o2[s] <= o2[t] and l2[s] <= l2[t]


def test_dual_certificate_adversarial():
    """Any y >= 0 must give an outer bound >= the LP optimum (weak duality), even garbage y."""
    _, obj, lb = C.load(BNB)
    gap = {s: obj[s] - lb[s] for s in C.SUBSETS}
    lp = C.MonotoneLP(obj, gap)
    rng = random.Random(7)
    for i in C.G:
        c = C.cvec(i)
        fval, cert, _ = lp.maximise(c)
        assert float(cert) >= fval - 1e-9
        for _ in range(3):
            y = [F(rng.randint(0, 3), rng.randint(1, 5)) for _ in C.ROWS]
            assert lp.outer(c, y) >= cert - F(1, 10 ** 9)
        assert lp.outer(c, [F(0)] * len(C.ROWS)) == C.box_range(i, gap)[1]   # y = 0 recovers the box bound


def test_monotone_never_wider_than_box():
    _, obj, lb = C.load(BNB)
    gap = {s: obj[s] - lb[s] for s in C.SUBSETS}
    lp = C.MonotoneLP(obj, gap)
    for i in C.G:
        lo, hi = C.box_range(i, gap)
        r = lp.range(i)
        assert lo <= r["lo_cert"] + F(1, 10 ** 12) and r["hi_cert"] <= hi + F(1, 10 ** 12)


def test_dyadic_kernel_exact():
    """Dyadic integer scaling reproduces Fraction products exactly, incl. subnormals and extremes."""
    def dy(x):
        m, e = math.frexp(x)
        return int(m * 2 ** 53), e - 53
    rng = random.Random(3)
    vals = [0.0, -0.0, 5e-324, -5e-324, 1e-300, 1.7976931348623157e308, -2.5, 0.1, 1 / 3]
    vals += [rng.uniform(-1e6, 1e6) for _ in range(200)]
    h = 1130  # 1100 failed on subnormals (found by this test; min exponent after 2^53 scaling is -1126)
    for a in vals:
        for b in vals[:20]:
            ma, ea = dy(a)
            mb, eb = dy(b)
            got = F((ma << (ea + h)) * (mb << (eb + h)), 1 << (2 * h))
            assert got == F(a) * F(b)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    res = {}
    for f in fns:
        try:
            f()
            res[f.__name__] = "PASS"
        except AssertionError as ex:
            res[f.__name__] = f"FAIL {ex!r}"
    print(json.dumps(res, indent=1))
    sys.exit(0 if all(v == "PASS" for v in res.values()) else 1)
