"""MILP assignment model with named constraint groups, solved by HiGHS via SciPy (Adapter)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, vstack, csr_matrix
from .instance import Instance

GROUPS = ("CAP", "SKILL", "BAL", "OVERLAP", "CONT", "HEAVY")
UNASSIGNED_PENALTY = 50.0


class AssignmentModel:
    def __init__(self, inst: Instance, w=None):
        self.inst = inst
        V, N = inst.n_visits, inst.n_staff
        self.nx = V * N
        self.nvar = self.nx + V
        w = inst.registry.values() if w is None else np.asarray(w, float)
        extra = 2.0 * w[inst.hits].sum(axis=2)              # V x N parameter-driven cost
        self.c = np.concatenate([(inst.travel + extra).ravel(), np.full(V, UNASSIGNED_PENALTY)])
        self._blocks = self._build_blocks()

    def _x(self, v, n):
        return v * self.inst.n_staff + n

    def _build_blocks(self):
        i, V, N = self.inst, self.inst.n_visits, self.inst.n_staff
        cover = lil_matrix((V, self.nvar))
        for v in range(V):
            for n in range(N):
                cover[v, self._x(v, n)] = 1
            cover[v, self.nx + v] = 1
        B = {"cover": (csr_matrix(cover), np.ones(V), np.ones(V))}
        cap = lil_matrix((N, self.nvar))
        bal = lil_matrix((N, self.nvar))
        hv = lil_matrix((N, self.nvar))
        for n in range(N):
            for v in range(V):
                cap[n, self._x(v, n)] = i.dur[v]
                bal[n, self._x(v, n)] = 1
                if i.heavy[v]:
                    hv[n, self._x(v, n)] = 1
        B["CAP"] = (csr_matrix(cap), np.full(N, -np.inf), i.cap)
        B["BAL"] = (csr_matrix(bal), np.full(N, -np.inf), i.max_visits.astype(float))
        B["HEAVY"] = (csr_matrix(hv), np.full(N, -np.inf), np.full(N, 2.0))
        ov = lil_matrix((max(1, len(i.overlap)) * N, self.nvar))
        r = 0
        for a, b in i.overlap:
            for n in range(N):
                ov[r, self._x(a, n)] = 1
                ov[r, self._x(b, n)] = 1
                r += 1
        B["OVERLAP"] = (csr_matrix(ov[:r]), np.full(r, -np.inf), np.ones(r))
        P = V // 2
        co = lil_matrix((P * N, self.nvar))
        r = 0
        for p in range(P):
            for n in range(N):
                co[r, self._x(2 * p, n)] = 1
                co[r, self._x(2 * p + 1, n)] = -1
                r += 1
        B["CONT"] = (csr_matrix(co), np.zeros(r), np.zeros(r))
        return B

    def solve(self, active: frozenset):
        i, V, N = self.inst, self.inst.n_visits, self.inst.n_staff
        blocks = [self._blocks["cover"]] + [self._blocks[g] for g in GROUPS if g in active and g != "SKILL"]
        A = vstack([b[0] for b in blocks]).tocsr()
        lb = np.concatenate([b[1] for b in blocks])
        ub = np.concatenate([b[2] for b in blocks])
        xub = np.ones(self.nvar)
        if "SKILL" in active:
            forb = (i.skill[None, :] < i.req[:, None]).ravel()
            xub[: self.nx][forb] = 0
        res = milp(self.c, constraints=LinearConstraint(A, lb, ub), integrality=np.ones(self.nvar),
                   bounds=Bounds(np.zeros(self.nvar), xub), options={"mip_rel_gap": 0.0})
        certified = res.status == 0 and res.mip_gap is not None and res.mip_gap <= 1e-9
        return (float(res.fun) if res.x is not None else float("nan")), bool(certified)
