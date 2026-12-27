# SPDX-License-Identifier: MIT
"""MILP assignment model with named constraint groups, solved by HiGHS via SciPy (Adapter).

v0.2: every solve is re-checked outside the solver (primal feasibility of the returned integer
point against the active constraints, and recomputation of its objective), and the unassigned-visit
penalty M is a constructor argument so that its influence on attributions can be studied.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, vstack, csr_matrix
from .instance import Instance

GROUPS = ("CAP", "SKILL", "BAL", "OVERLAP", "CONT", "HEAVY")
UNASSIGNED_PENALTY = 50.0
FEAS_TOL = 1e-6


class AssignmentModel:
    def __init__(self, inst: Instance, w=None, penalty: float = UNASSIGNED_PENALTY):
        self.inst, self.penalty = inst, float(penalty)
        V, N = inst.n_visits, inst.n_staff
        self.nx = V * N
        self.nvar = self.nx + V
        w = inst.registry.values() if w is None else np.asarray(w, float)
        extra = 2.0 * w[inst.hits].sum(axis=2)              # V x N parameter-driven cost
        self.c = np.concatenate([(inst.travel + extra).ravel(), np.full(V, self.penalty)])
        self._blocks = self._build_blocks()
        self.groups = GROUPS
        self.last = {}

    def add_group(self, name: str, A, lb, ub):
        """Register a user-defined constraint group lb <= A x <= ub over the variables (x_vn, u_v).

        A has shape (rows, n_visits*n_staff + n_visits); x_vn is column v*n_staff + n, u_v is column
        n_visits*n_staff + v. The group becomes a player in every explainer that reads model.groups.
        """
        if name in self.groups or name == "cover":
            raise ValueError(f"group name already used: {name}")
        A = csr_matrix(A, dtype=float)
        lb, ub = np.asarray(lb, float).ravel(), np.asarray(ub, float).ravel()
        if A.shape[1] != self.nvar or lb.shape != (A.shape[0],) or ub.shape != (A.shape[0],):
            raise ValueError("A must have nvar columns and lb, ub one entry per row")
        if not np.isfinite(A.data).all():
            raise ValueError("A must contain only finite coefficients")
        if np.isnan(lb).any() or np.isnan(ub).any():
            raise ValueError("lb and ub must not contain NaN (use -inf/inf for a free side)")
        if (lb > ub).any():
            raise ValueError("lb must not exceed ub")
        self._blocks[name] = (A, lb, ub)
        self.groups = self.groups + (name,)
        return self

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

    def _skill_ub(self, active):
        xub = np.ones(self.nvar)
        if "SKILL" in active:
            forb = (self.inst.skill[None, :] < self.inst.req[:, None]).ravel()
            xub[: self.nx][forb] = 0
        return xub

    def check(self, x, active) -> bool:
        """Independent check of a candidate point: integrality, bounds, every active row, cover."""
        x = np.asarray(x, float)
        xr = np.round(x)
        if np.abs(x - xr).max() > FEAS_TOL:
            return False
        if (xr < 0).any() or (xr > self._skill_ub(active)).any():
            return False
        for g in ["cover"] + [g for g in self.groups if g in active and g != "SKILL"]:
            A, lb, ub = self._blocks[g]
            ax = A @ xr
            if (ax < lb - FEAS_TOL).any() or (ax > ub + FEAS_TOL).any():
                return False
        return True

    def solve(self, active: frozenset):
        active = frozenset(active)
        blocks = [self._blocks["cover"]] + [self._blocks[g] for g in self.groups if g in active and g != "SKILL"]
        A = vstack([b[0] for b in blocks]).tocsr()
        lb = np.concatenate([b[1] for b in blocks])
        ub = np.concatenate([b[2] for b in blocks])
        res = milp(self.c, constraints=LinearConstraint(A, lb, ub), integrality=np.ones(self.nvar),
                   bounds=Bounds(np.zeros(self.nvar), self._skill_ub(active)), options={"mip_rel_gap": 0.0})
        if res.x is None:
            self.last = dict(feasible=False, n_unassigned=None)
            return float("nan"), False
        xr = np.round(res.x)
        feasible = self.check(res.x, active)
        f_re = float(self.c @ xr)
        solver_ok = res.status == 0 and res.mip_gap is not None and res.mip_gap <= 1e-9
        obj_ok = abs(f_re - float(res.fun)) <= 1e-6 * max(1.0, abs(f_re))
        self.last = dict(feasible=feasible, obj_ok=obj_ok, n_unassigned=int(xr[self.nx:].sum()))
        return f_re, bool(solver_ok and feasible and obj_ok)

    def unassigned_range(self, active: frozenset, opt: float, rel_tol: float = 1e-9):
        """(min, max) number of unassigned visits over solutions with objective <= opt*(1+rel_tol).

        The primary objective is unchanged; this only exposes whether the penalty/service split of a
        coalition is unique when the optimum is tied (min == max) and supplies a deterministic choice."""
        active = frozenset(active)
        blocks = [self._blocks["cover"]] + [self._blocks[g] for g in self.groups if g in active and g != "SKILL"]
        A = vstack([b[0] for b in blocks] + [csr_matrix(self.c.reshape(1, -1))]).tocsr()
        lb = np.concatenate([b[1] for b in blocks] + [[-np.inf]])
        ub = np.concatenate([b[2] for b in blocks] + [[opt + rel_tol * max(1.0, abs(opt))]])
        cu = np.zeros(self.nvar)
        cu[self.nx:] = 1.0
        out = []
        for sgn in (1.0, -1.0):
            res = milp(sgn * cu, constraints=LinearConstraint(A, lb, ub), integrality=np.ones(self.nvar),
                       bounds=Bounds(np.zeros(self.nvar), self._skill_ub(active)), options={"mip_rel_gap": 0.0})
            if res.x is None or res.status != 0:
                raise RuntimeError(f"tie-break solve failed for coalition {sorted(active)}: {res.message}")
            out.append(int(round(sgn * res.fun)))
        return out[0], out[1]
