# SPDX-License-Identifier: MIT
"""Explainers over constraint groups (Strategy): exact Shapley, Monte Carlo Shapley, leave-one-out.

v0.2: the cached characteristic function also records the number of unassigned visits per coalition,
so that each attribution can be split into a penalty part (M x change in unassigned visits) and a
service part (travel and Delphi-weighted cost); and Monte Carlo estimates can be replayed from a full
coalition table without new optimisations (used for the convergence study).
"""
from __future__ import annotations
from itertools import combinations
from math import factorial
import numpy as np
from .model import AssignmentModel, GROUPS


class _Value:
    """Cached characteristic function c(S) = OPT(S) - OPT(empty); counts distinct solves."""

    def __init__(self, model: AssignmentModel, tie_break: str | None = None):
        """tie_break=None keeps the solver's choice of optimum for the penalty split (v0.3.0 behaviour);
        "min_unassigned" records the minimum number of unassigned visits over all tied optima, so the
        penalty/service split no longer depends on which optimum the solver returns."""
        if tie_break not in (None, "min_unassigned"):
            raise ValueError("tie_break must be None or 'min_unassigned'")
        self.tie_break = tie_break
        self.m, self.cache, self.unassigned, self.all_certified = model, {}, {}, True
        self.base = self._opt(frozenset())

    def _opt(self, S):
        if S not in self.cache:
            f, ok = self.m.solve(S)
            if f != f:  # NaN: the model has no feasible point for this coalition
                raise ValueError(f"coalition {sorted(S)} has no feasible solution; every coalition must be "
                                 "feasible for the Shapley attribution to be defined")
            self.cache[S] = f
            self.unassigned[S] = (self.m.unassigned_range(S, f)[0] if self.tie_break == "min_unassigned"
                                  else self.m.last.get("n_unassigned"))
            self.all_certified &= ok
        return self.cache[S]

    def __call__(self, S):
        return self._opt(frozenset(S)) - self.base

    def penalty_part(self, S):
        """M x (unassigned visits under S minus under the empty coalition)."""
        self._opt(frozenset(S))
        return self.m.penalty * (self.unassigned[frozenset(S)] - self.unassigned[frozenset()])

    @property
    def n_solves(self):
        return len(self.cache)

    def table(self, groups=GROUPS):
        """Coalition values as a dict keyed by a 6-bit mask (bit i = groups[i])."""
        out = {}
        for k in range(len(groups) + 1):
            for S in combinations(groups, k):
                out[sum(1 << groups.index(g) for g in S)] = self(S)
        return out


def shapley_from(fn, groups=GROUPS):
    n, phi = len(groups), {}
    for g in groups:
        rest = [x for x in groups if x != g]
        tot = 0.0
        for k in range(n):
            wgt = factorial(k) * factorial(n - k - 1) / factorial(n)
            for S in combinations(rest, k):
                tot += wgt * (fn(set(S) | {g}) - fn(set(S)))
        phi[g] = tot
    return phi


class ExactShapleyExplainer:
    def explain(self, v: _Value, groups=None):
        groups = v.m.groups if groups is None else groups
        return shapley_from(v, groups)


class MonteCarloShapleyExplainer:
    def __init__(self, n_perm: int, seed: int):
        self.n_perm, self.rng = n_perm, np.random.default_rng(seed)

    def explain(self, v: _Value, groups=None):
        groups = v.m.groups if groups is None else groups
        phi = dict.fromkeys(groups, 0.0)
        for _ in range(self.n_perm):
            S, prev = set(), 0.0
            for g in self.rng.permutation(list(groups)):
                S.add(str(g))
                cur = v(S)
                phi[str(g)] += (cur - prev) / self.n_perm
                prev = cur
        return phi


def mc_replay(table: dict, n_perm: int, rng: np.random.Generator, n_groups: int = len(GROUPS)):
    """Monte Carlo Shapley from a coalition table: returns (estimate array, distinct coalitions used)."""
    phi, seen = np.zeros(n_groups), {0}
    for _ in range(n_perm):
        mask, prev = 0, 0.0
        for g in rng.permutation(n_groups):
            mask |= 1 << int(g)
            seen.add(mask)
            cur = table[mask]
            phi[g] += (cur - prev) / n_perm
            prev = cur
    return phi, len(seen)


class LeaveOneOutExplainer:
    def explain(self, v: _Value, groups=None):
        groups = v.m.groups if groups is None else groups
        full = set(groups)
        return {g: v(full) - v(full - {g}) for g in groups}
