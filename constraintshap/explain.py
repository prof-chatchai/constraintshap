"""Explainers over constraint groups (Strategy): exact Shapley, Monte Carlo Shapley, leave-one-out."""
from __future__ import annotations
from itertools import combinations
from math import factorial
import numpy as np
from .model import AssignmentModel, GROUPS


class _Value:
    """Cached characteristic function c(S) = OPT(S) - OPT(empty); counts distinct solves."""

    def __init__(self, model: AssignmentModel):
        self.m, self.cache, self.all_certified = model, {}, True
        self.base = self._opt(frozenset())

    def _opt(self, S):
        if S not in self.cache:
            f, ok = self.m.solve(S)
            self.cache[S] = f
            self.all_certified &= ok
        return self.cache[S]

    def __call__(self, S):
        return self._opt(frozenset(S)) - self.base

    @property
    def n_solves(self):
        return len(self.cache)


class ExactShapleyExplainer:
    def explain(self, v: _Value, groups=GROUPS):
        n, phi = len(groups), {}
        for g in groups:
            rest = [x for x in groups if x != g]
            tot = 0.0
            for k in range(n):
                wgt = factorial(k) * factorial(n - k - 1) / factorial(n)
                for S in combinations(rest, k):
                    tot += wgt * (v(set(S) | {g}) - v(S))
            phi[g] = tot
        return phi


class MonteCarloShapleyExplainer:
    def __init__(self, n_perm: int, seed: int):
        self.n_perm, self.rng = n_perm, np.random.default_rng(seed)

    def explain(self, v: _Value, groups=GROUPS):
        phi = dict.fromkeys(groups, 0.0)
        for _ in range(self.n_perm):
            S, prev = set(), 0.0
            for g in self.rng.permutation(list(groups)):
                S.add(str(g))
                cur = v(S)
                phi[str(g)] += (cur - prev) / self.n_perm
                prev = cur
        return phi


class LeaveOneOutExplainer:
    def explain(self, v: _Value, groups=GROUPS):
        full = set(groups)
        return {g: v(full) - v(full - {g}) for g in groups}
