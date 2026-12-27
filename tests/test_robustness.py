# SPDX-License-Identifier: MIT
"""Robustness tests added in the 10-round audit (2026-12-26): malformed add_group input, infeasible coalitions,
dense/sparse equivalence, null group, monotonicity under a random user group."""
from itertools import combinations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from constraintshap.explain import _Value, shapley_from
from constraintshap.instance import InstanceGenerator
from constraintshap.model import AssignmentModel


def small(seed=0):
    return AssignmentModel(InstanceGenerator("mixed", n_visits=8, n_staff=3).generate(seed, 10))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_add_group_rejects_non_finite_coefficients(bad):
    m = small()
    A = np.zeros((1, m.nvar))
    A[0, 0] = bad
    with pytest.raises(ValueError):
        m.add_group("X", A, [-np.inf], [1.0])


def test_add_group_rejects_nan_bounds():
    m = small()
    with pytest.raises(ValueError):
        m.add_group("X", np.zeros((1, m.nvar)), [np.nan], [1.0])
    with pytest.raises(ValueError):
        m.add_group("Y", np.zeros((1, m.nvar)), [0.0], [np.nan])


def test_infeasible_coalition_raises_clear_error():
    m = small()
    m.add_group("BAD", np.eye(m.nvar), np.full(m.nvar, -np.inf), np.zeros(m.nvar))
    v = _Value(m)
    with pytest.raises(ValueError, match="no feasible solution"):
        v({"BAD"})


def test_dense_and_sparse_group_give_same_attribution():
    rng = np.random.default_rng(1)
    A = np.zeros((2, small().nvar))
    A[:, : small().nx] = rng.integers(0, 3, size=(2, small().nx))
    phis = []
    for mat in (A, csr_matrix(A)):
        m = small()
        m.add_group("RND", mat, [-np.inf, -np.inf], [4.0, 5.0])
        phis.append(shapley_from(_Value(m), m.groups))
    assert phis[0] == phis[1]


def test_null_group_gets_zero():
    m = small(1)
    m.add_group("NULL", np.zeros((1, m.nvar)), [-np.inf], [1.0])
    v = _Value(m)
    assert shapley_from(v, m.groups)["NULL"] == 0.0
    assert shapley_from(v.penalty_part, m.groups)["NULL"] == 0.0


def test_monotone_under_random_user_group():
    rng = np.random.default_rng(2)
    m = small(2)
    A = np.zeros((3, m.nvar))
    A[:, : m.nx] = rng.integers(0, 3, size=(3, m.nx))
    m.add_group("RND", A, np.full(3, -np.inf), [3.0, 4.0, 5.0])
    v = _Value(m)
    for k in range(len(m.groups) + 1):
        for S in combinations(m.groups, k):
            for j in set(m.groups) - set(S):
                assert v(set(S)) <= v(set(S) | {j}) + 1e-6
