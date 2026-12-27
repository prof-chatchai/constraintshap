# SPDX-License-Identifier: MIT
"""CG-C02: exact counterexample to uniqueness of the penalty/service split under tied optima, and the
deterministic tie-break (v0.3.1 candidate). The primary objective is never changed."""
import numpy as np
import pytest

from constraintshap.explain import _Value, shapley_from
from constraintshap.instance import InstanceGenerator
from constraintshap.model import AssignmentModel


def tied_model():
    m = AssignmentModel(InstanceGenerator("mixed", n_visits=8, n_staff=3).generate(0, 10))
    N = m.inst.n_staff
    # empty coalition: visits are independent, so make visit 0 cost exactly as much assigned (cheapest staff)
    # as unassigned -> two optimal solutions with different numbers of unassigned visits
    m.c[m.nx + 0] = m.c[0:N].min()
    return m


def test_tied_optimum_has_non_unique_unassigned_count():
    m = tied_model()
    f, ok = m.solve(frozenset())
    lo, hi = m.unassigned_range(frozenset(), f)
    assert ok and hi == lo + 1          # exact counterexample: the split is not unique


def test_tie_break_is_deterministic_and_minimal():
    m = tied_model()
    v = _Value(m, tie_break="min_unassigned")
    lo, _ = m.unassigned_range(frozenset(), m.solve(frozenset())[0])
    assert v.unassigned[frozenset()] == lo
    pen1 = shapley_from(v.penalty_part, m.groups)
    pen2 = shapley_from(_Value(tied_model(), tie_break="min_unassigned").penalty_part, m.groups)
    assert pen1 == pen2


def test_total_attribution_independent_of_tie_break():
    m1, m2 = tied_model(), tied_model()
    phi1 = shapley_from(_Value(m1), m1.groups)
    phi2 = shapley_from(_Value(m2, tie_break="min_unassigned"), m2.groups)
    assert phi1 == phi2                 # c(S) is unique; only the split can move


def test_unknown_tie_break_rejected():
    with pytest.raises(ValueError):
        _Value(tied_model(), tie_break="random")
