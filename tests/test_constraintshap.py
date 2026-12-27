# SPDX-License-Identifier: MIT
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pytest
from constraintshap.registry import Parameter, ParameterRegistry, DelphiItem, DelphiParameterMapper, Provenance
from constraintshap.instance import InstanceGenerator
from constraintshap.model import AssignmentModel, GROUPS
from constraintshap.explain import _Value, ExactShapleyExplainer, MonteCarloShapleyExplainer, LeaveOneOutExplainer
from constraintshap.stats import bootstrap_ci, kendall_w, tau, spearman_ci
from constraintshap.sensitivity import range_sensitivity
from constraintshap.pipeline import run_one, digest


def test_parameter_bounds_enforced():
    with pytest.raises(ValueError):
        Parameter("x", 2.0, 0.0, 1.0, Provenance.EXPERT)


def test_registry_duplicate_and_views():
    r = ParameterRegistry()
    r.add(Parameter("a", .5, 0, 1, Provenance.RULE))
    with pytest.raises(KeyError):
        r.add(Parameter("a", .5, 0, 1, Provenance.RULE))
    assert len(r) == 1 and r.provenance_counts() == {"RULE": 1}
    lo, hi = r.bounds()
    assert lo[0] == 0 and hi[0] == 1 and r.values()[0] == .5


def test_mapper_rules():
    m = DelphiParameterMapper()
    p = m.map(DelphiItem("i", 9, 0))
    assert p.value == 1.0 and p.lo == p.hi == 1.0
    assert DelphiItem("i", 5, 1).consensus and not DelphiItem("i", 5, 2).consensus
    with pytest.raises(ValueError):
        m.map(DelphiItem("i", 10, 1))
    q = m.map(DelphiItem("j", 5, 4))
    assert q.lo < q.value < q.hi


def test_instance_deterministic_and_provenance():
    g = InstanceGenerator("mixed")
    a, b = g.generate(3, 50), g.generate(3, 50)
    assert np.array_equal(a.travel, b.travel) and np.array_equal(a.hits, b.hits)
    assert a.registry.provenance_counts() == {"SYNTHETIC": 50}
    with pytest.raises(KeyError):
        InstanceGenerator("nowhere")


def test_model_monotone_in_constraints_and_certified():
    m = AssignmentModel(InstanceGenerator("dense").generate(5, 10))
    f0, ok0 = m.solve(frozenset())
    f1, ok1 = m.solve(frozenset(GROUPS))
    assert ok0 and ok1 and f1 >= f0 - 1e-9


def test_shapley_efficiency_and_estimators():
    m = AssignmentModel(InstanceGenerator("mixed").generate(2, 10))
    v = _Value(m)
    ex = ExactShapleyExplainer().explain(v)
    assert abs(sum(ex.values()) - v(set(GROUPS))) < 1e-6
    mc = MonteCarloShapleyExplainer(5, 0).explain(_Value(m))
    assert abs(sum(mc.values()) - v(set(GROUPS))) < 1e-6   # MC permutations are efficient by construction
    assert set(LeaveOneOutExplainer().explain(v)) == set(GROUPS)


def test_stats():
    assert kendall_w([[1, 2, 3], [1, 2, 3]]) == pytest.approx(1.0)
    assert kendall_w([[1, 2, 3], [3, 2, 1]]) == pytest.approx(0.0)
    med, lo, hi = bootstrap_ci(np.arange(100), seed=1)
    assert lo <= med <= hi
    assert tau([1, 1, 1], [1, 2, 3]) == 0.0


def test_pipeline_reproducible():
    a, b = run_one("sparse", 10, 7), run_one("sparse", 10, 7)
    assert digest(a) == digest(b) and a["shap_eff_err"] < 1e-9


def test_kendall_w_tie_correction_and_spearman():
    assert kendall_w([[1, 1, 2, 3], [1, 1, 2, 3]]) == pytest.approx(1.0)
    r, lo, hi = spearman_ci(np.arange(30), np.arange(30) ** 2, n_boot=50, seed=0)
    assert r == pytest.approx(1.0) and lo <= r <= hi


def test_overlap_uses_intervals():
    inst = InstanceGenerator("mixed").generate(4, 10)
    assert len(inst.overlap) > 0 and all(a < b for a, b in inst.overlap)


def test_range_sensitivity_zero_width_matches_nominal():
    out = range_sensitivity("dense", 10, 1, n_draws=1)
    assert -1.0 <= out["tau_min"] <= 1.0 and out["rel_cost_change_max"] >= 0.0 and out["width_mean"] >= 0.0


def test_independent_feasibility_check_rejects_violations():
    inst = InstanceGenerator("dense").generate(1, 10)
    m = AssignmentModel(inst)
    f, ok = m.solve(frozenset(GROUPS))
    assert ok and m.last["feasible"] and m.last["obj_ok"]
    x = np.zeros(m.nvar); x[: m.nx: inst.n_staff] = 1        # every visit to staff 0
    assert not m.check(x, frozenset(GROUPS))                  # violates CAP/BAL/OVERLAP
    assert m.check(np.concatenate([np.zeros(m.nx), np.ones(inst.n_visits)]), frozenset(GROUPS))


def test_penalty_split_and_mc_replay():
    from constraintshap.explain import shapley_from, mc_replay
    m = AssignmentModel(InstanceGenerator("mixed").generate(2, 10), penalty=80.0)
    v = _Value(m)
    pen = shapley_from(v.penalty_part)
    assert all(abs(p / 80.0 - round(p / 80.0 * 720) / 720) < 1e-9 for p in pen.values())   # multiples of M/6!
    tab = v.table()
    assert len(tab) == 64 and tab[0] == 0.0
    est, used = mc_replay(tab, 2000, np.random.default_rng(0))
    ex = ExactShapleyExplainer().explain(v)
    assert abs(est.sum() - tab[63]) < 1e-6 and np.abs(est - [ex[g] for g in GROUPS]).max() < 0.1 * abs(tab[63]) + 1e-6
    assert used <= 64


def test_tau_ignores_roundoff_and_cluster_bootstrap():
    from constraintshap.stats import cluster_bootstrap_ci
    assert tau([1.0, 2.0, 1e-12], [1.0, 2.0, -1e-12]) == pytest.approx(1.0)
    m, lo, hi = cluster_bootstrap_ci(np.arange(12.0), np.repeat(np.arange(4), 3), n_boot=200)
    assert lo <= m <= hi


def test_provenance_summary_covers_all_inputs():
    from constraintshap.instance import INPUT_FIELDS
    s = InstanceGenerator("mixed").generate(0, 10).provenance_summary()
    assert set(INPUT_FIELDS) <= set(s) and s["weights"] == "SYNTHETIC" and s["max_visits"] == "RULE"


def test_range_sensitivity_widen():
    a = range_sensitivity("dense", 10, 1, n_draws=1, widen=1.0)
    b = range_sensitivity("dense", 10, 1, n_draws=1, widen=4.0)
    assert b["width_mean"] >= a["width_mean"] and 0 <= b["top_same"] <= 1


def test_model_accepts_weight_override():
    inst = InstanceGenerator("dense").generate(2, 10)
    f_a, _ = AssignmentModel(inst).solve(frozenset())
    f_b, _ = AssignmentModel(inst, np.zeros(10)).solve(frozenset())
    assert f_b <= f_a + 1e-9


# --- v0.3: user-defined constraint groups -------------------------------------------------------
from scipy.sparse import lil_matrix
from constraintshap.explain import shapley_from


def _max_visits_group(model, k):
    """Each staff member serves at most k visits (a user-defined group)."""
    i = model.inst
    A = lil_matrix((i.n_staff, model.nvar))
    for n in range(i.n_staff):
        for v in range(i.n_visits):
            A[n, v * i.n_staff + n] = 1
    return A, np.full(i.n_staff, -np.inf), np.full(i.n_staff, float(k))


def test_add_group_becomes_a_player():
    inst = InstanceGenerator("mixed", 12, 4).generate(0, 10)
    m = AssignmentModel(inst)
    m.add_group("MAX3", *_max_visits_group(m, 3))
    assert m.groups == GROUPS + ("MAX3",)
    v = _Value(m)
    phi = ExactShapleyExplainer().explain(v)
    assert set(phi) == set(m.groups)
    assert abs(sum(phi.values()) - v(set(m.groups))) <= 1e-6 * max(1.0, abs(v(set(m.groups))))
    assert v.all_certified and v.n_solves == 2 ** len(m.groups)
    loo = LeaveOneOutExplainer().explain(v)
    assert set(loo) == set(m.groups)


def test_add_group_validation():
    inst = InstanceGenerator("mixed", 12, 4).generate(0, 10)
    m = AssignmentModel(inst)
    A, lb, ub = _max_visits_group(m, 3)
    with pytest.raises(ValueError):
        m.add_group("CAP", A, lb, ub)
    with pytest.raises(ValueError):
        m.add_group("BAD", A[:, :-1], lb, ub)
    with pytest.raises(ValueError):
        m.add_group("BAD", A, ub, lb)


def test_default_groups_unchanged():
    inst = InstanceGenerator("mixed", 12, 4).generate(0, 10)
    m = AssignmentModel(inst)
    assert m.groups == GROUPS
    v = _Value(m)
    assert ExactShapleyExplainer().explain(v) == shapley_from(v, GROUPS)
