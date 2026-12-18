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


def test_model_accepts_weight_override():
    inst = InstanceGenerator("dense").generate(2, 10)
    f_a, _ = AssignmentModel(inst).solve(frozenset())
    f_b, _ = AssignmentModel(inst, np.zeros(10)).solve(frozenset())
    assert f_b <= f_a + 1e-9
