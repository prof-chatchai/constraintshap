"""End-to-end Pipeline: generate -> solve -> explain -> record (one call, one seed)."""
from __future__ import annotations
import hashlib, json, time, tracemalloc
import numpy as np
from .instance import InstanceGenerator
from .model import AssignmentModel, GROUPS
from .explain import _Value, ExactShapleyExplainer, MonteCarloShapleyExplainer, LeaveOneOutExplainer
from .stats import tau

N_PERM = 10


def run_one(profile: str, n_params: int, seed: int, n_visits: int = 24, n_staff: int = 6) -> dict:
    tracemalloc.start()
    t0 = time.perf_counter()
    inst = InstanceGenerator(profile, n_visits, n_staff).generate(seed, n_params)
    t_gen = time.perf_counter() - t0
    t0b = time.perf_counter()
    model = AssignmentModel(inst)
    t_build = time.perf_counter() - t0b
    t1 = time.perf_counter()
    v = _Value(model)
    exact = ExactShapleyExplainer().explain(v)
    t_exact = time.perf_counter() - t1
    total = v(set(GROUPS))
    n_exact = v.n_solves
    loo = LeaveOneOutExplainer().explain(v)
    mc_v = _Value(model)
    mc = MonteCarloShapleyExplainer(N_PERM, seed).explain(mc_v)
    t_explain = time.perf_counter() - t1  # exact + leave-one-out + Monte Carlo
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    e = np.array([exact[g] for g in GROUPS])
    m = np.array([mc[g] for g in GROUPS])
    l = np.array([loo[g] for g in GROUPS])
    denom = max(abs(total), 1e-9)
    out = dict(profile=profile, n_params=n_params, seed=seed, n_visits=n_visits, n_staff=n_staff, t_gen=t_gen, t_build=t_build, t_exact=t_exact, t_explain=t_explain,
               n_overlap=len(inst.overlap), mean_w=float(inst.registry.values().mean()),
               tightness=float(inst.dur.sum() / inst.cap.sum()), mean_travel=float(inst.travel.mean()),
               peak_mb=peak / 2**20, certified=bool(v.all_certified), total_cost=float(total),
               shap_eff_err=float(abs(e.sum() - total) / denom),
               mc_err=float(np.abs(m - e).sum() / denom), mc_solves=mc_v.n_solves, exact_solves=n_exact,
               tau_mc=tau(e, m), tau_loo=tau(e, l), **{f"phi_{g}": float(x) for g, x in zip(GROUPS, e)})
    return out


def digest(rec: dict) -> str:
    keep = {k: (round(x, 9) if isinstance(x, float) else x) for k, x in rec.items()
            if not k.startswith(("t_", "peak"))}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()
