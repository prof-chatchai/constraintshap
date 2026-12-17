"""Range propagation (RQ-C2): re-draw Delphi-derived weights inside their registry ranges and re-explain."""
from __future__ import annotations
import numpy as np
from .instance import InstanceGenerator
from .model import AssignmentModel, GROUPS
from .explain import _Value, ExactShapleyExplainer
from .stats import tau


def range_sensitivity(profile: str, n_params: int, seed: int, n_draws: int = 5) -> dict:
    inst = InstanceGenerator(profile).generate(seed, n_params)
    lo, hi = inst.registry.bounds()
    rng = np.random.default_rng(10_000 + seed)

    def attribute(w):
        v = _Value(AssignmentModel(inst, w))
        phi = ExactShapleyExplainer().explain(v)
        return np.array([phi[g] for g in GROUPS]), float(v(set(GROUPS)))

    nominal, c0 = attribute(None)
    taus, rel = [], []
    for _ in range(n_draws):
        phi, c = attribute(rng.uniform(lo, hi))
        taus.append(tau(nominal, phi))
        rel.append(abs(c - c0) / max(abs(c0), 1e-9))
    return dict(profile=profile, n_params=n_params, seed=seed, tau_min=float(min(taus)), tau_mean=float(np.mean(taus)),
                rel_cost_change_max=float(max(rel)), width_mean=float(np.mean(hi - lo)))
