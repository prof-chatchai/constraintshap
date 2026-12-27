# SPDX-License-Identifier: MIT
"""Range propagation (RQ-C2): re-draw Delphi-derived weights inside their registry ranges and re-explain.

v0.2: `widen` multiplies each half-width around the nominal value (clipped to [0, 1]) so that the
analysis can be repeated with ranges wider than the synthetic Delphi items give.
"""
from __future__ import annotations
import numpy as np
from .instance import InstanceGenerator
from .model import AssignmentModel, GROUPS
from .explain import _Value, ExactShapleyExplainer
from .stats import tau


def range_sensitivity(profile: str, n_params: int, seed: int, n_draws: int = 5, widen: float = 1.0) -> dict:
    inst = InstanceGenerator(profile).generate(seed, n_params)
    lo, hi = inst.registry.bounds()
    w0 = inst.registry.values()
    lo, hi = np.clip(w0 - widen * (w0 - lo), 0, 1), np.clip(w0 + widen * (hi - w0), 0, 1)
    rng = np.random.default_rng(10_000 + seed)

    def attribute(w):
        v = _Value(AssignmentModel(inst, w))
        phi = ExactShapleyExplainer().explain(v)
        return np.array([phi[g] for g in GROUPS]), float(v(set(GROUPS)))

    nominal, c0 = attribute(None)
    taus, rel, top = [], [], []
    for _ in range(n_draws):
        phi, c = attribute(rng.uniform(lo, hi))
        taus.append(tau(nominal, phi))
        rel.append(abs(c - c0) / max(abs(c0), 1e-9))
        top.append(int(np.argmax(phi) == np.argmax(nominal)))
    return dict(profile=profile, n_params=n_params, seed=seed, widen=widen, tau_min=float(min(taus)), tau_mean=float(np.mean(taus)),
                top_same=float(np.mean(top)), rel_cost_change_max=float(max(rel)), width_mean=float(np.mean(hi - lo)))
