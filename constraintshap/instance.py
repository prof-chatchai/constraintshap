"""Seeded synthetic instance generation (all outputs labelled SYNTHETIC)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .registry import DelphiItem, DelphiParameterMapper, ParameterRegistry, Provenance

# Synthetic calibration profiles; they are NOT fitted to any national statistics.
PROFILES = {
    "dense": dict(travel=1.0, cap=1.15),
    "sparse": dict(travel=3.0, cap=1.00),
    "mixed": dict(travel=2.0, cap=1.08),
}


@dataclass
class Instance:
    profile: str
    seed: int
    n_visits: int
    n_staff: int
    dur: np.ndarray          # visit duration (h)
    req: np.ndarray          # required skill level
    skill: np.ndarray        # staff skill level
    cap: np.ndarray          # staff capacity (h)
    max_visits: np.ndarray   # staff balance limit
    travel: np.ndarray       # n_visits x n_staff
    overlap: list            # pairs of overlapping visits
    heavy: np.ndarray        # bool per visit
    hits: np.ndarray         # n_visits x n_staff x k criterion indices
    registry: ParameterRegistry


class InstanceGenerator:
    def __init__(self, profile: str, n_visits: int = 24, n_staff: int = 6, k_hits: int = 3):
        if profile not in PROFILES:
            raise KeyError(profile)
        self.profile, self.V, self.N, self.k = profile, n_visits, n_staff, k_hits

    def delphi_items(self, rng: np.random.Generator, n_params: int):
        med = np.clip(np.round(rng.normal(6.5, 1.5, n_params) * 2) / 2, 1, 9)
        iqr = np.clip(np.round(rng.gamma(2.0, 0.6, n_params) * 2) / 2, 0, 4)
        return [DelphiItem(f"D{i:04d}", float(m), float(q)) for i, (m, q) in enumerate(zip(med, iqr))]

    def generate(self, seed: int, n_params: int) -> Instance:
        cfg, rng = PROFILES[self.profile], np.random.default_rng(seed)
        V, N = self.V, self.N
        dur = rng.choice([0.5, 1.0, 1.5, 2.0], size=V, p=[.3, .4, .2, .1])
        req = rng.choice([1, 2, 3], size=V, p=[.5, .3, .2])
        skill = np.sort(rng.choice([1, 2, 3], size=N, p=[.3, .4, .3]))
        skill[-1] = 3
        cap = np.full(N, cfg["cap"] * dur.sum() / N)
        max_visits = np.full(N, int(np.ceil(1.15 * V / N)))
        travel = cfg["travel"] * rng.uniform(0.2, 1.0, (V, N))
        starts = rng.uniform(0, 10, V)
        overlap = [(i, j) for i in range(V) for j in range(i + 1, V)
                   if starts[i] < starts[j] + dur[j] and starts[j] < starts[i] + dur[i]]  # half-open intervals [s, s+d)
        heavy = dur >= 1.5
        hits = rng.integers(0, n_params, size=(V, N, self.k))
        reg = DelphiParameterMapper(Provenance.SYNTHETIC, "synthetic Likert items, seeded").fill(
            ParameterRegistry(), self.delphi_items(rng, n_params))
        return Instance(self.profile, seed, V, N, dur, req, skill, cap, max_visits, travel, overlap, heavy, hits, reg)
