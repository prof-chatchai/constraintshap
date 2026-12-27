# SPDX-License-Identifier: MIT
"""Typed, provenance-labelled parameters and the Delphi-to-parameter mapper (RQ-C2)."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import numpy as np


class Provenance(str, Enum):
    MEASURED = "MEASURED"
    OFFICIAL_AGGREGATE = "OFFICIAL_AGGREGATE"
    BENCHMARK = "BENCHMARK"
    RULE = "RULE"
    EXPERT = "EXPERT"
    SYNTHETIC = "SYNTHETIC"


@dataclass(frozen=True)
class Parameter:
    name: str
    value: float
    lo: float
    hi: float
    provenance: Provenance
    source: str = ""

    def __post_init__(self):
        if not (self.lo <= self.value <= self.hi):
            raise ValueError(f"{self.name}: value {self.value} outside [{self.lo}, {self.hi}]")


@dataclass(frozen=True)
class DelphiItem:
    """One Delphi statement rated on a 1-9 scale: median, interquartile range, consensus flag."""
    item_id: str
    median: float
    iqr: float

    @property
    def consensus(self) -> bool:
        return self.iqr <= 1.0


class ParameterRegistry:
    """Registry keyed by name; refuses duplicates and exposes vectorised views."""

    def __init__(self):
        self._p: dict[str, Parameter] = {}

    def add(self, p: Parameter) -> None:
        if p.name in self._p:
            raise KeyError(f"duplicate parameter {p.name}")
        self._p[p.name] = p

    def __len__(self):
        return len(self._p)

    def values(self) -> np.ndarray:
        return np.fromiter((p.value for p in self._p.values()), float, len(self._p))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.fromiter((p.lo for p in self._p.values()), float, len(self._p))
        hi = np.fromiter((p.hi for p in self._p.values()), float, len(self._p))
        return lo, hi

    def provenance_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self._p.values():
            out[p.provenance.value] = out.get(p.provenance.value, 0) + 1
        return out


class DelphiParameterMapper:
    """Map items to parameters: value=(median-1)/8, range=value +/- IQR/16 clipped to [0,1]."""

    def __init__(self, provenance: Provenance = Provenance.EXPERT, source: str = ""):
        self.provenance, self.source = provenance, source

    def map(self, item: DelphiItem) -> Parameter:
        if not (1 <= item.median <= 9) or item.iqr < 0:
            raise ValueError(f"invalid Delphi item {item.item_id}")
        v = (item.median - 1.0) / 8.0
        h = item.iqr / 16.0
        return Parameter(item.item_id, v, max(0.0, v - h), min(1.0, v + h), self.provenance, self.source)

    def fill(self, registry: ParameterRegistry, items) -> ParameterRegistry:
        for it in items:
            registry.add(self.map(it))
        return registry
