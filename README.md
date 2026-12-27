# constraintshap 0.3.1

Provenance-labelled, re-checked constraint attribution for health-workforce assignment models.

## What it does
- Labels every model input with a provenance class (MEASURED, OFFICIAL_AGGREGATE, BENCHMARK, RULE, EXPERT, SYNTHETIC).
- Maps Delphi items (median, IQR) to bounded weights.
- Solves a mixed-integer assignment model with HiGHS (via SciPy) and re-checks every solution outside the solver. The re-check confirms feasibility and the objective value. It is not a proof of optimality. The record key `certified` keeps its name for compatibility and means "passed the re-check".
- Attributes the optimal cost to six constraint groups (exact or Monte Carlo Shapley, and leave-one-out), split into a penalty part and a service part.

## Repository layout
| Folder | Content |
|---|---|
| `src/constraintshap/` | the library |
| `tests/` | unit tests (`python -m pytest -q`) |
| `experiments/` | scripts that produce every benchmark and case-study table and figure |
| `results/` | stored outputs of the paper runs (benchmark, reproducibility digests, environment) |
| `figures/`, `tables/` | figures and generated LaTeX tables used by the paper |
| `audit/certified_intervals/` | separate audit (not part of the library): certified attribution intervals for one instance |
| `evidence/` | stored branch-and-bound results and reference JSON used by the audit |
| `notebooks/` | walk-through notebooks |
| `data/metadata/DATASETS.md` | data sources and download steps (Strathclyde record not redistributed) |
| `scripts/` | `verify.py` (checks `SHA256SUMS`), `reproduce.py`, `build_artifacts.py` |
| `docs/` | standards self-assessment |

## Install
    python -m venv .venv
    .venv\Scripts\activate        # Windows; source .venv/bin/activate on Linux/macOS
    pip install -e ".[test]"       # add [analysis] to run experiments/analyze.py

Python >= 3.11. The paper results were produced with Python 3.15.2 on Windows 11 (`results/environment.json`). Version 0.3.1 tests also ran with Python 3.11.15 on Windows 11, and version 0.3.0 with Python 3.13.18 in a Linux container.

## Minimal example
    python experiments/example_minimal.py

The example generates one seeded instance, prints the provenance label of every input, solves and re-checks all 64 constraint-group coalitions, and prints each group's Shapley attribution with its penalty part.

## User-defined constraint groups
    m = AssignmentModel(inst)
    m.add_group("MAX3", A, lb, ub)   # lb <= A x <= ub over (x_vn, u_v); x_vn = column v*n_staff+n
    phi = ExactShapleyExplainer().explain(_Value(m))   # MAX3 is now a player

The slack variables `u_v` keep every coalition of the six built-in groups feasible. A user-defined group can make a coalition infeasible. Version 0.3.1 then raises `ValueError` and does not return NaN.

## Changes in 0.3.1
- `add_group` rejects non-finite coefficients and NaN bounds.
- A coalition with no feasible solution raises `ValueError` and does not return NaN.
- Optional `_Value(model, tie_break="min_unassigned")` records the smallest number of unassigned visits among equally cheap solutions (`AssignmentModel.unassigned_range`).

## Reproduce the paper
    python experiments/run_quality.py                      # tests + coverage
    python experiments/run_benchmark.py                    # synthetic grid, size sweep, sensitivity
    python experiments/case_study.py <path-to-Strathclyde-data> results
    python experiments/analyze.py; python experiments/analyze_case.py; python experiments/make_figures.py
    python experiments/ci_repro.py                         # 6-configuration digest and Shapley check
    python audit/certified_intervals/run_all.py            # separate certified-interval audit

Run the commands from the repository root. The paper tables and figures were produced with 0.2.0. Versions 0.3.0 and 0.3.1 reproduce the 6-configuration subset identically. The full 360-configuration grid was re-run with 0.2.0 only.

The Strathclyde home-care record (Polnik 2018, ODC-By) is not redistributed. The scripts check its SHA-256 digests.

## CI and container
- `.github/workflows/ci.yml`: tests and the example on Ubuntu and Windows with Python 3.11–3.13, plus `experiments/ci_repro.py` on Ubuntu.
- `Dockerfile`: `docker build -t constraintshap .` then `docker run --rm constraintshap`.

## Limits
- The built-in groups (CAP, SKILL, BAL, OVERLAP, CONT, HEAVY) are defined in `src/constraintshap/model.py`. User groups must be linear rows over the existing variables. Another model needs a new class with the same `solve(active)` and `check(x, active)` methods.
- The explainers share an `explain` method but no abstract base class. `pipeline` is a module of functions.

## Licence
MIT, see LICENSE.txt.

## Support
pichitpong.soo@mahidol.ac.th
