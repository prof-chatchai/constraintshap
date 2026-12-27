# Changelog
## 0.3.0 (2026-12-24, local only, not pushed)
- `AssignmentModel.add_group(name, A, lb, ub)` user-defined constraint groups
- pyproject.toml, Dockerfile, ci_repro.py, example_minimal.py, run_quality.py, CI workflow ci.yml
## 0.2.x (GitHub private repo, last push 2026-12-18)
- renamed hwx -> constraintshap; Strathclyde case study
## Unreleased candidate (this staging tree)
- src/ layout; scikit-learn/shap moved to optional extra `analysis`; scripts/reproduce|verify|build_artifacts; notebooks; evidence/
- experiments/make_figures.py: output path ../figures/ -> figures/ (repo layout; production unchanged)
- audit/certified_intervals/ (2026-12-26, owner-approved): exact scripts + 6 tests reproducing the certified attribution intervals (sharp interval-Shapley bound, monotone LP with rational dual certificates) from evidence/certified_bnb_dense10s0.json; notebooks/07_certified_intervals.ipynb; writes tables/macros_cert.tex + tables/tab_cert.tex (identical to SoftwareX_package_v2). Not part of the installed package.
- SHA256SUMS regenerated in the "<hash>  <path>" format read by scripts/verify.py (previous file used "*./path" and made verify.py fail; kept outside the tree as candidate_SHA256SUMS_pre_audit_20261226.txt).
- 10-round audit (2026-12-26): add_group rejects non-finite coefficients and NaN bounds; an infeasible coalition now raises ValueError instead of silently producing NaN attributions (and a TypeError in the penalty split); tests/test_robustness.py (8 tests; 5 failed before the fix, log kept).
- SPDX-License-Identifier headers on src/tests; LICENSES/MIT.txt; DATASETS.md lawful download steps (Strathclyde DOI, ODC-By, SHA-256 check).
## 0.3.1 (candidate, 2026-12-26, not released)
- 2026-12-27 repository layout for SoftwareX: LICENSE.txt added; README rewritten for the src/ layout; CI and Dockerfile call experiments/*.py; CI matrix Python 3.11-3.13; audit/certified_intervals/fig_cert_v2.py (paper Fig. 5) added to run_all.py; .zenodo.json version 0.3.1.
- Fail-closed input handling: `add_group` rejects non-finite coefficients and NaN bounds; an infeasible coalition raises ValueError (CG-C01).
- Optional deterministic tie-break for the penalty/service split: `_Value(model, tie_break="min_unassigned")` and `AssignmentModel.unassigned_range()`; default behaviour unchanged (CG-C02; exact counterexample in tests/test_tie_break.py).
- Separate, NOT applied: certified -> rechecked rename migration (patch in AUDIT_C_R11R13_20261226/patches/).
