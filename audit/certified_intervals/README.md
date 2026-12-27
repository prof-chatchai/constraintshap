# Certified attribution intervals (audit, not part of the installed library)

This folder reproduces the paragraph "Certified attribution intervals" and Table `tab:cert` of the SoftwareX manuscript (candidate v2) from the archived certificates.

```
python audit/certified_intervals/run_all.py      # about 20 s, no branch-and-bound run
```

## Input
`evidence/certified_bnb_dense10s0.json` holds the archived output of an exact branch-and-bound on one synthetic instance (dense profile, P = 10, seed 0), with at most 45 s per coalition:
- 7 coalitions proved optimal;
- 24 tolerance-bounded;
- 33 open, each with a certified gap.

It was produced by the separate audit script `AUDIT_C_R7/scripts/r7_bnb_cert.py`, which is not shipped here. The instance is generated, so no external data are involved.

## What each script shows
| Script | Result |
|---|---|
| `certlib.py` | Shared exact routines. Stored floats are read conservatively (lower bounds −1 ulp; incumbents exact or +1 ulp). |
| `r4_sharp_bound.py` | Error interval [−A, B]: the interval Shapley value (Alparslan Gök et al. 2010). Both ends attained; 4000 exact random checks. |
| `r5_discovery.py` | Monotone-constrained intervals: one LP per end, each certified by a rational dual. Certificate reuse across coalitions; refinement priority; supermodularity test. |
| `r6_verifier.py` | Throughput diagnosis from the archive and a root-node benchmark. It includes an exact dyadic-integer bound kernel checked against `fractions.Fraction`. |
| `r7_figures.py`, `r7_v2_tables.py` | The figure, and `tables/macros_cert.tex` + `tables/tab_cert.tex`. |
| `test_r4r8.py` | 6 deterministic and adversarial tests. |

## Scope and limits
- One instance.
- Sharpness of the monotone bound is open.
- The 33 open coalitions are limited by the weak root relaxation (about 20 % gap), not by the model.
- The certified intervals apply known results on interval and incomplete games (Černý & Grabisch 2024; Masuya 2023) to solver-certified gaps; no new theory is claimed.
