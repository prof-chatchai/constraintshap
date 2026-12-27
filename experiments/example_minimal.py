"""Minimal usage example (shown in condensed form as Fig. 3 of the SoftwareX paper)."""
from constraintshap.instance import InstanceGenerator
from constraintshap.model import GROUPS
from constraintshap.pipeline import explain_instance

inst = InstanceGenerator("mixed", n_visits=24, n_staff=6).generate(seed=0, n_params=100)
print(inst.provenance_summary())                 # provenance label of every input
rec, model = explain_instance(inst, seed=0, penalty=50.0)
print("all solves passed the check:", rec["certified"])
for g in GROUPS:                                  # total and penalty part per group
    print(f"{g:8s} phi={rec['phi_' + g]:9.3f}  penalty part={rec['pen_' + g]:9.3f}")
