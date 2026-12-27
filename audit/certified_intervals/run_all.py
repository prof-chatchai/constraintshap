"""Reproduce the certified-attribution-interval audit from the archived certificates (about 20 s; no B&B run).

Usage (from the repository root):  python audit/certified_intervals/run_all.py
Writes audit/certified_intervals/out/*.json, the figure, and regenerates tables/macros_cert.tex + tables/tab_cert.tex.
Exit code is non-zero if any step or test fails.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EV = os.path.join(ROOT, "evidence")
OUT = os.path.join(HERE, "out")
BNB = os.path.join(EV, "certified_bnb_dense10s0.json")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)

steps = [
    ["test_r4r8.py"],
    ["r4_sharp_bound.py", BNB, os.path.join(EV, "r3_sharp_bound_reference.json"), os.path.join(OUT, "r4_sharp_bound.json")],
    ["r5_discovery.py", BNB, os.path.join(OUT, "r5_discovery.json")],
    ["r6_verifier.py", BNB, os.path.join(ROOT, "src"), os.path.join(OUT, "r6_verifier.json")],
    ["r7_figures.py", BNB, os.path.join(OUT, "r5_discovery.json"), os.path.join(OUT, "fig_certified_intervals")],
    ["fig_cert_v2.py", ".", BNB, "45", os.path.join(OUT, "fig_cert")],  # Fig. 5 of the SoftwareX paper
    ["r7_v2_tables.py", BNB, os.path.join(OUT, "r4_sharp_bound.json"), os.path.join(OUT, "r5_discovery.json"),
     os.path.join(ROOT, "tables")],
]
for s in steps:
    r = subprocess.run([sys.executable, *s], cwd=HERE, capture_output=True, text=True)
    print(f"[{'OK' if r.returncode == 0 else 'FAIL'}] {s[0]}")
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        sys.exit(1)
print("all steps passed")
