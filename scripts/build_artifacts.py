"""Figures and LaTeX tables from results/ (no solving)."""
import os, sys, subprocess, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
def call(script, *a):
    print(">>", script, *a, flush=True)
    return subprocess.run([sys.executable, str(ROOT / "experiments" / script), *a], cwd=ROOT, env=ENV).returncode
if __name__ == "__main__":
    sys.exit(call("make_figures.py"))
