"""One command. --demo (default): minimal example + 6-config digest check (~2 min). --full: whole benchmark (needs resource approval)."""
import os, sys, subprocess, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
def call(script, *a):
    print(">>", script, *a, flush=True)
    return subprocess.run([sys.executable, str(ROOT / "experiments" / script), *a], cwd=ROOT, env=ENV).returncode
if __name__ == "__main__":
    if "--full" in sys.argv:
        sys.exit(call("run_benchmark.py") or call("analyze.py") or call("make_figures.py"))
    sys.exit(call("example_minimal.py") or call("ci_repro.py"))
