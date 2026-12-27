"""Tests + digest check + SHA256SUMS check. Exit code 0 only if all pass."""
import os, sys, subprocess, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
def call(script, *a):
    print(">>", script, *a, flush=True)
    return subprocess.run([sys.executable, str(ROOT / "experiments" / script), *a], cwd=ROOT, env=ENV).returncode
import hashlib
if __name__ == "__main__":
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")], cwd=ROOT, env=ENV).returncode
    rc = rc or call("ci_repro.py")
    bad = []
    for ln in open(ROOT / "SHA256SUMS", encoding="utf8"):
        h, p = ln.rstrip("\n").split("  ", 1)
        if p.startswith(("results/", "src/")) and hashlib.sha256(open(ROOT / p, "rb").read()).hexdigest() != h: bad.append(p)
    print("SHA256SUMS src/results mismatches:", bad); sys.exit(rc or bool(bad))
