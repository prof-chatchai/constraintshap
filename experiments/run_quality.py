"""Run the unit tests under coverage and write results/quality.json (numbers used in the manuscript)."""
import json, os, re, subprocess, sys

os.makedirs("results", exist_ok=True)
r = subprocess.run([sys.executable, "-m", "coverage", "run", "--source=constraintshap", "-m", "pytest", "-q", "tests"],
                   capture_output=True, text=True)
open("results/pytest.log", "w").write(r.stdout + r.stderr)
passed = int((re.search(r"(\d+) passed", r.stdout) or [0, 0])[1])
failed = int((re.search(r"(\d+) failed", r.stdout) or [0, 0])[1])
rep = subprocess.run([sys.executable, "-m", "coverage", "json", "-o", "results/coverage.json"], capture_output=True, text=True)
cov = json.load(open("results/coverage.json"))["totals"]["percent_covered"]
json.dump(dict(n_tests=passed + failed, n_passed=passed, n_failed=failed, coverage_pct=cov), open("results/quality.json", "w"), indent=1)
print(passed, failed, round(cov, 1))
sys.exit(1 if failed else 0)
