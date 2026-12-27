"""Cross-platform reproducibility check used by CI.

Re-runs a small fixed subset of the benchmark grid and compares
  (a) the SHA-256 digest of every timing-free output with results/reference_digests.json, and
  (b) the exact Shapley values with the rows of results/benchmark.csv produced by the full run.
Usage: python ci_repro.py            # compare (exit 1 on any mismatch)
       python ci_repro.py --write    # (re)write results/reference_digests.json on this machine
"""
import csv, json, platform, sys
from constraintshap.model import GROUPS
from constraintshap.pipeline import run_one, digest

SUBSET = [(p, 10, s) for p in ("dense", "sparse", "mixed") for s in (0, 1)]
REF = "results/reference_digests.json"
TOL = 1e-6


def main():
    recs = {f"{p}|{n}|{s}": run_one(p, n, s) for p, n, s in SUBSET}
    digs = {k: digest(r) for k, r in recs.items()}
    if "--write" in sys.argv:
        json.dump({"platform": platform.platform(), "python": platform.python_version(), "digests": digs},
                  open(REF, "w"), indent=1)
        print(f"wrote {len(digs)} digests to {REF}")
    bench = {f"{r['profile']}|{r['n_params']}|{r['seed']}": r for r in csv.DictReader(open("results/benchmark.csv"))}
    ref = json.load(open(REF))["digests"]
    bad = 0
    for k, r in recs.items():
        same_digest = digs[k] == ref.get(k)
        dphi = max(abs(r[f"phi_{g}"] - float(bench[k][f"phi_{g}"])) for g in GROUPS)
        ok_phi = dphi <= TOL
        bad += (not same_digest) + (not ok_phi)
        print(f"{k:14s} digest={'OK' if same_digest else 'DIFF'}  max|dphi| vs benchmark.csv={dphi:.2e} "
              f"{'OK' if ok_phi else 'DIFF'}  certified={r['certified']}")
    print(f"platform={platform.platform()} python={platform.python_version()} mismatches={bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
