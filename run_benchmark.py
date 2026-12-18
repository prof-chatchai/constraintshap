"""Benchmarks. Usage: python run_benchmark.py
 (1) scaling grid over P (RQ-C3)   (2) model-size sweep (V,N)   (3) Delphi-range sensitivity (RQ-C2)
 (4) bitwise-reproducibility re-run (RQ-C4)."""
import itertools, json, os
from multiprocessing import Pool
import pandas as pd
from constraintshap.pipeline import run_one, digest
from constraintshap.sensitivity import range_sensitivity

PARAMS, PROFILES, SEEDS = (10, 100, 1000, 4000), ("dense", "sparse", "mixed"), range(30)
SIZES = ((24, 6), (48, 12), (72, 18))


def _job(a):
    return run_one(*a)


def _sens(a):
    return range_sensitivity(*a)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    nproc = max(1, (os.cpu_count() or 2) - 1)
    grid = [(pf, p, s) for p, pf, s in itertools.product(PARAMS, PROFILES, SEEDS)]
    sizes = [("mixed", 1000, s, V, N) for (V, N), s in itertools.product(SIZES[1:], range(10))]
    sens = [(pf, p, s) for pf, p, s in itertools.product(PROFILES, (10, 4000), range(10))]
    with Pool(nproc) as pool:
        recs = pool.map(_job, grid, chunksize=4)
        pd.DataFrame(recs).to_csv("results/benchmark.csv", index=False)
        srecs = pool.map(_job, sizes, chunksize=1)
        pd.DataFrame(srecs + [r for r in recs if r["profile"] == "mixed" and r["n_params"] == 1000 and r["seed"] < 10]).to_csv("results/sizes.csv", index=False)
        pd.DataFrame(pool.map(_sens, sens, chunksize=1)).to_csv("results/sensitivity.csv", index=False)
        sub = grid[::10]
        again = pool.map(_job, sub, chunksize=2)
    first = {(r["profile"], r["n_params"], r["seed"]): digest(r) for r in recs}
    same = sum(first[(r["profile"], r["n_params"], r["seed"])] == digest(r) for r in again)
    json.dump({"n_rerun": len(sub), "identical": same}, open("results/repro.json", "w"))
    print("done", len(recs), len(srecs), same, len(sub))
