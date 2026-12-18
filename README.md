# ConstraintShap: explainable optimisation and biostatistics workflow for health-workforce research

An object-oriented Python workflow that links a parameter registry (with provenance labels), a mixed-integer
assignment model solved by HiGHS (via SciPy), constraint-group Shapley attribution, and bootstrap / rank-agreement
statistics. It accompanies a manuscript in preparation.

> **All data in this repository are synthetic.** The instance generator is seeded and is *not* calibrated to any
> national statistics; the Delphi items are simulated Likert statistics. Nothing here supports a conclusion about real
> services, and no external dataset is redistributed.

## What it does
| Module | Role |
|---|---|
| `constraintshap/registry.py` | `Parameter`, `ParameterRegistry`, six provenance labels, `DelphiItem` -> `DelphiParameterMapper` |
| `constraintshap/instance.py` | seeded `InstanceGenerator`, three synthetic profiles |
| `constraintshap/model.py` | `AssignmentModel`: MILP with six switchable constraint groups, certificate flag |
| `constraintshap/explain.py` | exact Shapley, Monte Carlo Shapley, leave-one-out (Strategy pattern) |
| `constraintshap/sensitivity.py` | re-draw weights within their Delphi ranges and re-explain |
| `constraintshap/stats.py` | bootstrap CI, tie-corrected Kendall's W, Kendall's tau, Spearman with bootstrap CI |
| `constraintshap/pipeline.py` | `run_one`: generate -> solve -> explain -> record, with a timing-free output digest |

Delphi mapping: value = (median - 1) / 8, range = value +/- IQR / 16 clipped to [0, 1]; consensus when IQR <= 1.

## Install and test
```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m coverage run --source=constraintshap -m pytest -q tests && python -m coverage report
```

## Reproduce the reported results
```bash
python run_benchmark.py     # grid (360 runs), size sweep, Delphi-range sensitivity, reproducibility re-run
python analyze.py           # summaries, LaTeX tables, surrogate; writes results/summary.json
python case_study.py [DATA_DIR]   # case study on the public Strathclyde home-care record (Polnik 2018, ODC-By); files are not included, digests are checked
python analyze_case.py      # summary table and macros for the case study

Input files for the case study (Polnik 2018, DOI 10.15129/2d4885e1-bc24-414b-83ce-a846fb5c9689, ODC-By). Download them from the dataset page and place them in one folder; `case_study.py` stops if a digest differs.

| File | SHA-256 |
|---|---|
| carers.csv | `4659baba638115652615adf063434108051c53b1b1b73af030e9f75b42dd3614` |
| visits.csv | `f560dbde0f332b9d4f254cecda4456278bab32c6859403982532edfa5030825a` |
| distance.csv | `66aad7f3bde607db67aa4c2bfce93802a0537dbecf76a3fd8472b7326360e1fd` |
python make_figures.py      # vector PDFs in figures/
```
`results/` contains the outputs of the run reported in the manuscript (timings depend on the machine and on
concurrent load; all other columns are reproducible from the fixed seeds). The full benchmark takes roughly
20-40 minutes on 7 worker processes.

## Known limitations
- The model size is fixed in the main grid, so the number of Delphi-derived parameters affects registry/assembly
  cost, not solver cost. A separate size sweep covers three sizes only.
- Peak memory is measured with `tracemalloc` (Python allocations only, excluding HiGHS native memory).
- The gradient-boosting surrogate (pre-solve features only) does not predict total cost across seeds (negative
  cross-validated R^2); it is included to demonstrate the pipeline, not as a result.
- No usability study; "reproducible" here means bitwise-identical timing-free outputs for a fixed seed.

## Licence and citation
MIT (see `LICENSE`). Citation metadata is in `CITATION.cff`; a DOI will be added after archiving.
