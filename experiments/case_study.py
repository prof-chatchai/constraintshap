"""Case study: constraintshap on instances built from the Strathclyde home-care record (Polnik 2018, ODC-By).
Measured: visit start times and durations, client pairs, carer shift hours, client-to-client travel times.
Synthetic: skills, required skills, carer base locations, Delphi items. Rule: balance and heavy-visit limits.
Usage: python case_study.py [DATA_DIR] [OUT_DIR]
Outputs: case_study.csv (M=50), case_study_uniform.csv (all carers fully skilled), case_penalty.csv (M sweep),
         case_provenance.json (provenance label of every model input)."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from constraintshap.instance import Instance
from constraintshap.registry import DelphiItem, DelphiParameterMapper, ParameterRegistry, Provenance
from constraintshap.model import GROUPS
from constraintshap.pipeline import explain_instance

DATA = sys.argv[1] if len(sys.argv) > 1 else "D:/AVS/Research/Collab/OptiCare"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
HASH = {"carers.csv": "4659baba638115652615adf063434108051c53b1b1b73af030e9f75b42dd3614",
        "visits.csv": "f560dbde0f332b9d4f254cecda4456278bab32c6859403982532edfa5030825a",
        "distance.csv": "66aad7f3bde607db67aa4c2bfce93802a0537dbecf76a3fd8472b7326360e1fd"}
WINDOW = (7, 14)                      # hours of day
DAYS = ["2017-10-%02d" % d for d in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13)]
V, N, P = 24, 6, 100
PENALTIES = (25.0, 100.0, 200.0)      # M = 50 is the main analysis
M = Provenance.MEASURED.value; S = Provenance.SYNTHETIC.value; R = Provenance.RULE.value
INPUTS = dict(dur=M, overlap=M, pairs=M, cap=M, travel=M + "+" + S,   # travel: measured times from a synthetic base
              req=S, skill=S, hits=S, max_visits=R, heavy=R)


def build(day, seed, vis, car, dist, uniform=False):
    rng = np.random.default_rng(seed)
    t = pd.to_datetime(vis.Date + " " + vis.Time)
    h0 = pd.Timestamp(day) + pd.Timedelta(hours=WINDOW[0]); h1 = pd.Timestamp(day) + pd.Timedelta(hours=WINDOW[1])
    w = vis[(t >= h0) & (t < h1) & (vis.CarerCount == 1) & vis.UserId.isin(dist.index)].copy()
    w["start"] = (pd.to_datetime(w.Date + " " + w.Time) - h0).dt.total_seconds() / 3600
    w = w.sort_values("start")
    by = [g for _, g in w.groupby("UserId") if len(g) >= 2]
    order = rng.permutation(len(by))[: V // 2]
    sel = pd.concat([by[i].iloc[:2] for i in order])          # rows 2p, 2p+1 are one client's two visits
    cs = car[car.Date == day].copy()
    cs["a"] = pd.to_datetime(cs.Begin).clip(lower=h0); cs["b"] = pd.to_datetime(cs.End).clip(upper=h1)
    cs["hrs"] = ((cs.b - cs.a).dt.total_seconds() / 3600).clip(lower=0)
    cs = cs[cs.hrs > 0]
    cs = cs.iloc[rng.permutation(len(cs))[:N]]
    users = sel.UserId.to_numpy()
    bases = rng.choice(dist.index.to_numpy(), N)             # SYNTHETIC carer base locations
    travel = dist.loc[bases, users].to_numpy().T / 3600.0    # MEASURED times (s -> h), V x N
    dur = sel.Duration.to_numpy() / 3600.0
    starts = sel.start.to_numpy()
    overlap = [(i, j) for i in range(V) for j in range(i + 1, V)
               if starts[i] < starts[j] + dur[j] and starts[j] < starts[i] + dur[i]]
    skill = np.sort(rng.choice([1, 2, 3], size=N, p=[.3, .4, .3])); skill[-1] = 3
    req = rng.choice([1, 2, 3], size=V, p=[.5, .3, .2])
    if uniform:                                              # control: every carer may serve every visit
        skill = np.full(N, 3)
    med = np.clip(np.round(rng.normal(6.5, 1.5, P) * 2) / 2, 1, 9)
    iqr = np.clip(np.round(rng.gamma(2.0, 0.6, P) * 2) / 2, 0, 4)
    reg = DelphiParameterMapper(Provenance.SYNTHETIC, "synthetic Likert items, seeded").fill(
        ParameterRegistry(), [DelphiItem(f"D{i:04d}", float(m), float(q)) for i, (m, q) in enumerate(zip(med, iqr))])
    return Instance("real", seed, V, N, dur, req, skill, cs.hrs.to_numpy(), np.full(N, int(np.ceil(1.15 * V / N))),
                    travel, overlap, dur >= 1.5, rng.integers(0, P, size=(V, N, 3)), reg, dict(INPUTS))


def main():
    for f, h in HASH.items():
        assert hashlib.sha256(open(os.path.join(DATA, f), "rb").read()).hexdigest() == h, f"hash mismatch {f}"
    vis = pd.read_csv(os.path.join(DATA, "visits.csv")); car = pd.read_csv(os.path.join(DATA, "carers.csv"))
    dist = pd.read_csv(os.path.join(DATA, "distance.csv")).set_index("UserId")
    dist.columns = dist.columns.astype(int)
    os.makedirs(OUT, exist_ok=True)
    runs = [(False, 50.0, "case_study.csv"), (True, 50.0, "case_study_uniform.csv")] + [(False, m, None) for m in PENALTIES]
    pen_rows, prov = [], None
    for uniform, pen, fname in runs:
        rows = []
        for k, day in enumerate(DAYS):
            for rep in range(2):
                seed = 1000 * k + rep
                inst = build(day, seed, vis, car, dist, uniform)
                prov = inst.provenance_summary()
                rec, _ = explain_instance(inst, seed, penalty=pen)
                rec.pop("table")
                rows.append(dict(day=day, rep=rep, seed=seed, penalty=pen, n_overlap=len(inst.overlap),
                                 tightness=float(inst.dur.sum() / inst.cap.sum()), total=rec["total_cost"], **rec))
                print(uniform, pen, day, rep, round(rec["total_cost"], 2), rec["certified"], flush=True)
        if fname:
            pd.DataFrame(rows).to_csv(os.path.join(OUT, fname), index=False)
            if not uniform:
                pen_rows += rows
        else:
            pen_rows += rows
    pd.DataFrame(pen_rows).to_csv(os.path.join(OUT, "case_penalty.csv"), index=False)
    json.dump(prov, open(os.path.join(OUT, "case_provenance.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
