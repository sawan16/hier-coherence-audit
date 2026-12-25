"""N1 and ND at T = 0.7 and T = 1.0, and the excess T1 - max(N1, ND), for the five gated runs.
Run from the repository root:  python code/revision/noise_T1.0.py
Needs results/main/{tag}_rows.json (level-1 probabilities p1), results/topup/{tag}_topup.json (T = 0.7 samples),
and results/revision/temperature_T1.0/{tag}_topup.json (T = 1.0 samples).
Writes results/revision/tables/noise_T1.0_excess.csv."""
import json, os, csv, itertools
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
RUNS = ["amazon_q7", "amazon_q3", "dbpedia_q7", "dbpedia_q3", "dbpedia_olmo"]

def n1(rows, T):
    v = []
    for r in rows:
        p = np.asarray(r["p1"], float); p = p / p.sum()
        q = p ** (1 / T); q = q / q.sum(); v.append(1 - (q ** 2).sum())
    return 100 * float(np.mean(v))

def nd(rows):
    v = []
    for r in rows:
        ps = [s[0] if s else None for s in r["gshuf_samp"]]
        pairs = [(a, b) for a, b in itertools.combinations(ps, 2) if a is not None and b is not None]
        if pairs: v.append(sum(a != b for a, b in pairs) / len(pairs))
    return 100 * float(np.mean(v))

out = []
for tag in RUNS:
    m = json.load(open(f"{RES}/main/{tag}_rows.json"))
    par, main = m["meta"]["parents"], m["rows"]
    td = [par[int(np.argmax(r["p1"]))] for r in main]
    t07 = json.load(open(f"{RES}/topup/{tag}_topup.json"))["rows"]
    t10 = json.load(open(f"{RES}/revision/temperature_T1.0/{tag}_topup.json"))["rows"]
    t1 = 100 * np.mean([(r["flat_gshuf"][0] if r["flat_gshuf"] else None) != td[i]
                        for i, r in enumerate(t07) if r["flat_gshuf"] is not None])
    row = dict(tag=tag, T1=round(t1, 1),
               N1_T07=round(n1(main, 0.7), 1), N1_T10=round(n1(main, 1.0), 1),
               ND_T07=round(nd(t07), 1), ND_T10=round(nd(t10), 1))
    row["excess_T07"] = round(t1 - max(row["N1_T07"], row["ND_T07"]), 1)
    row["excess_T10"] = round(t1 - max(row["N1_T10"], row["ND_T10"]), 1)
    out.append(row); print(row)

os.makedirs(f"{RES}/revision/tables", exist_ok=True)
with open(f"{RES}/revision/tables/noise_T1.0_excess.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved noise_T1.0_excess.csv")
