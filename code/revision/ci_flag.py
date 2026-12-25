"""Bootstrap 95% intervals for the error-signal table (Table 5).
Run from the repository root:  python code/revision/ci_flag.py
Reads results/main/{tag}_rows.json (or results/topup/{tag}_rows.json for Amazon Phi-3.5-mini).
Writes results/revision/tables/error_signal_CI.csv."""
import json, math, os, csv
import numpy as np
from sklearn.metrics import roc_auc_score as AUC

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
B = 2000
TAGS = ["amazon_q7", "amazon_q3", "dbpedia_q7", "dbpedia_q3", "dbpedia_olmo", "amazon_olmo", "dbpedia_phi", "amazon_phi"]
tup = lambda x: tuple(x) if x else None

def load(tag):
    for p in [f"{RES}/main/{tag}_rows.json", f"{RES}/topup/{tag}_rows.json"]:
        if os.path.exists(p):
            d = json.load(open(p)); return d["meta"], d["rows"]
    raise FileNotFoundError(tag)

def stats(par, tax, R):
    gold = [(r["gold1"], r["gold2"]) for r in R]
    top1 = [par[int(np.argmax(r["p1"]))] for r in R]
    td = [(t, tax[t][int(np.argmax(r["p2"][t]))]) for t, r in zip(top1, R)]
    y = np.array([p != g for p, g in zip(td, gold)], int)
    conf = -np.array([math.log(max(r["p1"]) * max(r["p2"][t]) + 1e-12) for t, r in zip(top1, R)])
    xg = np.array([tup(r["flat_gshuf"]) != p for r, p in zip(R, td)], float)
    return y, conf, xg, 100 * xg + conf

def sel(y, score, cov):
    k = int(cov * len(y)); return 100 * (1 - y[np.argsort(score, kind="stable")[:k]].mean())

def point(y, conf, xg, rule):
    return {"agree": 100 * (1 - y[xg == 0].mean()), "disagree": 100 * (1 - y[xg == 1].mean()),
            "flag": 100 * xg.mean(), "auc_conf": 100 * AUC(y, conf), "auc_rule": 100 * AUC(y, rule),
            "sel50_conf": sel(y, conf, .5), "sel50_rule": sel(y, rule, .5),
            "sel80_conf": sel(y, conf, .8), "sel80_rule": sel(y, rule, .8)}

rows_out = []
for tag in TAGS:
    meta, R = load(tag)
    y, conf, xg, rule = stats(meta["parents"], meta["tax"], R)
    pt = point(y, conf, xg, rule)
    rng = np.random.default_rng(0); n = len(y); bs = {k: [] for k in pt}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max(): continue
        b = point(y[i], conf[i], xg[i], rule[i])
        for k in pt: bs[k].append(b[k])
    out = {"tag": tag}
    for k in pt:
        out[k] = round(pt[k], 1); out[k + "_lo"] = round(np.percentile(bs[k], 2.5), 1); out[k + "_hi"] = round(np.percentile(bs[k], 97.5), 1)
    rows_out.append(out); print(tag, {k: out[k] for k in pt})

os.makedirs(f"{RES}/revision/tables", exist_ok=True)
with open(f"{RES}/revision/tables/error_signal_CI.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
print("saved error_signal_CI.csv")
