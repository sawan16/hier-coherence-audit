"""Majority vote over three direct-route permutations, for the three runs that have three.
Run from the repository root:  python code/revision/aggregate_majority.py
Needs results/main/{tag}_rows.json (top-down parent), results/topup/{tag}_topup.json (seed-13 grouped T1),
and results/revision/permutations/{tag}_perm2.json, {tag}_perm2025.json, {tag}_perm2026.json.
Writes results/revision/tables/majority_vote_T1.csv."""
import json, os, csv
import numpy as np
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
RUNS = ["amazon_q7", "dbpedia_q7", "dbpedia_q3"]
SEEDS = ["perm2", "perm2025", "perm2026"]

out = []
for tag in RUNS:
    m = json.load(open(f"{RES}/main/{tag}_rows.json"))
    par, rows = m["meta"]["parents"], m["rows"]
    td = [par[int(np.argmax(r["p1"]))] if r.get("p1") else None for r in rows]
    t = json.load(open(f"{RES}/topup/{tag}_topup.json"))["rows"]
    s13 = [r["flat_gshuf"][0] if r["flat_gshuf"] else None for r in t]
    perms = [[(r["flat_gshuf2"][0] if r["flat_gshuf2"] else None) for r in json.load(open(f"{RES}/revision/permutations/{tag}_{s}.json"))["rows"]] for s in SEEDS]
    n = len(rows)
    t1_seed13 = 100 * np.mean([s13[i] != td[i] for i in range(n) if s13[i] is not None and td[i] is not None])
    single = [100 * np.mean([p[i] != td[i] for i in range(n) if p[i] is not None and td[i] is not None]) for p in perms]
    maj, unresolved = [], 0
    for i in range(n):
        if td[i] is None: continue
        vals = [p[i] for p in perms if p[i] is not None]
        if not vals: continue
        top, c = Counter(vals).most_common(1)[0]
        if c >= 2: maj.append(top != td[i])
        else: unresolved += 1
    row = dict(tag=tag, T1_seed13_layout=round(t1_seed13, 1), single_perm_mean=round(float(np.mean(single)), 1),
               majority_T1=round(100 * float(np.mean(maj)), 1), items_with_majority=len(maj), items_no_majority=unresolved)
    out.append(row); print(row)

os.makedirs(f"{RES}/revision/tables", exist_ok=True)
with open(f"{RES}/revision/tables/majority_vote_T1.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved majority_vote_T1.csv")
