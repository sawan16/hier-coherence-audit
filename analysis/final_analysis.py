"""Merge week-2 rows + top-up; produce final tables for the paper."""
import json, math, glob, collections, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as AUC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W2 = os.path.join(ROOT, "results/main"); TU = os.path.join(ROOT, "results/topup"); OUT = os.path.join(ROOT, "results/final")
os.makedirs(OUT, exist_ok=True)
T = 0.7
tup = lambda x: tuple(x) if x else None

def boot(v, B=2000, seed=0):
    v = np.asarray(v, float); r = np.random.default_rng(seed)
    b = v[r.integers(0, len(v), (B, len(v)))].mean(1)
    return 100 * v.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)

def boot_dauc(y, s1, s0, B=2000):
    r = np.random.default_rng(0); d = []
    for _ in range(B):
        i = r.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        d.append(AUC(y[i], s1[i]) - AUC(y[i], s0[i]))
    return 100 * (AUC(y, s1) - AUC(y, s0)), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)

def pair_dis(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2: return np.nan
    return np.mean([a != b for k, a in enumerate(xs) for b in xs[k + 1:]])

def tq(p):
    p = np.asarray(p, float) ** (1 / T); return p / p.sum()

MODEL = {"q7": "Qwen2.5-7B", "q3": "Qwen2.5-3B", "phi": "Phi-3.5-mini (3.8B)", "olmo": "OLMo-2-7B"}
rows_out, checks = [], []
for f in sorted(glob.glob(f"{W2}/*_rows.json")) + [f"{TU}/amazon_phi_rows.json"]:
    tag = os.path.basename(f)[:-10]
    d = json.load(open(f)); par = d["meta"]["parents"]; tax = d["meta"]["tax"]; R = d["rows"]
    tu_path = f"{TU}/{tag}_topup.json"
    TUR = json.load(open(tu_path))["rows"] if os.path.exists(tu_path) else None
    if TUR:
        assert all(a["gold2"] == b["gold2"] for a, b in zip(R, TUR))
        rep = np.mean([tup(a["flat_gshuf"]) == tup(b["flat_gshuf"]) for a, b in zip(R, TUR)])
        checks.append((tag, 100 * rep))
        for a, b in zip(R, TUR): a["gshuf_samp"] = b["gshuf_samp"]
    else:
        checks.append((tag, np.nan))
    data, mk = tag.split("_")
    gold = [(r["gold1"], r["gold2"]) for r in R]
    top1 = [par[int(np.argmax(r["p1"]))] for r in R]
    td = [(t, tax[t][int(np.argmax(r["p2"][t]))]) for t, r in zip(top1, R)]
    m = dict(data=data, model=MODEL[mk], tag=tag, n=len(R))
    share = lambda k: 100 * collections.Counter(tup(r[k]) for r in R if r[k]).most_common(1)[0][1] / sum(1 for r in R if r[k])
    m["letter_mass"] = 100 * np.mean([r["mass"] for r in R])
    m["acc_L1"] = boot([t == g[0] for t, g in zip(top1, gold)])
    m["acc_topdown"] = boot([p == g for p, g in zip(td, gold)])
    m["acc_flat_canon"] = boot([tup(r["flat"]) == g for r, g in zip(R, gold)])
    m["acc_flat_gshuf"] = boot([tup(r["flat_gshuf"]) == g for r, g in zip(R, gold)])
    m["acc_flat_fshuf"] = boot([tup(r["flat_fshuf"]) == g for r, g in zip(R, gold)])
    m["maxshare_canon"] = share("flat"); m["maxshare_gshuf"] = share("flat_gshuf")
    # competence gate (defined after week 2; reported transparently):
    # direct prompt on the grouped-shuffled layout reaches >= half the top-down leaf accuracy
    m["gate_pass"] = m["acc_flat_gshuf"][0] >= 0.5 * m["acc_topdown"][0]
    # A1 on the grouped-shuffled layout, noise from samples on the same layout
    ok = [r["flat_gshuf"] is not None for r in R]
    v = np.array([r["flat_gshuf"] is not None and r["flat_gshuf"][0] != t for t, r in zip(top1, R)])
    vv = [x for x, o in zip(v, ok) if o]
    nL1 = np.mean([1 - (tq(r["p1"]) ** 2).sum() for r in R])
    samp_key = "gshuf_samp" if TUR else "flat_samp"
    m["noise_source"] = "grouped-shuffled samples" if TUR else "canonical samples (no top-up)"
    nF = np.nanmean([pair_dis([s[0] if s else None for s in r[samp_key]]) for r in R])
    noise = max(nL1, nF)
    m["A1_viol"] = boot(vv); m["A1_noise_L1"] = 100 * nL1; m["A1_noise_flat"] = 100 * nF
    m["A1_excess"] = boot([x - noise for x in vv])
    marg = np.array([sorted(r["p1"])[-1] - sorted(r["p1"])[-2] for r in R]); hi = marg >= 0.99
    okA = np.array(ok)
    m["share_confident"] = 100 * hi.mean()
    m["A1_viol_confident"] = boot(v[hi & okA]); m["A1_viol_ambiguous"] = boot(v[~hi & okA]) if (~hi & okA).sum() > 10 else (np.nan,) * 3
    # who is right when they disagree
    dis = [(t, r) for t, r in zip(top1, R) if r["flat_gshuf"] and r["flat_gshuf"][0] != t]
    m["disagree_flat_right"] = 100 * np.mean([r["flat_gshuf"][0] == r["gold1"] for t, r in dis])
    m["disagree_L1_right"] = 100 * np.mean([t == r["gold1"] for t, r in dis])
    m["disagree_both_wrong"] = 100 * np.mean([t != r["gold1"] and r["flat_gshuf"][0] != r["gold1"] for t, r in dis])
    # order / layout / IIA
    m["order_L1"] = boot([int(np.argmax(r["p1"])) != int(np.argmax(r["p1_shuf"])) for r in R])
    m["order_L2"] = boot([int(np.argmax(r["p2"][t])) != int(np.argmax(r["p2_shuf_top"])) for t, r in zip(top1, R)])
    m["order_flat"] = boot([r["flat"] != r["flat_gshuf"] for r in R if r["flat"] and r["flat_gshuf"]])
    m["flat_leaf_noise"] = 100 * np.nanmean([pair_dis([tup(s) for s in r[samp_key]]) for r in R])
    m["layout_effect"] = boot([int(tup(r["flat_gshuf"]) == g) - int(tup(r["flat_fshuf"]) == g) for r, g in zip(R, gold)])
    m["iia_L1"] = boot([r["drop_top"] != t for t, r in zip(top1, R)])
    # error flag: rule = disagreement first, then low confidence (no training)
    y = np.array([p != g for p, g in zip(td, gold)], int)
    conf = -np.array([math.log(max(r["p1"]) * max(r["p2"][t]) + 1e-12) for t, r in zip(top1, R)])
    xg = np.array([tup(r["flat_gshuf"]) != p for r, p in zip(R, td)], float)
    rule = 100 * xg + conf
    m["flag_rate"] = 100 * xg.mean()
    m["acc_agree"] = 100 * (1 - y[xg == 0].mean()); m["acc_disagree"] = 100 * (1 - y[xg == 1].mean())
    m["AUROC_conf"] = 100 * AUC(y, conf); m["AUROC_rule"] = 100 * AUC(y, rule)
    m["dAUROC"] = boot_dauc(y, rule, conf)
    for cov in (0.5, 0.8):
        k = int(cov * len(y))
        m[f"selacc{int(cov*100)}_conf"] = 100 * (1 - y[np.argsort(conf, kind="stable")[:k]].mean())
        m[f"selacc{int(cov*100)}_rule"] = 100 * (1 - y[np.argsort(rule, kind="stable")[:k]].mean())
    rows_out.append(m)

print("Reproduction of week-2 grouped-shuffled greedy answers (% identical):")
for t, p in checks: print(f"  {t:14s} {p:5.1f}")
json.dump(rows_out, open(f"{OUT}/final_metrics.json", "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))

fmt = lambda x: f"{x[0]:.1f} [{x[1]:.1f}, {x[2]:.1f}]" if isinstance(x, tuple) else (f"{x:.1f}" if isinstance(x, float) else str(x))
flat = [{k: fmt(v) for k, v in m.items()} for m in rows_out]
pd.DataFrame(flat).to_csv(f"{OUT}/final_metrics.csv", index=False)
cols = ["tag", "letter_mass", "acc_L1", "acc_topdown", "acc_flat_canon", "acc_flat_gshuf", "maxshare_canon", "maxshare_gshuf", "gate_pass",
        "A1_viol", "A1_noise_L1", "A1_noise_flat", "A1_excess", "A1_viol_confident", "A1_viol_ambiguous", "share_confident",
        "disagree_flat_right", "disagree_L1_right", "disagree_both_wrong",
        "order_L1", "order_L2", "order_flat", "flat_leaf_noise", "layout_effect", "iia_L1",
        "flag_rate", "acc_agree", "acc_disagree", "AUROC_conf", "AUROC_rule", "dAUROC", "selacc50_conf", "selacc50_rule", "selacc80_conf", "selacc80_rule", "noise_source"]
df = pd.DataFrame(flat)[cols].set_index("tag").T
print(df.to_string())
