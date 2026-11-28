"""Week 2: hierarchical coherence of zero-shot LLM classifiers.
Datasets (Kaggle inputs):
  amazon  : kashnitsky/hierarchical-text-classification  (Cat1 6 -> Cat2 64)
  dbpedia : danofer/dbpedia-classes                       (l1 9 -> l2 70)
Usage:
  python hier_wk2.py run --data amazon --model Qwen/Qwen2.5-7B-Instruct --tag amazon_q7
  python hier_wk2.py analyse --tags amazon_q7 amazon_q3 ...
"""
import os, re, json, math, random, argparse, glob
import numpy as np, pandas as pd

OUT = os.environ.get("HK_OUT", "/kaggle/working/hk2_out")
T_NOISE = 0.7
LET = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)]

# ---------------- data ----------------
def _find(names):
    for nm in names:
        g = glob.glob(f"/kaggle/input/**/{nm}", recursive=True) + glob.glob(f"./data/{nm}")
        if g:
            return g[0]
    raise FileNotFoundError(f"none of {names} found under /kaggle/input")

def _camel(s):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(s)).strip().lower()

def load_items(data, n, seed):
    if data == "amazon":
        df = pd.read_csv(_find(["val_10k.csv", "train_40k.csv"]))
        df.columns = [c.strip() for c in df.columns]
        df["c1"] = df.Cat1.astype(str).str.strip().str.lower()
        df["c2"] = df.Cat2.astype(str).str.strip().str.lower()
        df["x"] = df.get("Title", "").fillna("").astype(str) + ". " + df.Text.fillna("").astype(str)
        what = ("product review", "top-level product category")
    elif data == "dbpedia":
        df = pd.read_csv(_find(["DBPEDIA_test.csv", "DBPEDIA_val.csv"]))
        df["c1"] = df.l1.map(_camel); df["c2"] = df.l2.map(_camel)
        df["x"] = df.text.astype(str)
        what = ("Wikipedia article", "top-level class")
    else:
        raise ValueError(data)
    bad = {"unknown", "nan", ""}
    df = df[~df.c1.isin(bad) & ~df.c2.isin(bad)].reset_index(drop=True)
    tax = {p: sorted(g.c2.unique()) for p, g in df.groupby("c1")}
    parents = sorted(tax)
    k = math.ceil(n / len(parents))
    s = df.sample(frac=1, random_state=seed).groupby("c1").head(k)
    s = s.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)
    s["x"] = s.x.map(lambda t: " ".join(str(t).split()[:120]))
    return s, tax, parents, what

# ---------------- model ----------------
class LM:
    def __init__(self, name, four_bit, bs):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(device_map="auto", torch_dtype=torch.float16)
        if four_bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        self.m = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
        self.bs = bs
        # every vocab token that is just the letter (any leading-space marker)
        norm = {}
        for t, i in self.tok.get_vocab().items():
            s = t.replace("▁", "").replace("Ġ", "").strip()
            if len(s) == 1:
                norm.setdefault(s, []).append(i)
        self.lid = [sorted(norm.get(L, [])) for L in LET]
        assert all(self.lid[:26]), "missing letter tokens"
        bos = self.tok.bos_token
        self.add_sp = bool(bos) and not self.chat("x").startswith(bos)
        print("letter ids for A:", self.tok.convert_ids_to_tokens(self.lid[0]), "| add BOS:", self.add_sp, flush=True)

    def chat(self, u):
        return self.tok.apply_chat_template([{"role": "user", "content": u}],
                                            tokenize=False, add_generation_prompt=True)

    def letter_probs(self, prompts, nopts):
        torch = self.torch
        P, M = [], []
        for i in range(0, len(prompts), self.bs):
            enc = self.tok(prompts[i:i + self.bs], return_tensors="pt", padding=True,
                           add_special_tokens=self.add_sp).to(self.m.device)
            with torch.no_grad():
                lp = torch.log_softmax(self.m(**enc).logits[:, -1, :].float(), -1)
            for j, n in enumerate(nopts[i:i + self.bs]):
                v = torch.stack([torch.logsumexp(lp[j, self.lid[k]], 0) for k in range(n)])
                M.append(float(v.exp().sum()))
                P.append(torch.softmax(v, 0).cpu().numpy().tolist())
        return P, M

    def gen(self, prompts, sample=False, k=1):
        torch = self.torch
        outs = []
        for i in range(0, len(prompts), self.bs):
            enc = self.tok(prompts[i:i + self.bs], return_tensors="pt", padding=True,
                           add_special_tokens=self.add_sp).to(self.m.device)
            kw = dict(max_new_tokens=5, pad_token_id=self.tok.pad_token_id)
            kw.update(dict(do_sample=True, temperature=T_NOISE, top_p=1.0, num_return_sequences=k) if sample
                      else dict(do_sample=False))
            with torch.no_grad():
                g = self.m.generate(**enc, **kw)
            dec = self.tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            outs += [dec[j * k:(j + 1) * k] for j in range(len(dec) // k)]
        return outs

class FakeLM:
    def __init__(self, *a, **k): self.r = np.random.default_rng(0)
    def chat(self, u): return u
    def letter_probs(self, prompts, nopts):
        return [list(self.r.dirichlet(np.ones(n) * 0.3)) for n in nopts], [0.97] * len(nopts)
    def gen(self, prompts, sample=False, k=1):
        return [[str(self.r.integers(1, 20)) for _ in range(k)] for _ in prompts]

# ---------------- prompts ----------------
def mc_prompt(lm, x, opts, item, what):
    lines = "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(opts))
    return lm.chat(f"Classify the {item} into one {what}.\n\n{item.capitalize()}: {x}\n\n"
                   f"Options:\n{lines}\n\nAnswer with the letter of the correct option only.")

def flat_prompt(lm, x, leaves, item):
    lines = "\n".join(f"{i + 1}. {p} > {c}" for i, (p, c) in enumerate(leaves))
    return lm.chat(f"Classify the {item} into one category (format: top-level > subcategory).\n\n"
                   f"{item.capitalize()}: {x}\n\nOptions:\n{lines}\n\nAnswer with the number of the correct option only.")

def parse_num(s, n):
    d = "".join(ch for ch in s.strip().split("\n")[0] if ch.isdigit())[:3]
    return int(d) - 1 if d and 1 <= int(d) <= n else -1

# ---------------- run ----------------
def run(a):
    os.makedirs(OUT, exist_ok=True)
    items, tax, parents, (item, what1) = load_items(a.data, a.n, a.seed)
    assert max(len(v) for v in tax.values()) <= len(LET)
    leaves = [(p, c) for p in parents for c in tax[p]]
    print(f"{a.data}: items={len(items)} parents={len(parents)} leaves={len(leaves)} "
          f"max_children={max(len(v) for v in tax.values())}", flush=True)
    lm = FakeLM() if a.dry else LM(a.model, a.four_bit, a.bs)
    N = len(items); X = items.x.tolist()
    rng = [random.Random(a.seed * 100003 + i) for i in range(N)]
    perm1 = [r.sample(range(len(parents)), len(parents)) for r in rng]
    # flat layouts: grouped (canonical), grouped-shuffled (block + within-block order), fully shuffled
    def grouped_shuf(r):
        ps = r.sample(parents, len(parents))
        return [leaves.index((p, c)) for p in ps for c in r.sample(tax[p], len(tax[p]))]
    permG = [grouped_shuf(r) for r in rng]
    permF = [r.sample(range(len(leaves)), len(leaves)) for r in rng]

    # pass 1
    pr, no = [], []
    for i in range(N):
        pr.append(mc_prompt(lm, X[i], parents, item, what1)); no.append(len(parents))
        pr.append(mc_prompt(lm, X[i], [parents[j] for j in perm1[i]], item, what1)); no.append(len(parents))
        for p in parents:
            pr.append(mc_prompt(lm, X[i], tax[p], item, f"subcategory of '{p}'")); no.append(len(tax[p]))
    P, M = lm.letter_probs(pr, no)
    step = 2 + len(parents); rows = []
    for i in range(N):
        b = i * step
        p1s = [0.0] * len(parents)
        for pos, j in enumerate(perm1[i]): p1s[j] = P[b + 1][pos]
        rows.append(dict(i=i, gold1=items.c1[i], gold2=items.c2[i], p1=P[b], p1_shuf=p1s,
                         p2={p: P[b + 2 + k] for k, p in enumerate(parents)}, mass=float(np.mean(M[b:b + step]))))
    print("pass1 done", flush=True)

    # pass 2
    pr, no, meta = [], [], []
    for i, r in enumerate(rows):
        top = int(np.argmax(r["p1"]))
        drop = rng[i].choice([j for j in range(len(parents)) if j != top])
        keep = [j for j in range(len(parents)) if j != drop]
        pr.append(mc_prompt(lm, X[i], [parents[j] for j in keep], item, what1)); no.append(len(keep))
        ps = parents[top]; perm = rng[i].sample(range(len(tax[ps])), len(tax[ps]))
        pr.append(mc_prompt(lm, X[i], [tax[ps][j] for j in perm], item, f"subcategory of '{ps}'")); no.append(len(perm))
        meta.append((keep, perm))
    P, _ = lm.letter_probs(pr, no)
    for i, r in enumerate(rows):
        keep, perm = meta[i]
        r["drop_top"] = parents[keep[int(np.argmax(P[2 * i]))]]
        q = [0.0] * len(perm)
        for pos, j in enumerate(perm): q[j] = P[2 * i + 1][pos]
        r["p2_shuf_top"] = q
    print("pass2 done", flush=True)

    # pass 3: flat
    L = len(leaves)
    fo = [flat_prompt(lm, X[i], leaves, item) for i in range(N)]
    fg = [flat_prompt(lm, X[i], [leaves[j] for j in permG[i]], item) for i in range(N)]
    ff = [flat_prompt(lm, X[i], [leaves[j] for j in permF[i]], item) for i in range(N)]
    g0 = lm.gen(fo); gG = lm.gen(fg); gF = lm.gen(ff); gs = lm.gen(fo, sample=True, k=4)
    def mp(s, perm=None):
        k = parse_num(s, L)
        return None if k < 0 else list(leaves[perm[k] if perm else k])
    for i, r in enumerate(rows):
        r["flat"] = mp(g0[i][0]); r["flat_gshuf"] = mp(gG[i][0], permG[i]); r["flat_fshuf"] = mp(gF[i][0], permF[i])
        r["flat_samp"] = [mp(s) for s in gs[i]]
    print("pass3 done", flush=True)
    meta = dict(data=a.data, model=a.model, n=N, parents=parents, tax=tax, seed=a.seed, dry=a.dry)
    json.dump(dict(meta=meta, rows=rows), open(f"{OUT}/{a.tag}_rows.json", "w"))
    print("saved", f"{OUT}/{a.tag}_rows.json")

def topup(a):
    """Noise samples on the grouped-shuffled flat layout (same seed -> same permutations as `run`)."""
    os.makedirs(OUT, exist_ok=True)
    items, tax, parents, (item, what1) = load_items(a.data, a.n, a.seed)
    leaves = [(p, c) for p in parents for c in tax[p]]
    lm = FakeLM() if a.dry else LM(a.model, a.four_bit, a.bs)
    N = len(items); X = items.x.tolist()
    rng = [random.Random(a.seed * 100003 + i) for i in range(N)]
    perm1 = [r.sample(range(len(parents)), len(parents)) for r in rng]   # consumed to keep RNG in step
    def grouped_shuf(r):
        ps = r.sample(parents, len(parents))
        return [leaves.index((p, c)) for p in ps for c in r.sample(tax[p], len(tax[p]))]
    permG = [grouped_shuf(r) for r in rng]
    fg = [flat_prompt(lm, X[i], [leaves[j] for j in permG[i]], item) for i in range(N)]
    g = lm.gen(fg); gs = lm.gen(fg, sample=True, k=4)
    L = len(leaves)
    def mp(s, perm):
        k = parse_num(s, L)
        return None if k < 0 else list(leaves[perm[k]])
    rows = [dict(i=i, gold1=items.c1[i], gold2=items.c2[i], flat_gshuf=mp(g[i][0], permG[i]),
                 gshuf_samp=[mp(s, permG[i]) for s in gs[i]]) for i in range(N)]
    json.dump(dict(meta=dict(data=a.data, model=a.model, n=N, seed=a.seed), rows=rows),
              open(f"{OUT}/{a.tag}_topup.json", "w"))
    print("saved", f"{OUT}/{a.tag}_topup.json")

# ---------------- analyse ----------------
def tq(p, T=T_NOISE):
    p = np.asarray(p, float) ** (1 / T); return p / p.sum()

def boot(v, B=2000, seed=0):
    v = np.asarray(v, float); r = np.random.default_rng(seed)
    bs = v[r.integers(0, len(v), (B, len(v)))].mean(1)
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

def pair_dis(xs):
    xs = [tuple(x) if isinstance(x, list) else x for x in xs if x is not None]
    if len(xs) < 2: return np.nan
    return np.mean([a != b for k, a in enumerate(xs) for b in xs[k + 1:]])

def auc_cv(Xf, y, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xf, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xf[tr], y[tr])
        oof[te] = m.predict_proba(Xf[te])[:, 1]
    return oof

def auroc(s, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)

def analyse_one(tag):
    d = json.load(open(f"{OUT}/{tag}_rows.json")); par = d["meta"]["parents"]; tax = d["meta"]["tax"]
    R = d["rows"]; m = {}
    gold = [(r["gold1"], r["gold2"]) for r in R]
    top1 = [par[int(np.argmax(r["p1"]))] for r in R]
    td = [(t, tax[t][int(np.argmax(r["p2"][t]))]) for t, r in zip(top1, R)]
    tup = lambda x: tuple(x) if x else None
    m["parse_flat"] = boot([r["flat"] is not None for r in R])
    m["letter_mass"] = (100 * np.mean([r["mass"] for r in R]),) * 3
    m["acc_L1"] = boot([t == g[0] for t, g in zip(top1, gold)])
    m["acc_leaf_topdown"] = boot([p == g for p, g in zip(td, gold)])
    for k in ["flat", "flat_gshuf", "flat_fshuf"]:
        m[f"acc_leaf_{k}"] = boot([tup(r[k]) == g for r, g in zip(R, gold)])
    # A1 child->parent
    v = [r["flat"][0] != t for t, r in zip(top1, R) if r["flat"]]
    nL1 = [1 - (tq(r["p1"]) ** 2).sum() for r in R]
    nF = [pair_dis([s[0] if s else None for s in r["flat_samp"]]) for r in R]
    noise = max(np.mean(nL1), np.nanmean(nF))
    m["A1_viol"] = boot(v); m["A1_noise_L1"] = boot(nL1)
    m["A1_noise_flatparent"] = boot([x for x in nF if not np.isnan(x)])
    m["A1_excess"] = boot([x - noise for x in v])
    # A1 split by L1 margin (ambiguity)
    marg = np.array([sorted(r["p1"])[-1] - sorted(r["p1"])[-2] for r in R])
    hi = marg >= 0.99
    vv = np.array([r["flat"] is not None and r["flat"][0] != t for t, r in zip(top1, R)])
    m["A1_viol_L1_margin>=.99"] = boot(vv[hi]) if hi.sum() > 10 else (np.nan,) * 3
    m["A1_viol_L1_margin<.99"] = boot(vv[~hi]) if (~hi).sum() > 10 else (np.nan,) * 3
    m["share_L1_margin>=.99"] = (100 * hi.mean(),) * 3
    # order (clean) and layout
    m["order_L1"] = boot([int(np.argmax(r["p1"])) != int(np.argmax(r["p1_shuf"])) for r in R])
    m["order_L2"] = boot([int(np.argmax(r["p2"][t])) != int(np.argmax(r["p2_shuf_top"])) for t, r in zip(top1, R)])
    m["order_flat_grouped"] = boot([r["flat"] != r["flat_gshuf"] for r in R if r["flat"] and r["flat_gshuf"]])
    m["flat_sample_noise"] = boot([x for x in (pair_dis(r["flat_samp"]) for r in R) if not np.isnan(x)])
    m["layout_grouped_minus_shuffled"] = boot([int(tup(r["flat_gshuf"]) == g) - int(tup(r["flat_fshuf"]) == g) for r, g in zip(R, gold)])
    m["iia_L1"] = boot([r["drop_top"] != t for t, r in zip(top1, R)])
    # error flag for the top-down prediction
    y = np.array([p != g for p, g in zip(td, gold)], int)
    logconf = np.array([math.log(max(r["p1"]) * max(r["p2"][t]) + 1e-12) for t, r in zip(top1, R)])
    selfag = np.array([np.mean([tup(s) == tup(r["flat"]) for s in r["flat_samp"]]) if r["flat"] else 0 for r in R])
    x_path = np.array([tup(r["flat"]) != p for r, p in zip(R, td)], float)
    x_par = np.array([(r["flat"] is None) or (r["flat"][0] != t) for r, t in zip(R, top1)], float)
    xg = np.array([tup(r["flat_gshuf"]) != p for r, p in zip(R, td)], float)
    B = np.c_[logconf, selfag]; C = np.c_[logconf, selfag, x_path, x_par, xg]
    sB, sC = auc_cv(B, y), auc_cv(C, y)
    aB, aC = auroc(sB, y), auroc(sC, y); aconf = auroc(-logconf, y)
    r_ = np.random.default_rng(1); diffs = []
    for _ in range(1000):
        ix = r_.integers(0, len(y), len(y))
        if y[ix].min() == y[ix].max(): continue
        diffs.append(auroc(sC[ix], y[ix]) - auroc(sB[ix], y[ix]))
    m["AUROC_conf"] = (100 * aconf,) * 3
    m["AUROC_base(conf+selfcons)"] = (100 * aB,) * 3
    m["AUROC_base+crosslevel"] = (100 * aC,) * 3
    m["dAUROC_crosslevel"] = (100 * (aC - aB), 100 * np.percentile(diffs, 2.5), 100 * np.percentile(diffs, 97.5))
    for nm, s in [("base", sB), ("base+cross", sC)]:
        keep = np.argsort(s)[: int(0.8 * len(y))]
        m[f"selacc@80_{nm}"] = (100 * (1 - y[keep].mean()),) * 3
    return d["meta"], m

def analyse(a):
    allm, lines = {}, []
    for tag in a.tags:
        if not os.path.exists(f"{OUT}/{tag}_rows.json"):
            lines.append(f"\n(missing {tag})"); continue
        meta, m = analyse_one(tag); allm[tag] = m
        lines.append(f"\n=== {tag}: {meta['data']} | {meta['model']} | n={meta['n']}{' [DRY]' if meta.get('dry') else ''}")
        for k, (e, lo, hi) in m.items():
            lines.append(f"  {k:32s} {e:7.1f}  [{lo:7.1f}, {hi:7.1f}]")
    T = list(allm)
    k1 = sum(allm[t]["A1_excess"][1] > 0 and allm[t]["A1_excess"][0] >= 3 for t in T)
    k3 = sum(allm[t]["dAUROC_crosslevel"][0] >= 3 and allm[t]["dAUROC_crosslevel"][1] > 0 for t in T)
    lines.append(f"\nK1 audit (A1 excess >= 3 pts with CI > 0): {k1}/{len(T)} runs -> {'PASS' if k1 >= math.ceil(0.75 * len(T)) else 'KILL'} (need >= 75%)")
    lines.append(f"K3 error-flag method (dAUROC >= 3 pts with CI > 0): {k3}/{len(T)} runs -> {'PASS' if k3 >= math.ceil(0.5 * len(T)) else 'KILL'} (need >= 50%)")
    txt = "\n".join(lines); print(txt)
    open(f"{OUT}/summary_{a.name}.txt", "w").write(txt)
    pd.DataFrame([dict(tag=t, metric=k, est=e, lo=lo, hi=hi) for t, mm in allm.items() for k, (e, lo, hi) in mm.items()]
                 ).to_csv(f"{OUT}/summary_{a.name}.csv", index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd")
    r = sp.add_parser("run")
    r.add_argument("--data", required=True); r.add_argument("--model", required=True); r.add_argument("--tag", required=True)
    r.add_argument("--n", type=int, default=500); r.add_argument("--seed", type=int, default=13)
    r.add_argument("--bs", type=int, default=8); r.add_argument("--four_bit", type=int, default=1)
    r.add_argument("--dry", action="store_true")
    s = sp.add_parser("analyse"); s.add_argument("--tags", nargs="+", required=True); s.add_argument("--name", default="all")
    t = sp.add_parser("topup")
    for p_ in (t,):
        p_.add_argument("--data", required=True); p_.add_argument("--model", required=True); p_.add_argument("--tag", required=True)
        p_.add_argument("--n", type=int, default=500); p_.add_argument("--seed", type=int, default=13)
        p_.add_argument("--bs", type=int, default=8); p_.add_argument("--four_bit", type=int, default=1)
        p_.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"run": run, "analyse": analyse, "topup": topup}[a.cmd](a)
