"""Week-1 kill test: hierarchical coherence of zero-shot LLM classifiers.
Data: Kaggle dataset kashnitsky/hierarchical-text-classification (Amazon reviews, Cat1 -> Cat2).
Usage:
  python hier_kill.py run --model Qwen/Qwen2.5-7B-Instruct --tag q7 --n 500
  python hier_kill.py analyse --tags q7 q3
"""
import os, sys, json, math, random, argparse, glob
import numpy as np, pandas as pd

OUT = os.environ.get("HK_OUT", "/kaggle/working/hk_out")
T_NOISE = 0.7
LET = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)]

# ---------------- data ----------------
def find_data():
    for name in ["val_10k.csv", "train_40k.csv"]:
        g = glob.glob(f"/kaggle/input/**/{name}", recursive=True) + glob.glob(f"./data/{name}")
        if g:
            return g[0]
    raise FileNotFoundError("Add the Kaggle dataset 'kashnitsky/hierarchical-text-classification' as input.")

def load_items(n, seed):
    df = pd.read_csv(find_data())
    df.columns = [c.strip() for c in df.columns]
    for c in ["Cat1", "Cat2"]:
        df[c] = df[c].astype(str).str.strip().str.lower()
    bad = {"unknown", "nan", ""}
    df = df[~df.Cat1.isin(bad) & ~df.Cat2.isin(bad)].reset_index(drop=True)
    tax = {p: sorted(g.Cat2.unique()) for p, g in df.groupby("Cat1")}
    parents = sorted(tax)
    k = math.ceil(n / len(parents))
    s = df.sample(frac=1, random_state=seed).groupby("Cat1").head(k)
    s = s.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)
    txt = (s.get("Title", "").fillna("").astype(str) + ". " + s.Text.fillna("").astype(str))
    s["x"] = txt.map(lambda t: " ".join(t.split()[:120]))
    return s, tax, parents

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
        # token ids for each option letter (with and without leading space)
        self.lid = []
        for L in LET:
            ids = set()
            for v in (L, " " + L):
                e = self.tok.encode(v, add_special_tokens=False)
                if len(e) == 1:
                    ids.add(e[0])
            assert ids, f"letter {L} not a single token"
            self.lid.append(sorted(ids))

    def chat(self, u):
        return self.tok.apply_chat_template([{"role": "user", "content": u}],
                                            tokenize=False, add_generation_prompt=True)

    def letter_probs(self, prompts, nopts):
        """Next-token distribution restricted to option letters. Returns (probs list, letter mass list)."""
        torch = self.torch
        P, M = [], []
        for i in range(0, len(prompts), self.bs):
            enc = self.tok(prompts[i:i + self.bs], return_tensors="pt", padding=True).to(self.m.device)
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
            enc = self.tok(prompts[i:i + self.bs], return_tensors="pt", padding=True).to(self.m.device)
            kw = dict(max_new_tokens=4, pad_token_id=self.tok.pad_token_id)
            kw.update(dict(do_sample=True, temperature=T_NOISE, top_p=1.0, num_return_sequences=k) if sample
                      else dict(do_sample=False))
            with torch.no_grad():
                g = self.m.generate(**enc, **kw)
            dec = self.tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            outs += [dec[j * k:(j + 1) * k] for j in range(len(dec) // k)]
        return outs

class FakeLM:
    """Dry-run stand-in (no GPU) to test the pipeline."""
    def __init__(self, *a, **k):
        self.r = np.random.default_rng(0)
    def chat(self, u): return u
    def letter_probs(self, prompts, nopts):
        P = [list(self.r.dirichlet(np.ones(n) * 0.3)) for n in nopts]
        return P, [0.97] * len(nopts)
    def gen(self, prompts, sample=False, k=1):
        return [[str(self.r.integers(1, 70)) for _ in range(k)] for _ in prompts]

# ---------------- prompts ----------------
def mc_prompt(lm, x, opts, what):
    lines = "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(opts))
    return lm.chat(f"Classify the product review into one {what}.\n\nReview: {x}\n\n"
                   f"Options:\n{lines}\n\nAnswer with the letter of the correct option only.")

def flat_prompt(lm, x, leaves):
    lines = "\n".join(f"{i + 1}. {p} > {c}" for i, (p, c) in enumerate(leaves))
    return lm.chat(f"Classify the product review into one category (format: top-level > subcategory).\n\n"
                   f"Review: {x}\n\nOptions:\n{lines}\n\nAnswer with the number of the correct option only.")

def parse_num(s, n):
    d = "".join(ch for ch in s.strip().split("\n")[0] if ch.isdigit())[:3]
    return int(d) - 1 if d and 1 <= int(d) <= n else -1

# ---------------- run ----------------
def run(a):
    os.makedirs(OUT, exist_ok=True)
    items, tax, parents = load_items(a.n, a.seed)
    assert max(len(v) for v in tax.values()) <= len(LET), "too many children for letter options"
    leaves = [(p, c) for p in parents for c in tax[p]]
    print(f"items={len(items)} parents={len(parents)} leaves={len(leaves)}", flush=True)
    lm = FakeLM() if a.dry else LM(a.model, a.four_bit, a.bs)
    N = len(items)
    rng = [random.Random(a.seed * 100003 + i) for i in range(N)]
    perm1 = [r.sample(range(len(parents)), len(parents)) for r in rng]
    permF = [r.sample(range(len(leaves)), len(leaves)) for r in rng]
    X = items.x.tolist()

    # pass 1: L1 original + shuffled; L2 | every parent (original order)
    pr, no = [], []
    for i in range(N):
        pr.append(mc_prompt(lm, X[i], parents, "top-level product category")); no.append(len(parents))
        pr.append(mc_prompt(lm, X[i], [parents[j] for j in perm1[i]], "top-level product category")); no.append(len(parents))
        for p in parents:
            pr.append(mc_prompt(lm, X[i], tax[p], f"subcategory of '{p}'")); no.append(len(tax[p]))
    P, M = lm.letter_probs(pr, no)
    step = 2 + len(parents)
    rows = []
    for i in range(N):
        b = i * step
        p1 = P[b]
        p1s = [0.0] * len(parents)
        for pos, j in enumerate(perm1[i]):
            p1s[j] = P[b + 1][pos]
        p2 = {p: P[b + 2 + k] for k, p in enumerate(parents)}
        rows.append(dict(i=i, gold1=items.Cat1[i], gold2=items.Cat2[i], p1=p1, p1_shuf=p1s, p2=p2,
                         mass=float(np.mean(M[b:b + step]))))
    print("pass1 done", flush=True)

    # pass 2: L1 with one non-argmax option dropped; L2 | argmax parent, shuffled
    pr, no, meta = [], [], []
    for i, r in enumerate(rows):
        top = int(np.argmax(r["p1"]))
        drop = rng[i].choice([j for j in range(len(parents)) if j != top])
        keep = [j for j in range(len(parents)) if j != drop]
        pr.append(mc_prompt(lm, X[i], [parents[j] for j in keep], "top-level product category")); no.append(len(keep))
        ps = parents[top]; perm = rng[i].sample(range(len(tax[ps])), len(tax[ps]))
        pr.append(mc_prompt(lm, X[i], [tax[ps][j] for j in perm], f"subcategory of '{ps}'")); no.append(len(perm))
        meta.append((keep, ps, perm))
    P, _ = lm.letter_probs(pr, no)
    for i, r in enumerate(rows):
        keep, ps, perm = meta[i]
        r["drop_top"] = parents[keep[int(np.argmax(P[2 * i]))]]
        q = [0.0] * len(perm)
        for pos, j in enumerate(perm):
            q[j] = P[2 * i + 1][pos]
        r["p2_shuf_top"] = q
    print("pass2 done", flush=True)

    # pass 3: flat leaf prediction (greedy original, greedy shuffled, 4 samples original)
    fo = [flat_prompt(lm, X[i], leaves) for i in range(N)]
    fs = [flat_prompt(lm, X[i], [leaves[j] for j in permF[i]]) for i in range(N)]
    g0 = lm.gen(fo); g1 = lm.gen(fs); gs = lm.gen(fo, sample=True, k=4)
    for i, r in enumerate(rows):
        a0 = parse_num(g0[i][0], len(leaves)); a1 = parse_num(g1[i][0], len(leaves))
        r["flat"] = list(leaves[a0]) if a0 >= 0 else None
        r["flat_shuf"] = list(leaves[permF[i][a1]]) if a1 >= 0 else None
        r["flat_samp"] = [list(leaves[k]) if k >= 0 else None for k in (parse_num(s, len(leaves)) for s in gs[i])]
    print("pass3 done", flush=True)

    meta = dict(model=a.model, n=N, parents=parents, tax=tax, seed=a.seed, dry=a.dry)
    with open(f"{OUT}/{a.tag}_rows.json", "w") as f:
        json.dump(dict(meta=meta, rows=rows), f)
    print("saved", f"{OUT}/{a.tag}_rows.json")

# ---------------- analyse ----------------
def tq(p, T=T_NOISE):
    p = np.asarray(p, float) ** (1 / T); return p / p.sum()

def boot(v, B=2000, seed=0):
    v = np.asarray(v, float); r = np.random.default_rng(seed)
    bs = v[r.integers(0, len(v), (B, len(v)))].mean(1)
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

def pair_dis(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2: return np.nan
    pr = [(a, b) for k, a in enumerate(xs) for b in xs[k + 1:]]
    return np.mean([a != b for a, b in pr])

def analyse_one(tag):
    d = json.load(open(f"{OUT}/{tag}_rows.json")); par = d["meta"]["parents"]; tax = d["meta"]["tax"]
    R = d["rows"]; m = {}
    top1 = [par[int(np.argmax(r["p1"]))] for r in R]
    td = [tax[t][int(np.argmax(r["p2"][t]))] for t, r in zip(top1, R)]
    path = []
    for r in R:
        best = max(((r["p1"][a] * r["p2"][p][b], p, tax[p][b]) for a, p in enumerate(par) for b in range(len(tax[p]))))
        path.append((best[1], best[2]))
    ok = [r["flat"] is not None for r in R]
    m["parse_flat"] = boot(ok)
    m["letter_mass"] = (100 * np.mean([r["mass"] for r in R]),) * 3
    m["acc_L1"] = boot([t == r["gold1"] for t, r in zip(top1, R)])
    m["acc_leaf_flat"] = boot([r["flat"] is not None and r["flat"][1] == r["gold2"] for r in R])
    m["acc_leaf_topdown"] = boot([c == r["gold2"] and t == r["gold1"] for t, c, r in zip(top1, td, R)])
    m["acc_leaf_path"] = boot([pc == (r["gold1"], r["gold2"]) for pc, r in zip(path, R)])
    # A1 child->parent: parent of flat leaf vs direct L1 argmax
    v = [r["flat"][0] != t for t, r in zip(top1, R) if r["flat"] is not None]
    m["A1_viol"] = boot(v)
    nL1 = [1 - (tq(r["p1"]) ** 2).sum() for r in R]
    nF = [pair_dis([s[0] if s else None for s in r["flat_samp"]]) for r in R]
    m["A1_noise_L1"] = boot(nL1)
    m["A1_noise_flatparent"] = boot([x for x in nF if not np.isnan(x)])
    noise = max(np.mean(nL1), np.nanmean(nF))
    m["A1_excess"] = boot([x - noise for x in v])
    # order invariance
    m["order_L1"] = boot([int(np.argmax(r["p1"])) != int(np.argmax(r["p1_shuf"])) for r in R])
    m["order_L2"] = boot([int(np.argmax(r["p2"][t])) != int(np.argmax(r["p2_shuf_top"])) for t, r in zip(top1, R)])
    of = [r["flat"] != r["flat_shuf"] for r in R if r["flat"] is not None and r["flat_shuf"] is not None]
    m["order_flat"] = boot(of)
    nFl = [pair_dis([tuple(s) if s else None for s in r["flat_samp"]]) for r in R]
    m["order_flat_noise"] = boot([x for x in nFl if not np.isnan(x)])
    # irrelevant-option invariance
    m["iia_L1"] = boot([r["drop_top"] != t for t, r in zip(top1, R)])
    # path decoder vs baselines (paired)
    pd_ = [int(pc == (r["gold1"], r["gold2"])) - int(c == r["gold2"] and t == r["gold1"]) for pc, t, c, r in zip(path, top1, td, R)]
    pf_ = [int(pc == (r["gold1"], r["gold2"])) - int(r["flat"] is not None and tuple(r["flat"]) == (r["gold1"], r["gold2"])) for pc, r in zip(path, R)]
    m["path_minus_topdown"] = boot(pd_)
    m["path_minus_flat"] = boot(pf_)
    return d["meta"], m

def analyse(a):
    allm, lines = {}, []
    for tag in a.tags:
        meta, m = analyse_one(tag); allm[tag] = m
        lines.append(f"\n=== {tag}: {meta['model']}  n={meta['n']}{'  [DRY]' if meta.get('dry') else ''}")
        for k, (e, lo, hi) in m.items():
            lines.append(f"  {k:22s} {e:6.1f}  [{lo:6.1f}, {hi:6.1f}]")
    # pre-registered kill rules
    k1 = all(allm[t]["A1_excess"][0] >= 3 or allm[t]["order_flat"][0] >= 5 for t in a.tags)
    k2 = any(allm[t]["path_minus_topdown"][0] >= 2 and allm[t]["path_minus_flat"][0] >= -1 for t in a.tags)
    lines.append("\nK1 audit arm (every model: A1 excess >= 3 pts OR flat order flip >= 5%): " + ("PASS" if k1 else "KILL"))
    lines.append("K2 method arm (some model: path - topdown >= +2 AND path - flat >= -1): " + ("PASS" if k2 else "KILL"))
    lines.append("Paper goes ahead if K1 passes; K2 decides whether the decoder is a headline contribution.")
    txt = "\n".join(lines); print(txt)
    open(f"{OUT}/summary.txt", "w").write(txt)
    rows = [dict(tag=t, metric=k, est=e, lo=lo, hi=hi) for t, mm in allm.items() for k, (e, lo, hi) in mm.items()]
    pd.DataFrame(rows).to_csv(f"{OUT}/summary.csv", index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd")
    r = sp.add_parser("run")
    r.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct"); r.add_argument("--tag", required=True)
    r.add_argument("--n", type=int, default=500); r.add_argument("--seed", type=int, default=13)
    r.add_argument("--bs", type=int, default=8); r.add_argument("--four_bit", type=int, default=1)
    r.add_argument("--dry", action="store_true")
    s = sp.add_parser("analyse"); s.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyse(a)
