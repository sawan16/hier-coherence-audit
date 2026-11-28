"""Decoders/reconciliation on week-2 data + selective-accuracy curves + misc numbers."""
import json, math, glob, os, collections
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W2=os.path.join(ROOT,"results/main"); TU=os.path.join(ROOT,"results/topup"); OUT=os.path.join(ROOT,"results/final")
tup=lambda x: tuple(x) if x else None
def boot(v,B=2000):
    v=np.asarray(v,float); r=np.random.default_rng(0); b=v[r.integers(0,len(v),(B,len(v)))].mean(1)
    return [100*v.mean(),100*np.percentile(b,2.5),100*np.percentile(b,97.5)]
res={}; curves={}
files=sorted(glob.glob(f"{W2}/*_rows.json"))+[f"{TU}/amazon_phi_rows.json"]
for f in files:
    tag=os.path.basename(f)[:-10]; d=json.load(open(f)); par=d["meta"]["parents"]; tax=d["meta"]["tax"]; R=d["rows"]
    gold=[(r["gold1"],r["gold2"]) for r in R]
    top1=[par[int(np.argmax(r["p1"]))] for r in R]
    td=[(t,tax[t][int(np.argmax(r["p2"][t]))]) for t,r in zip(top1,R)]
    under=lambda r,p:(p,tax[p][int(np.argmax(r["p2"][p]))])
    def path(r,T=1.0):
        q=np.array(r["p1"])**(1/T); q/=q.sum()
        return max(((q[a]*r["p2"][p][b],p,tax[p][b]) for a,p in enumerate(par) for b in range(len(tax[p]))))[1:]
    def arb(r):
        t=par[int(np.argmax(r["p1"]))]; f_=r["flat_gshuf"][0] if r["flat_gshuf"] else t
        return under(r,t) if f_==t else under(r,max([t,f_],key=lambda p:max(r["p2"][p])))
    def oracle(r):
        t=par[int(np.argmax(r["p1"]))]; f_=r["flat_gshuf"][0] if r["flat_gshuf"] else t
        return under(r, r["gold1"] if r["gold1"] in (t,f_) else t)
    base=np.array([p==g for p,g in zip(td,gold)],int)
    out={}
    for nm,fn in [("path",lambda r:path(r)),("path_T3",lambda r:path(r,3.0)),("arbitrate",arb),("oracle_parent",oracle)]:
        pred=[fn(r) for r in R]
        out[nm]=boot([int(p==g)-b for p,g,b in zip(pred,gold,base)])
        if nm=="path": out["path_identical_to_topdown"]=100*np.mean([p==q for p,q in zip(pred,td)])
    out["p1_max_gt_.99"]=100*np.mean([max(r["p1"])>0.99 for r in R])
    res[tag]=out
    # selective accuracy curves
    y=1-base
    conf=-np.array([math.log(max(r["p1"])*max(r["p2"][t])+1e-12) for t,r in zip(top1,R)])
    xg=np.array([tup(r["flat_gshuf"])!=p for r,p in zip(R,td)],float)
    rule=100*xg+conf
    covs=np.linspace(0.1,1.0,19)
    curves[tag]={"cov":covs.tolist(),
        "conf":[100*(1-y[np.argsort(conf,kind="stable")[:max(1,int(c*len(y)))]].mean()) for c in covs],
        "rule":[100*(1-y[np.argsort(rule,kind="stable")[:max(1,int(c*len(y)))]].mean()) for c in covs]}
json.dump(res,open(f"{OUT}/decoders.json","w"),indent=1); json.dump(curves,open(f"{OUT}/curves.json","w"))
for t,o in res.items():
    print(f"{t:14s} path-td {o['path'][0]:+.1f} [{o['path'][1]:+.1f},{o['path'][2]:+.1f}] ident {o['path_identical_to_topdown']:.1f}% | pathT3 {o['path_T3'][0]:+.1f} [{o['path_T3'][1]:+.1f},{o['path_T3'][2]:+.1f}] | arb {o['arbitrate'][0]:+.1f} [{o['arbitrate'][1]:+.1f},{o['arbitrate'][2]:+.1f}] | oracle {o['oracle_parent'][0]:+.1f} | p1>.99 {o['p1_max_gt_.99']:.0f}%")
