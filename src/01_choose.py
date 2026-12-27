"""Choose the method on months before 2000. The test period is not loaded here.

Rule, fixed before scoring: lowest average, over two development sets, of loss relative to the
usual fact-sheet number. The sets are all mixes 1975-1999 and stocks alone 1940-1999.
"""
import json
import pandas as pd
from build_data import ROOT
from methods import *

t = pd.read_csv(ROOT / "data/months.csv"); t["month"] = pd.PeriodIndex(t.month, freq="M")
t = t[(t.month >= "1927-07") & (t.month < "1999-12")].reset_index(drop=True)
f = {"history": history(t), "history5": history5(t), "ewma": normal_ewma(t), **learned(t, 1940)}
f["history+gbm"] = (f["history"] + f["gbm"]) / 2
sd = t.groupby("mix").ret.transform(lambda r: r.expanding(60).std())
sets = {"mixes 1975-1999": t.month.dt.year >= 1975, "stocks 1940-1999": (t.month.dt.year >= 1940) & (t.mix == 100)}
res = {}
for k, v in f.items():
    res[k] = {}
    for n, m in sets.items():
        m = m & t.next_ret.notna()
        res[k][n] = dict(loss=float((pinball(t.next_ret[m], v[m]) / sd[m]).mean() * 100), hit=float((t.next_ret[m] < v[m]).mean() * 100))
for k in res:
    res[k]["score"] = sum(res[k][n]["loss"] / res["history"][n]["loss"] for n in sets) / 2
    print(k.ljust(12), {n: {a: round(b, 2) for a, b in res[k][n].items()} for n in sets}, round(res[k]["score"], 3))
res["chosen"] = min((k for k in res), key=lambda k: res[k]["score"]); print("chosen:", res["chosen"])
json.dump(res, open(ROOT / "outputs/01_choose.json", "w"), indent=1)
