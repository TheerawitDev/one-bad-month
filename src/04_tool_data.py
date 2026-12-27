"""Forecasts for the web page, including the month that has not happened yet."""
import json
import numpy as np
import pandas as pd
from build_data import ROOT
from methods import *

t = pd.read_csv(ROOT / "data/months.csv"); t["month"] = pd.PeriodIndex(t.month, freq="M")
t = t[t.month >= "1927-07"].reset_index(drop=True)
h, g = history(t), learned(t, 1999, ("gbm",))["gbm"]
rel = t.v21 / t.groupby("mix").v21.transform(lambda r: r.expanding(60).median())
m = t.month >= "1999-12"
D = {"months": [str(x + 1) for x in sorted(t.month[m].unique())], "mix": {}}
for w in sorted(t.mix.unique()):
    q = m & (t.mix == w); r = lambda v: [None if np.isnan(x) else round(float(x) * 100, 2) for x in v[q]]
    D["mix"][int(w)] = dict(ret=r(t.next_ret), fact=r(h), model=r(g), rel=[round(float(x), 2) for x in rel[q]])
page = (ROOT / "web/template.html").read_text(encoding="utf8").replace("/*DATA*/null", json.dumps(D, separators=(",", ":")))
(ROOT / "web/one_bad_month.html").write_text(page, encoding="utf8", newline="\n")
print(D["months"][0], D["months"][-1], {w: (D["mix"][w]["fact"][-1], D["mix"][w]["model"][-1]) for w in (0, 60, 100)})
