"""Score the frozen choice on January 2000 - October 2026."""
import json
import numpy as np
import pandas as pd
from build_data import ROOT
from methods import *

chosen = json.load(open(ROOT / "outputs/01_choose.json"))["chosen"]
t = pd.read_csv(ROOT / "data/months.csv"); t["month"] = pd.PeriodIndex(t.month, freq="M")
t = t[t.month >= "1927-07"].reset_index(drop=True)
f = {"history": history(t), "history5": history5(t), "ewma": normal_ewma(t), **learned(t, 1999)}
f["history+gbm"] = (f["history"] + f["gbm"]) / 2
sd = t.groupby("mix").ret.transform(lambda r: r.expanding(60).std())
rel = t.v21 / t.groupby("mix").v21.transform(lambda r: r.expanding(60).median())
m = (t.month >= "1999-12") & t.next_ret.notna()
s = t[m][["month", "mix", "next_ret"]].copy()
s["state"] = np.where(rel[m] < 2 / 3, "calm", np.where(rel[m] > 1.5, "rough", "normal"))
L, H = {}, {}
for k, v in f.items():
    s[k] = v[m]; s["l_" + k] = pinball(s.next_ret, s[k]) / sd[m] * 100; s["h_" + k] = (s.next_ret < s[k]) * 100.
rng = np.random.default_rng(20261227); months = np.sort(s.month.unique()); n = len(months)
def boot(x, B=4000, b=12):
    """Circular block bootstrap over months (all mixes of a month stay together)."""
    a = x.groupby(s.month).mean().to_numpy(); i = (rng.integers(0, n, (B, -(-n // b)))[:, :, None] + np.arange(b)).reshape(B, -1)[:, :n] % n
    return np.percentile(a[i].mean(1), [2.5, 97.5])
out = dict(chosen=chosen, months=n, first=str(months[0] + 1), last=str(months[-1] + 1), methods={}, by_mix={}, by_state={})
for k in f:
    d = s["l_" + k] - s.l_history
    out["methods"][k] = dict(loss=s["l_" + k].mean(), hit=s["h_" + k].mean(), hit_ci=list(boot(s["h_" + k])), gain=-100 * d.mean() / s.l_history.mean(),
        gain_ci=[-100 * q / s.l_history.mean() for q in boot(d)[::-1]], state={a: b for a, b in s.groupby("state")["h_" + k].mean().items()})
    print(k.ljust(12), {a: (np.round(b, 2).tolist() if not isinstance(b, dict) else {c: round(e, 1) for c, e in b.items()}) for a, b in out["methods"][k].items()})
out["state_months"] = s.groupby("state").size().div(11).round(1).to_dict(); print(out["state_months"])
for w, g in s.groupby("mix"):
    out["by_mix"][w] = {k: [g["l_" + k].mean(), g["h_" + k].mean()] for k in ("history", chosen)}
    print(w, {k: np.round(v, 1).tolist() for k, v in out["by_mix"][w].items()})
json.dump(out, open(ROOT / "outputs/02_test.json", "w"), indent=1, default=float)
s.assign(month=s.month + 1).to_csv(ROOT / "outputs/forecasts.csv", index=False, float_format="%.6g")
