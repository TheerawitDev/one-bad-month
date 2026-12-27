"""Checks: no look-ahead, size of the gap after rough months, other seeds and definitions."""
import json
import numpy as np
import pandas as pd
from build_data import ROOT, daily, month_table
from methods import *

out = {}
load = lambda x: x[x.month >= "1927-07"].reset_index(drop=True)
t = pd.read_csv(ROOT / "data/months.csv"); t["month"] = pd.PeriodIndex(t.month, freq="M"); t = load(t)

# 1. delete everything after a date, rebuild all tables and models, compare the forecast made that day
d = daily(); full = learned(t, 2003, ("gbm",))["gbm"]; diff = []
for cut in ("2003-06", "2008-09", "2020-02", "2022-08"):
    c = pd.Period(cut, "M"); u = load(month_table(d[d.index.to_period("M") <= c]))
    a = learned(u, c.year, ("gbm",))["gbm"][u.month == c].to_numpy(); b = full[t.month == c].to_numpy()
    h = np.abs(history(u)[u.month == c].to_numpy() - history(t)[t.month == c].to_numpy()).max()
    diff.append(float(max(np.abs(a - b).max(), h)))
out["max_change_when_future_removed"] = max(diff); print("future removed, largest change in a forecast:", max(diff))

# 2. hits after rough months, with block bootstrap over months
s = pd.read_csv(ROOT / "outputs/forecasts.csv"); rng = np.random.default_rng(7)
def gap(k, lim=None):
    r = s if lim is None else s.assign(state=np.where(lim, "rough", "x"))
    g = r[r.state == "rough"].groupby("month")[["h_history", k]].sum().reindex(sorted(s.month.unique()), fill_value=0)
    c = r[r.state == "rough"].groupby("month").size().reindex(g.index, fill_value=0).to_numpy(); g = g.to_numpy(); n = len(c)
    i = (rng.integers(0, n, (4000, -(-n // 12)))[:, :, None] + np.arange(12)).reshape(4000, -1)[:, :n] % n
    q = g[i].sum(1) / np.maximum(c[i].sum(1), 1)[:, None]
    return dict(history=float(g[:, 0].sum() / c.sum()), model=float(g[:, 1].sum() / c.sum()),
                history_ci=np.percentile(q[:, 0], [2.5, 97.5]).tolist(), model_ci=np.percentile(q[:, 1], [2.5, 97.5]).tolist(),
                gap_ci=np.percentile(q[:, 0] - q[:, 1], [2.5, 97.5]).tolist())
out["rough"] = gap("h_gbm"); print("rough months", out["rough"])

# 3. is 'rough' an artefact of its definition? cut-offs 1.25 and 2 instead of 1.5
rel = t.v21 / t.groupby("mix").v21.transform(lambda r: r.expanding(60).median())
rel = rel[(t.month >= "1999-12") & t.next_ret.notna()].to_numpy()
for c in (1.25, 2.0):
    out[f"rough_{c}"] = gap("h_gbm", rel > c); print("cut-off", c, {k: np.round(v, 1).tolist() for k, v in out[f"rough_{c}"].items()})

# 4. two halves of the test period
for n, m in (("2000-2012", s.month < "2013"), ("2013-2026", s.month >= "2013")):
    g = s[m]; out[n] = dict(gain=100 * (1 - g.l_gbm.mean() / g.l_history.mean()), hit_history=g.h_history.mean(), hit_model=g.h_gbm.mean()); print(n, out[n])
json.dump(out, open(ROOT / "outputs/03_checks.json", "w"), indent=1, default=float)
