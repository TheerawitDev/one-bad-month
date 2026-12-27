"""Ways to answer: 'in one month out of twenty, how much could this mix lose or worse?'

Every method sees only months that had ended when the forecast was made. Learned methods are
refitted each January on all earlier months and all mixes.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor, Ridge

Q = 0.05
FEATS = ["v5", "v21", "v63", "v252", "down21"]


def design(t):
    x = np.log(t[FEATS].clip(lower=1e-3))
    x["dd"], x["ret"] = t["dd"], t["ret"] / (t["v252"] / np.sqrt(12))
    return x


def history(t):
    """The usual fact-sheet number: 5th percentile of all past months of the same mix."""
    return t.groupby("mix")["ret"].transform(lambda r: r.expanding(60).quantile(Q))


def history5(t):
    return t.groupby("mix")["ret"].transform(lambda r: r.rolling(60).quantile(Q))


def normal_ewma(t):
    """RiskMetrics: exponentially weighted volatility and a normal curve."""
    return -1.645 * t["ewma"] / np.sqrt(12)


def learned(t, first_year, kinds=("har", "gbm")):
    X, year = design(t), t["month"].dt.year
    out = {k: pd.Series(np.nan, t.index) for k in kinds}
    ok = t["next_ret"].notna()
    for y in range(first_year, year.max() + 1):
        # the December row's outcome is January, unknown on the refit date, so stop at November
        tr = ok & (t["month"] < pd.Period(f"{y-1}-12", "M"))
        te = year == y
        # rows dated December y-1 .. are scored by the model fitted for that calendar year
        s = np.log(t.loc[tr, "next_rv"].clip(lower=1e-3))
        base = Ridge(alpha=1.0).fit(X[tr], s)
        sig = lambda m: np.exp(base.predict(X[m])) / np.sqrt(12)
        z = t.loc[tr, "next_ret"] / sig(tr)
        if "har" in out:
            out["har"][te] = np.quantile(z, Q) * sig(te)
        if "gbm" in out:
            g = HistGradientBoostingRegressor(loss="quantile", quantile=Q, max_depth=3, max_iter=60, learning_rate=.05,
                                              min_samples_leaf=200, l2_regularization=1., random_state=0)
            Z = X.assign(sig=np.log(np.exp(base.predict(X)) / np.sqrt(12)))
            out["gbm"][te] = g.fit(Z[tr], z).predict(Z[te]) * sig(te)
        if "qreg" in out:
            q = QuantileRegressor(quantile=Q, alpha=0, solver="highs", fit_intercept=False)
            F = lambda m: np.c_[t.loc[m, ["v21", "v63", "v252"]]]
            out["qreg"][te] = q.fit(F(tr), t.loc[tr, "next_ret"]).predict(F(te))
    return out


def pinball(r, f):
    return np.where(r < f, (1 - Q) * (f - r), Q * (r - f))
