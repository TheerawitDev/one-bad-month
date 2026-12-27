"""Download public daily data and build the month-end table used everywhere else.

Stocks and cash: Kenneth R. French Data Library (US market, one-month bill), daily from 1926.
Bonds: 10-year US Treasury yield (FRED series DGS10), daily from 1962, turned into returns.
Raw files stay in data/raw and are not redistributed; data/months.csv is derived from them.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
FF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
DGS = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"
MIXES = range(0, 101, 10)                       # per cent in stocks, the rest in bonds


def fetch(url, name):
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / name
    if not p.exists():
        with urllib.request.urlopen(url, timeout=90) as r:
            p.write_bytes(r.read())
    return p


def bond_returns(y):
    """Daily return of a 10-year par bond bought at yesterday's yield, repriced at today's."""
    y0, y1 = y.shift(1) / 100, y / 100
    days = y.index.to_series().diff().dt.days
    n = 20
    v = (1 + y1 / 2) ** -n
    price = (y0 / 2) * (1 - v) / (y1 / 2) + v   # coupon y0, yield y1, par 1
    return price - 1 + y0 * days / 365


def daily():
    z = zipfile.ZipFile(fetch(FF, "ff.zip"))
    lines = [q for q in z.read(z.namelist()[0]).decode("latin1").splitlines() if q[:8].isdigit()]
    f = pd.read_csv(io.StringIO("\n".join(lines)), header=None, names=["d", "mkt", "smb", "hml", "rf"])
    f.index = pd.to_datetime(f.d.astype(str))
    stock = (f.mkt + f.rf) / 100
    y = pd.read_csv(fetch(DGS, "dgs10.csv"), index_col=0, parse_dates=True).iloc[:, 0]
    y = pd.to_numeric(y, errors="coerce").reindex(stock.index).ffill(limit=5)
    return pd.DataFrame({"stock": stock, "bond": bond_returns(y)})


def month_table(d):
    """One row per month end and mix: what was known then, and the return of the next month."""
    out = []
    for w in MIXES:
        r = (w / 100 * d.stock + (1 - w / 100) * d.bond) if w < 100 else d.stock
        r = r.dropna()
        g = r.groupby(r.index.to_period("M"))
        m = (1 + r).groupby(r.index.to_period("M")).prod() - 1
        ann = lambda n: np.sqrt(r.pow(2).rolling(n).mean() * 252)
        ew = np.sqrt(r.pow(2).ewm(alpha=.06, adjust=True, min_periods=60).mean() * 252)
        wealth = (1 + r).cumprod()
        x = pd.DataFrame({
            "v5": ann(5), "v21": ann(21), "v63": ann(63), "v252": ann(252), "ewma": ew,
            "down21": np.sqrt(r.clip(upper=0).pow(2).rolling(21).mean() * 252),
            "dd": wealth / wealth.rolling(252).max() - 1,
        })
        x = x.groupby(x.index.to_period("M")).last()
        x["ret"] = m
        x["rv"] = np.sqrt(g.apply(lambda q: (q ** 2).mean()) * 252)
        x["next_ret"], x["next_rv"] = x.ret.shift(-1), x.rv.shift(-1)
        x["mix"] = w
        out.append(x.dropna(subset=["v252"]).rename_axis("month").reset_index())
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    d = daily()
    t = month_table(d)
    t.to_csv(ROOT / "data/months.csv", index=False, float_format="%.8g")
    print(d.dropna().index[[0, -1]], len(t), t[t.mix == 60].month.iloc[[0, -1]].tolist())
    b = d.bond.dropna(); a = (1 + b).groupby(b.index.year).prod() - 1
    print("bond year returns", {y: round(100 * a[y], 1) for y in (1982, 1994, 2008, 2009, 2013, 2022)})
