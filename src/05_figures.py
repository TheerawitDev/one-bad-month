import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from build_data import ROOT
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": MUTE, "xtick.color": MUTE,
    "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white"})
T = json.load(open(ROOT / "outputs/02_test.json")); (ROOT / "figures").mkdir(exist_ok=True)

f, ax = plt.subplots(figsize=(7.2, 3.6)); x = np.arange(3); st = ["calm", "normal", "rough"]
for k, c, o, lab in (("history", ORANGE, -.19, "usual answer (all past months)"), ("gbm", BLUE, .19, "model")):
    v = [T["methods"][k]["state"][s] for s in st]; ax.bar(x + o, v, .36, color=c, label=lab)
    for a, b in zip(x + o, v): ax.text(a, b - .35, f"{b:.1f}%", ha="center", va="top", color="white", weight="semibold")
ax.axhline(5, color=INK, lw=1, ls=(0, (4, 3))); ax.text(1.42, 5.25, "1 in 20", color=MUTE, fontsize=9)
ax.set_xticks(x, [f"after {s} markets\n({T['state_months'][s]:.0f} months)" for s in st]); ax.set_ylim(0, 18); ax.grid(axis="x", visible=False)
ax.set_ylabel("months worse than stated (%)"); ax.legend(loc="upper left"); f.tight_layout(); f.savefig(ROOT / "figures/surprises.png")

s = pd.read_csv(ROOT / "outputs/forecasts.csv"); s = s[s.mix == 60]; d = pd.PeriodIndex(s.month, freq="M").to_timestamp()
f, ax = plt.subplots(figsize=(7.2, 3.4)); ax.bar(d, s.next_ret * 100, width=24, color="#c9c9c9", label="actual return")
ax.plot(d, s.history * 100, color=ORANGE, lw=2, label="usual answer"); ax.plot(d, s.gbm * 100, color=BLUE, lw=1.6, label="model")
ax.set_ylabel("monthly return, 60% stocks (%)"); ax.legend(ncol=3, loc="upper left", fontsize=9); ax.set_ylim(-15.5, 12); ax.grid(axis="x", visible=False)
f.tight_layout(); f.savefig(ROOT / "figures/timeline.png")

f = plt.figure(figsize=(9, 6)); f.text(.06, .87, "One Bad Month", fontsize=33, weight="bold", color=INK)
f.text(.06, .80, "How much could your savings lose in the worst month out of twenty?", fontsize=15, color=MUTE)
ax = f.add_axes([.06, .06, .88, .66]); ax.bar(d, s.next_ret * 100, width=24, color="#cfcfcf"); ax.plot(d, s.history * 100, color=ORANGE, lw=3); ax.plot(d, s.gbm * 100, color=BLUE, lw=2.4); ax.axis("off")
f.savefig(ROOT / "figures/cover.png")
