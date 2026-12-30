"""Figure for the 30 Dec follow-up 3: best timestamp shift per month (results/clock_diag.json) -> results/clock_shift.png"""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
d = json.load(open("results/clock_diag.json"))
fig, ax = plt.subplots(figsize=(9, 3.4))
for u, v in d.items():
    s = pd.Series(v); s.index = pd.to_datetime(s.index)
    ax.plot(s.index, s.values, marker="o", ms=3, lw=1, label=u)
ax.axhline(0, color="grey", lw=0.6); ax.axhline(-60, color="grey", lw=0.6, ls="--")
ax.set_ylabel("best shift (minutes)"); ax.set_title("Timestamp shift that best lines AC power up with the clear-sky model, by month")
ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig("results/clock_shift.png", dpi=130)
