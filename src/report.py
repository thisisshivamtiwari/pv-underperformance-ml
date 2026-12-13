import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("results/detections.csv"); units = json.load(open("results/units.json"))
TYPES = ["inverter_trip", "string_outage", "partial_shading", "soiling", "power_limit"]; DETS = ["rules", "ml_residual", "hybrid", "ml_residual_mad", "hybrid_mad"]
rec = d.groupby(["detector", "type"]).detected.mean().unstack()[TYPES].loc[DETS] * 100
hrec = d.groupby(["detector", "type"]).hour_recall.mean().unstack()[TYPES].loc[DETS] * 100
per_run = d.drop_duplicates(["unit", "seed", "detector"])
prec = per_run.groupby("detector").precision.mean().loc[DETS] * 100
fa = per_run.groupby("detector").false_alarm_hours_per_month.mean().loc[DETS]
rec_unit = d.groupby(["unit", "detector", "type"]).detected.mean().unstack()[TYPES] * 100
n_events = d.groupby(["detector", "type"]).size().unstack()[TYPES].loc[DETS]
summary = {"event_recall_%": rec.round(1).to_dict(orient="index"), "hour_recall_%": hrec.round(1).to_dict(orient="index"),
           "precision_%": prec.round(1).to_dict(), "false_alarm_hours_per_month": fa.round(1).to_dict(),
           "events_per_type": n_events.iloc[0].to_dict(), "units": units}
json.dump(summary, open("results/summary.json", "w"), indent=1)
print("event recall %\n", rec.round(1).to_string()); print("hour recall %\n", hrec.round(1).to_string())
print("precision %", prec.round(1).to_dict()); print("false alarm h/month", fa.round(1).to_dict())
print(rec_unit.round(0).to_string())
for u in units: print(u["unit"], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in u.items() if k not in ("thr",)})
fig, ax = plt.subplots(figsize=(9.5, 5.4)); w = 0.16
cols = {"rules": "#9aa5b1", "ml_residual": "#9ecae1", "hybrid": "#4c78a8", "ml_residual_mad": "#c7e9c0", "hybrid_mad": "#2e7d32"}
for i, det in enumerate(DETS):
    xs = np.arange(len(TYPES)) + (i - 2) * w
    ax.bar(xs, rec.loc[det], w, color=cols[det], label=f"{det.replace('_', ' ')} (precision {prec[det]:.0f}%, {fa[det]:.0f} false-alarm h/month)")
ax.set_xticks(range(len(TYPES))); ax.set_xticklabels([t.replace("_", " ") for t in TYPES])
ax.set_ylabel("injected events detected (%)"); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
ax.set_title(f"Injected faults, 3 PVDAQ units x 5 seeds ({int(n_events.iloc[0].sum())} events per detector)", fontsize=10)
fig.tight_layout(); fig.savefig("results/recall_by_fault.png", dpi=160)
