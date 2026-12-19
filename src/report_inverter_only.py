"""Figure for the 19 Dec follow-up: net event recall (with fault minus no fault) at a 5 h/month budget, with and without irradiance.
    .venv/bin/python src/report_inverter_only.py      # results/inverter_only.png
"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
TYPES = ["inverter_trip", "string_outage", "partial_shading", "soiling", "power_limit"]
runs = [("planned: budget on the whole detector", "results/inverter_only.json"),
        ("post-hoc: budget on the ratio part only", "results/inverter_only_posthoc.json")]
cols = {"irr_rules_budget": "#4c78a8", "ac_rules": "#e39c37"}
names = {"irr_rules_budget": "(a′) rules with irradiance", "ac_rules": "(d) AC power only"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); w = 0.36
for ax, (title, path) in zip(axes, runs):
    res = json.load(open(path))["results"]
    for i, det in enumerate(cols):
        r = res[f"{det} | all units"]; xs = np.arange(len(TYPES)) + (i - 0.5) * w
        net = [r[t]["net_%"] for t in TYPES]; lo = [r[t]["net_%"] - r[t]["net_ci"][0] for t in TYPES]; hi = [r[t]["net_ci"][1] - r[t]["net_%"] for t in TYPES]
        ax.bar(xs, net, w, color=cols[det], yerr=[lo, hi], capsize=2, error_kw={"lw": .8},
               label=f"{names[det]}: {r['false_alarm_hours_per_month']:.1f} false-alarm h/month on the test year")
    ax.set_xticks(range(len(TYPES))); ax.set_xticklabels([t.replace("_", " ") for t in TYPES], fontsize=8.5)
    ax.set_title(title, fontsize=9.5); ax.grid(axis="y", alpha=.3); ax.set_ylim(-5, 105)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
axes[0].set_ylabel("net event recall (%)\nwith fault minus with no fault")
fig.suptitle("Budget 5 flagged h/month, set on the year before the test year; 3 PVDAQ units x 5 seeds; 95% intervals resample unit x seed", fontsize=9)
fig.tight_layout(); fig.savefig("results/inverter_only.png", dpi=160)
