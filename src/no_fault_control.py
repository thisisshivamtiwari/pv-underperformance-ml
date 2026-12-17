"""Control for the event recall table: score every detector on the untouched test year, against the same event windows.
No fault was added there, so any "catch" is an accident (a real fault, a cloudy spell, a sensor quirk).
Also checks that the decisions with faults match the committed results/detections.csv exactly.
    .venv/bin/python src/no_fault_control.py     # writes results/no_fault_control.json
"""
import json, sys, pandas as pd
sys.path.insert(0, "src")
import pipeline as p

TYPES = ["inverter_trip", "string_outage", "partial_shading", "soiling", "power_limit"]
DETS = ["rules", "ml_residual", "hybrid", "ml_residual_mad", "hybrid_mad"]
rows = []
for u in p.UNITS:
    rows += p.run_unit(u, no_fault=True)[0]
d = pd.DataFrame(rows)
keys = ["unit", "seed", "detector", "type"]
old = pd.read_csv("results/detections.csv")
same = (d.sort_values(keys).detected.values == old.sort_values(keys).detected.values).all() and len(d) == len(old)
g = d.groupby(["detector", "type"])
out = {"reproduces_committed_decisions": bool(same), "events_per_detector": int(len(d) / len(DETS)),
       "with_fault_%": (g.detected.mean().unstack()[TYPES].loc[DETS] * 100).round(1).to_dict(orient="index"),
       "no_fault_%": (g.detected_no_fault.mean().unstack()[TYPES].loc[DETS] * 100).round(1).to_dict(orient="index")}
json.dump(out, open("results/no_fault_control.json", "w"), indent=1)
print(json.dumps(out, indent=1))
