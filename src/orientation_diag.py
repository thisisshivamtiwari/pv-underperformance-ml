"""Diagnostic added after the 30 Dec planned run (not part of the plan): why does 2107 recover as 20/250 when the
metadata says 25/180? (1) Fit the same candidates to the site's MEASURED plane-of-array sensor on the same days
(read here only to diagnose; the detector never reads it). (2) Refit AC power with the timestamps shifted by
-60..+60 minutes, in case the logger's hour label is not the hour start.
    .venv/bin/python src/orientation_diag.py     # results/orientation_diag.json
"""
import json, sys, warnings, numpy as np, pandas as pd, pvlib
sys.path.insert(0, "src")
import pipeline as p, orientation as o
warnings.filterwarnings("ignore")

def best(unit, clip, col, shift_min):
    cfg = p.UNITS[unit]; CY = cfg["test_year"] - 1; years = [CY - 2, CY - 1]
    d = pd.read_csv(f"data/hourly_{unit}.csv.gz", index_col=0, parse_dates=True, usecols=["measured_on", "ac_kw", "poa"])
    d = d[~d.index.duplicated()]; d = d[d.index.year.isin(years)].dropna(subset=["ac_kw", col])
    t = d.index.tz_localize(cfg["tz"]) + pd.Timedelta(minutes=30 + shift_min)
    loc = pvlib.location.Location(cfg["lat"], cfg["lon"], tz=cfg["tz"])
    sp, cs = loc.get_solarposition(t), loc.get_clearsky(t, model="ineichen")
    dn = d.index.normalize(); energy = d.ac_kw.groupby(dn).sum()      # same day choice as the planned fit (AC energy)
    top = energy[energy >= energy.groupby(energy.index.to_period("M")).transform(lambda s: s.quantile(0.8))].index
    use = (sp.apparent_elevation.values > 0) & (d.ac_kw.values < 0.95 * clip) & np.asarray(dn.isin(top))
    y, days = d[col].values[use], np.asarray(dn[use]); groups = pd.Series(np.arange(len(y))).groupby(days).indices
    rows = []
    for g in o.candidates():
        x = o.poa(g, sp, cs)[use]
        c = [np.corrcoef(y[ix], x[ix])[0, 1] for ix in groups.values() if len(ix) >= 5 and y[ix].std() > 0 and x[ix].std() > 0]
        rows.append({**g, "score": round(float(np.median(c)), 4)})
    rows.sort(key=lambda r: -r["score"])
    meta = {"kind": "fixed", "tilt": 25, "azimuth": 180}
    return {"best": rows[0], "metadata_geometry_score": next((r["score"] for r in rows if all(r.get(k) == v for k, v in meta.items())), None)}

if __name__ == "__main__":
    out = {}
    for u in p.UNITS:
        TY = p.UNITS[u]["test_year"]; dd = p.load(u); hist = dd[dd.index.year < TY]
        _, clip = p.fit_physics(hist[hist.index.year >= TY - 2])
        out[u] = {"measured_poa_sensor": best(u, clip, "poa", 0),
                  "ac_time_shift": {str(s): best(u, clip, "ac_kw", s) for s in (-60, -30, 30, 60)}}
        print(u, json.dumps(out[u])); sys.stdout.flush()
    json.dump(out, open("results/orientation_diag.json", "w"), indent=1)
