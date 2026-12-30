"""30 Dec follow-up 3: recover each unit's array geometry from its own AC power (no metadata, no sensor).

Reads only AC power, timestamps and the site location, from the two years before the calibration year.
Candidates: fixed tilt 0-60 (step 5) x azimuth 90-270 (step 10); horizontal N-S single-axis trackers with
max rotation 30/45/60, backtracking on/off, GCR 0.35/0.5/0.7. Days: per month, the top 20% by AC energy.
Hours: sun above 0 degrees, power under 95% of clip. Score: median per-day correlation of hourly AC power with
the candidate's clear-sky POA (Ineichen, isotropic). Plan: README, "Follow-up 3 (30 Dec 2026)".
    .venv/bin/python src/orientation.py      # results/orientation.json
"""
import json, sys, warnings, numpy as np, pandas as pd, pvlib
sys.path.insert(0, "src")
import pipeline as p
warnings.filterwarnings("ignore")
# --clock-dst (post hoc, 30 Dec): read the timestamps as local clock time with daylight saving (see clock_diag.py)
CLOCK_DST = "--clock-dst" in sys.argv
LOCAL = {"2107": "America/Los_Angeles", "9068-inv1": "America/Denver", "9068-inv2": "America/Denver"}

def candidates():
    for tilt in range(0, 61, 5):
        for az in range(90, 271, 10):
            if tilt == 0 and az != 180: continue          # flat: azimuth does not matter
            yield dict(kind="fixed", tilt=tilt, azimuth=az)
    for ma in (30, 45, 60):
        for bt in (False, True):
            for gcr in ((0.35, 0.5, 0.7) if bt else (0.35,)):   # without backtracking, GCR does not change the angle
                yield dict(kind="tracker", max_angle=ma, backtrack=bt, gcr=gcr)

def poa(g, sp, cs):
    if g["kind"] == "fixed":
        tilt, azim = g["tilt"], g["azimuth"]
    else:
        tr = pvlib.tracking.singleaxis(sp.apparent_zenith, sp.azimuth, axis_tilt=0, axis_azimuth=180,
                                       max_angle=g["max_angle"], backtrack=g["backtrack"], gcr=g["gcr"])
        tilt, azim = tr.surface_tilt.fillna(0), tr.surface_azimuth.fillna(180)
    return pvlib.irradiance.get_total_irradiance(tilt, azim, sp.apparent_zenith, sp.azimuth, cs.dni, cs.ghi, cs.dhi,
                                                 model="isotropic").poa_global.fillna(0).values

def fit(unit, clip):
    cfg = p.UNITS[unit]; CY = cfg["test_year"] - 1; years = [CY - 2, CY - 1]
    d = pd.read_csv(f"data/hourly_{unit}.csv.gz", index_col=0, parse_dates=True, usecols=["measured_on", "ac_kw"])
    d = d[~d.index.duplicated()]
    d = d[d.index.year.isin(years)].dropna()
    t = (d.index.tz_localize(LOCAL[unit], ambiguous=False, nonexistent="shift_forward").tz_convert(cfg["tz"]) if CLOCK_DST
         else d.index.tz_localize(cfg["tz"])) + pd.Timedelta(minutes=30)
    loc = pvlib.location.Location(cfg["lat"], cfg["lon"], tz=cfg["tz"])
    sp, cs = loc.get_solarposition(t), loc.get_clearsky(t, model="ineichen")
    dn = d.index.normalize()
    energy = d.ac_kw.groupby(dn).sum()
    top = energy[energy >= energy.groupby(energy.index.to_period("M")).transform(lambda s: s.quantile(0.8))].index
    use = (sp.apparent_elevation.values > 0) & (d.ac_kw.values < 0.95 * clip) & np.asarray(dn.isin(top))
    y, days = d.ac_kw.values[use], np.asarray(dn[use])
    groups = pd.Series(np.arange(len(y))).groupby(days).indices
    rows = []
    for g in candidates():
        x = poa(g, sp, cs)[use]
        cors = [np.corrcoef(y[ix], x[ix])[0, 1] for ix in groups.values() if len(ix) >= 5 and y[ix].std() > 0 and x[ix].std() > 0]
        rows.append({**g, "score": float(np.median(cors)), "days": len(cors)})
    rows.sort(key=lambda r: -r["score"])
    return rows, {"years": years, "top_days": int(len(top)), "hours": int(use.sum())}

if __name__ == "__main__":
    out = {}
    for u in p.UNITS:
        TY = p.UNITS[u]["test_year"]; dd = p.load(u)
        hist = dd[dd.index.year < TY]
        _, clip = p.fit_physics(hist[hist.index.year >= TY - 2])     # same clip as pipeline.py / inverter_only.py
        rows, info = fit(u, clip)
        best_fixed = next(r for r in rows if r["kind"] == "fixed"); best_tr = next(r for r in rows if r["kind"] == "tracker")
        out[u] = {"best": rows[0], "best_fixed": best_fixed, "best_tracker": best_tr, "top5": rows[:5], **info}
        print(u, json.dumps(out[u]["best"]), "| fixed", best_fixed["tilt"], best_fixed["azimuth"], round(best_fixed["score"], 4),
              "| tracker", best_tr["max_angle"], best_tr["backtrack"], best_tr["gcr"], round(best_tr["score"], 4)); sys.stdout.flush()
    json.dump(out, open("results/orientation_clockfix.json" if CLOCK_DST else "results/orientation.json", "w"), indent=1)
