"""Diagnostic added after the 30 Dec planned run: per month, which timestamp shift (minutes) best lines up AC power with
the clear-sky POA of the 26 Dec geometry (metadata at 2107, assumed tracker at 9068)? A constant shift points to an
hour-label convention; a shift only in summer months points to daylight-saving time in the logger clock.
    .venv/bin/python src/clock_diag.py     # results/clock_diag.json
"""
import json, sys, warnings, numpy as np, pandas as pd, pvlib
sys.path.insert(0, "src")
import pipeline as p, orientation as o
warnings.filterwarnings("ignore")
G = {"2107": dict(kind="fixed", tilt=25, azimuth=180), "9068-inv1": dict(kind="tracker", max_angle=60, backtrack=True, gcr=0.35),
     "9068-inv2": dict(kind="tracker", max_angle=60, backtrack=True, gcr=0.35)}
SHIFTS = list(range(-120, 61, 15))
out = {}
for u in p.UNITS:
    cfg = p.UNITS[u]; TY = cfg["test_year"]; dd = p.load(u); hist = dd[dd.index.year < TY]
    _, clip = p.fit_physics(hist[hist.index.year >= TY - 2])
    d = pd.read_csv(f"data/hourly_{u}.csv.gz", index_col=0, parse_dates=True, usecols=["measured_on", "ac_kw"])
    d = d[~d.index.duplicated()]; d = d[d.index.year.isin(range(TY - 3, TY + 1))].dropna()
    dn = d.index.normalize(); energy = d.ac_kw.groupby(dn).sum()
    top = energy[energy >= energy.groupby(energy.index.to_period("M")).transform(lambda s: s.quantile(0.8))].index
    loc = pvlib.location.Location(cfg["lat"], cfg["lon"], tz=cfg["tz"])
    scores = {}
    for s in SHIFTS:
        t = d.index.tz_localize(cfg["tz"]) + pd.Timedelta(minutes=30 + s)
        sp, cs = loc.get_solarposition(t), loc.get_clearsky(t, model="ineichen")
        x = o.poa(G[u], sp, cs)
        use = (sp.apparent_elevation.values > 0) & (d.ac_kw.values < 0.95 * clip) & np.asarray(dn.isin(top))
        df = pd.DataFrame({"y": d.ac_kw.values[use], "x": x[use], "day": np.asarray(dn[use])})
        c = df.groupby("day").apply(lambda g: g.y.corr(g.x) if len(g) >= 5 else np.nan).dropna()
        scores[s] = c.groupby([c.index.year, c.index.month]).median()
    sc = pd.DataFrame(scores)
    best = sc.idxmax(axis=1)
    out[u] = {f"{y}-{m:02d}": int(v) for (y, m), v in best.items()}
    print(u, " ".join(f"{k}:{v}" for k, v in out[u].items())); sys.stdout.flush()
json.dump(out, open("results/clock_diag.json", "w"), indent=1)
