"""Expected power, synthetic fault injection and five detectors (three planned, two added later) on hourly PVDAQ data.

Test year 2022 (2107) or 2021 (9068). Faults are injected into a copy of the test-year AC power series with known
start/end times; the expected-power models never see the injected data.
"""
import json, sys, numpy as np, pandas as pd, lightgbm as lgb, pvlib, rdtools, warnings
warnings.filterwarnings("ignore")
# test year per unit: 9068's POA sensor (pad 2) is only healthy 2019-2021, so it is tested on 2021
UNITS = {"2107": dict(lat=38.996, lon=-122.134, tz="Etc/GMT+8", wind_mph=True, test_year=2022),
         "9068-inv1": dict(lat=40.386, lon=-104.551, tz="Etc/GMT+7", wind_mph=False, test_year=2021),
         "9068-inv2": dict(lat=40.386, lon=-104.551, tz="Etc/GMT+7", wind_mph=False, test_year=2021)}
GAMMA, SEEDS = -0.0035, range(5)
FAULTS = {"inverter_trip": 3, "string_outage": 3, "partial_shading": 3, "soiling": 2, "power_limit": 2}

def load(unit):
    cfg = UNITS[unit]
    d = pd.read_csv(f"data/hourly_{unit}.csv.gz", index_col=0, parse_dates=True)
    d = d[~d.index.duplicated()].asfreq("1h")
    if cfg["wind_mph"]: d["wind"] = d.wind * 0.447
    sp = pvlib.solarposition.get_solarposition(d.index.tz_localize(cfg["tz"]) + pd.Timedelta(minutes=30), cfg["lat"], cfg["lon"])
    d["elev"] = sp.apparent_elevation.values; d["azim"] = sp.azimuth.values
    tc_faiman = pvlib.temperature.faiman(d.poa.clip(lower=0), d.tamb, d.wind.fillna(1).clip(lower=0))
    d["tc"] = np.where(d.tmod.notna(), d.tmod + 3 * d.poa / 1000, tc_faiman)
    d["rel"] = d.poa.clip(lower=0) / 1000 * (1 + GAMMA * (d.tc - 25))
    return d.dropna(subset=["ac_kw", "poa", "tamb"])

def fit_physics(train):
    clip = train.ac_kw.quantile(0.995)
    m = (train.poa > 400) & (train.ac_kw > 0.05 * clip) & (train.ac_kw < 0.95 * clip)
    k = (train.ac_kw[m] / train.rel[m]).median()
    return k, clip

def physics(d, k, clip):
    return np.minimum(k * d.rel, clip)

FEATS = ["phys", "poa", "tamb", "tc", "wind", "elev", "azim", "hour", "doy_s", "doy_c", "dpoa"]
def features(d, k, clip):
    f = d.copy(); f["phys"] = physics(d, k, clip); f["hour"] = f.index.hour
    f["doy_s"] = np.sin(2 * np.pi * f.index.dayofyear / 365.25); f["doy_c"] = np.cos(2 * np.pi * f.index.dayofyear / 365.25)
    f["dpoa"] = f.poa.diff().fillna(0)
    return f

def clean(f, clip):
    """drop obvious outages/curtailment from training data (standard cleaning, not label use)"""
    ok = (f.poa > 50) & ~((f.poa > 200) & (f.ac_kw < 0.5 * f.phys))
    return f[ok]

def inject(test, clip, seed):
    rng = np.random.default_rng(seed)
    y = test.ac_kw.copy(); lab = pd.Series("none", index=test.index); events = []
    days = pd.Series(test.index.normalize().unique()); used = np.zeros(len(days), bool)
    spec = {"inverter_trip": (1, 3), "string_outage": (3, 10), "partial_shading": (14, 14), "soiling": (30, 30), "power_limit": (7, 7)}
    for ftype, n in FAULTS.items():
        for _ in range(n):
            for _try in range(200):
                L = int(rng.integers(spec[ftype][0], spec[ftype][1] + 1)); s = int(rng.integers(0, len(days) - L))
                if not used[max(0, s - 3):s + L + 3].any(): break
            used[s:s + L] = True
            win = (test.index >= days[s]) & (test.index < days[s] + pd.Timedelta(days=L))
            day_on = win & (test.poa > 50)
            before = y.copy()
            if ftype == "inverter_trip":
                y[day_on] = 0.0
            elif ftype == "string_outage":
                y[day_on] *= 1 - rng.uniform(0.08, 0.2)
            elif ftype == "partial_shading":
                mm = day_on & (test.index.hour < 10); y[mm] *= 1 - rng.uniform(0.3, 0.6)
            elif ftype == "soiling":
                frac = (test.index[day_on] - days[s]) / pd.Timedelta(days=L); y[day_on] *= 1 - rng.uniform(0.08, 0.15) * frac
            elif ftype == "power_limit":
                y[day_on] = np.minimum(y[day_on], 0.7 * clip)
            affected = win & ((before - y).abs() > 0.01 * clip)
            lab[affected] = ftype
            events.append({"type": ftype, "start": str(days[s].date()), "days": L, "mask": affected})
    return y, lab, events

def rules(f, y, clip, pr_ref, use_pr=True):
    flag = pd.Series(False, index=f.index)
    day = f.poa > 50
    flag |= day & (f.poa > 200) & (y <= 0.02 * clip)                                   # trip / zero output
    dmax = y.groupby(f.index.normalize()).transform("max")
    plateau = day & (y >= 0.98 * dmax) & (dmax < 0.9 * clip) & (dmax > 0.2 * clip)     # flat top below historic max
    run = plateau.groupby((plateau != plateau.shift()).cumsum()).transform("sum")
    flag |= plateau & (run >= 3)
    ratio = y / (f.rel * pr_ref)                                                       # performance-ratio rule
    low = (f.poa > 300) & (ratio < 0.85)
    if use_pr:
        flag |= low & (low.groupby(f.index.normalize()).transform("sum") >= 3)
    return flag

def persist(x, n=2):
    run = x.groupby((x != x.shift()).cumsum()).transform("sum")
    return x & (run >= n)

def run_unit(unit, no_fault=False):
    """no_fault=True also scores every detector on the untouched test year against the same event windows (a control)."""
    TEST_YEAR = UNITS[unit]["test_year"]
    d = load(unit)
    hist, test = d[d.index.year < TEST_YEAR], d[d.index.year == TEST_YEAR]
    k, clip = fit_physics(hist[hist.index.year >= TEST_YEAR - 2])
    F = features(d, k, clip)
    # walk-forward expected power for each test quarter (train on everything before it)
    pred = pd.Series(np.nan, index=test.index); thr = {}; thr_mad = {}
    for q in range(1, 5):
        qs = pd.Timestamp(f"{TEST_YEAR}-{3 * q - 2:02d}-01"); qe = qs + pd.offsets.QuarterBegin(startingMonth=1)
        tr = clean(F[F.index < qs], clip)
        cal = tr[tr.index >= qs - pd.Timedelta(days=90)]; fit = tr[tr.index < qs - pd.Timedelta(days=90)]
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, verbose=-1).fit(fit[FEATS], fit.ac_kw)
        r = (cal.ac_kw - m.predict(cal[FEATS])) / np.maximum(m.predict(cal[FEATS]), 0.05 * clip)
        thr[q] = float(np.quantile(r, 0.01))
        # robust alternative, added after the first run showed the 1st percentile absorbs real outages
        thr_mad[q] = float(np.median(r) - 4 * 1.4826 * np.median(np.abs(r - np.median(r))))
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, verbose=-1).fit(tr[FEATS], tr.ac_kw)
        idx = test.index[(test.index >= qs) & (test.index < qe)]
        pred[idx] = m.predict(F.loc[idx, FEATS])
    Ft = F.loc[test.index]
    pr_ref = float((clean(F[F.index.year < TEST_YEAR], clip).pipe(lambda t: t[(t.poa > 300) & (t.ac_kw < 0.95 * clip)]).pipe(lambda t: (t.ac_kw / t.rel).median())))
    # expected-power accuracy on the (uninjected) test year, daylight, clean hours
    ev = clean(Ft, clip); ev = ev[ev.poa > 100]
    acc = {"physics_nMAE_%": float(100 * (ev.ac_kw - ev.phys).abs().mean() / ev.ac_kw.mean()),
           "ml_nMAE_%": float(100 * (ev.ac_kw - pred[ev.index]).abs().mean() / ev.ac_kw.mean())}
    qtr = ((test.index.month - 1) // 3 + 1)

    def detectors(y):
        rel_res = (y - pred) / np.maximum(pred, 0.05 * clip)
        mlf = persist((Ft.poa > 50) & (rel_res < pd.Series(qtr, index=test.index).map(thr)), 2)
        mlf_mad = persist((Ft.poa > 50) & (rel_res < pd.Series(qtr, index=test.index).map(thr_mad)), 2)
        trip_or_plateau = rules(Ft, y, clip, pr_ref, use_pr=False)
        return {"rules": rules(Ft, y, clip, pr_ref), "ml_residual": mlf, "hybrid": trip_or_plateau | mlf,
                "ml_residual_mad": mlf_mad, "hybrid_mad": trip_or_plateau | mlf_mad}
    base = {k: v & (Ft.poa > 50) for k, v in detectors(test.ac_kw).items()} if no_fault else {}
    out = []
    for seed in SEEDS:
        y, lab, events = inject(test, clip, seed)
        for name, fl in detectors(y).items():
            daylight = Ft.poa > 50
            fl = fl & daylight
            prec = float((lab[fl] != "none").mean()) if fl.any() else float("nan")
            fa_per_month = float((fl & (lab == "none")).sum() / 12)
            for e in events:
                out.append({"unit": unit, "seed": seed, "detector": name, "type": e["type"],
                            "detected": bool((fl & e["mask"]).sum() >= 2),
                            "hour_recall": float((fl & e["mask"]).sum() / max(e["mask"].sum(), 1)),
                            "precision": prec, "false_alarm_hours_per_month": fa_per_month,
                            **({"detected_no_fault": bool((base[name] & e["mask"]).sum() >= 2)} if no_fault else {})})
    # RdTools year-on-year degradation with the fixed physics model as expected power
    deg = {}
    try:
        idx = d.index.tz_localize(UNITS[unit]["tz"])
        reg = lambda v: pd.Series(v, idx).asfreq("1h")          # RdTools needs a regular time index
        pv = reg(d.ac_kw.values); exp = reg(np.minimum(k * d.rel, 1e9).values); poa = reg(d.poa.values)
        norm, insol = rdtools.normalize_with_expected_power(pv, exp, poa)
        mask = rdtools.normalized_filter(norm) & rdtools.poa_filter(poa) & (pv < 0.95 * clip) & (pv > 0.02 * clip)
        daily = rdtools.aggregation_insol(norm[mask], insol[mask], frequency="D")
        rd, ci, info = rdtools.degradation_year_on_year(daily.dropna())
        deg = {"rd_%_per_yr": float(rd), "ci": [float(ci[0]), float(ci[1])], "years": f"{d.index.min().date()}..{d.index.max().date()}"}
    except Exception as ex:
        deg = {"error": str(ex)[:200]}
    return out, {"unit": unit, "test_year": TEST_YEAR, "k": float(k), "clip_kw": float(clip), "thr": thr, "thr_mad": thr_mad, **acc, "degradation": deg}

if __name__ == "__main__":
    allr, meta = [], []
    for u in UNITS:
        r, m = run_unit(u); allr += r; meta.append(m); print(json.dumps(m)); sys.stdout.flush()
    pd.DataFrame(allr).to_csv("results/detections.csv", index=False)
    json.dump(meta, open("results/units.json", "w"), indent=1)
