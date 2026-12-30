"""19 Dec follow-up: detectors that read only AC power, the timestamp and the site location (no irradiance, temperature or wind).

Same injected faults, seeds, event windows and test years as pipeline.py. Every threshold is chosen on the year before the
test year (no injection) as the most sensitive value that flags at most BUDGET daylight hours a month. The test year never
picks a threshold. Plan and predictions: README, "Follow-up (19 Dec 2026)".
    .venv/bin/python src/inverter_only.py      # results/inverter_only.csv, results/inverter_only.json
"""
import json, sys, numpy as np, pandas as pd, pvlib, warnings
sys.path.insert(0, "src")
import pipeline as p
warnings.filterwarnings("ignore")
BUDGET, GRID = 5.0, np.round(np.arange(0.50, 0.995, 0.01), 2)
PEER = {"9068-inv1": "9068-inv2", "9068-inv2": "9068-inv1"}
TYPES = ["inverter_trip", "string_outage", "partial_shading", "soiling", "power_limit"]

CLOCK_DST = "--clock-dst" in sys.argv   # 30 Dec diagnostic (post hoc): the logger clock follows daylight saving (clock_diag.py)
LOCAL = {"2107": "America/Los_Angeles", "9068-inv1": "America/Denver", "9068-inv2": "America/Denver"}

def localize(unit, idx):
    """hour-start labels -> true times; with --clock-dst the labels are read as local clock time (summer time in Mar-Nov)"""
    if CLOCK_DST:
        return idx.tz_localize(LOCAL[unit], ambiguous=False, nonexistent="shift_forward").tz_convert(p.UNITS[unit]["tz"])
    return idx.tz_localize(p.UNITS[unit]["tz"])

def raw(unit):
    """AC power and sun elevation only; no weather columns are read further down"""
    cfg = p.UNITS[unit]
    d = pd.read_csv(f"data/hourly_{unit}.csv.gz", index_col=0, parse_dates=True, usecols=["measured_on", "ac_kw"])
    d = d[~d.index.duplicated()].asfreq("1h")
    sp = pvlib.solarposition.get_solarposition(localize(unit, d.index) + pd.Timedelta(minutes=30), cfg["lat"], cfg["lon"])
    return pd.DataFrame({"ac": d.ac_kw, "elev": sp.apparent_elevation.values}, index=d.index)

def envelope(r, years, idx, q=0.9, half=10):
    """expected clear-day output per hour: q-quantile of the unit's own output at that hour, within +-half days, in `years`"""
    src = r[r.index.year.isin(years)].dropna(subset=["ac"])
    sd, sh = src.index.dayofyear.values, src.index.hour.values
    table = np.full((367, 24), np.nan)
    for t in range(1, 367):
        dist = np.abs(sd - t); dist = np.minimum(dist, 366 - dist)
        s = pd.Series(src.ac.values[dist <= half]).groupby(sh[dist <= half]).quantile(q)
        table[t, s.index.values] = s.values
    return pd.Series(table[idx.dayofyear, idx.hour], index=idx)

def plateau(y, day, clip):
    """flat top below the historic maximum for 3+ hours (pipeline.rules, with the sun-elevation daylight mask)"""
    dmax = y.groupby(y.index.normalize()).transform("max")
    pl = day & (y >= 0.98 * dmax) & (dmax < 0.9 * clip) & (dmax > 0.2 * clip)
    run = pl.groupby((pl != pl.shift()).cumsum()).transform("sum")
    return pl & (run >= 3)

def day_stats(y, env, elev, clip):
    """per day: clear-looking afternoon?, afternoon ratio R, morning ratio M relative to R"""
    ratio, dn, h = y / env, y.index.normalize(), y.index.hour
    base = (env > 0.05 * clip) & y.notna()
    aft, mor = base & (elev > 15) & (h >= 12), base & (elev > 10) & (h < 10)
    mor_med = ratio[mor].groupby(dn[mor]).agg(["median", "count"])
    rows = {}
    for day, ix in ratio[aft].groupby(dn[aft]).groups.items():
        if len(ix) < 3: continue
        a, ya, e = ratio[ix], y[ix], env[ix]
        c = np.corrcoef(ya, e)[0, 1] if ya.std() > 0 else 0.0
        R = float(a.median())
        clear = (c >= 0.98) and (a.std() / max(a.mean(), 1e-6) <= 0.08) and R > 0
        M = mor_med.loc[day, "median"] / R if day in mor_med.index and mor_med.loc[day, "count"] >= 2 and R > 0 else np.nan
        rows[day] = {"clear": bool(clear), "R": R, "M": float(M)}
    return pd.DataFrame.from_dict(rows, orient="index")

def persistent_days(st, col, thr, window=3):
    """clear-looking days below thr that have another clear-looking day below thr within +-window days"""
    low = st.index[st.clear & (st[col] < thr)]
    if len(low) < 2: return set()
    days = np.array(sorted(low)); out = set()
    for i, d in enumerate(days):
        near = [e for e in days if e != d and abs((e - d).days) <= window]
        if near: out.add(d)
    return out

def ac_rules(y, ctx, thr, ratio_only=False):
    """(d) trip + flat top + clear-day afternoon/morning ratio; thr=None switches the ratio part off"""
    day = ctx["elev"] > 5
    awake = ((ctx["cs_poa"] > 200) & (ctx["elev"] > 15)) if BOTH_GATES else (ctx["cs_poa"] > 200) if POA_GATE else (ctx["env"] > 0.2 * ctx["clip"]) if TRIP_ENV else (ctx["elev"] > 15)
    fl = awake & (y <= 0.02 * ctx["clip"]) | plateau(y, day, ctx["clip"])
    if ratio_only: fl = pd.Series(False, index=y.index)
    if thr is not None:
        if ctx.get("_st", (None,))[0] is not y:          # day stats depend on y only, not on thr
            ctx["_st"] = (y, day_stats(y, ctx["env"], ctx["elev"], ctx["clip"]))
        st = ctx["_st"][1]
        dn = y.index.normalize()
        fl |= day & dn.isin(list(persistent_days(st, "R", thr)))
        fl |= day & (y.index.hour < 10) & dn.isin(list(persistent_days(st.dropna(subset=["M"]), "M", thr)))
    return fl & day

def peer_rule(y, ctx, thr):
    """(e) hourly ratio to the sister inverter, over its per-hour median in the baseline year, below thr for 2+ hours"""
    pr = ctx["peer"]; ok = (ctx["elev"] > 15) & (pr > 0.05 * ctx["clip"]) & y.notna()
    q = (y / pr) / pd.Series(y.index.hour, index=y.index).map(ctx["peer_base"])
    return p.persist((ok & (q < thr)).fillna(False), 2)

def irr_rules(y, F, clip, pr_ref, thr, ratio_only=False):
    """(a') pipeline.rules with the performance-ratio threshold as a parameter (0.85 reproduces pipeline.rules)"""
    flag = pd.Series(False, index=F.index); day = F.poa > 50
    if not ratio_only:
        flag |= day & (F.poa > 200) & (y <= 0.02 * clip)
        flag |= plateau(y, day, clip)
    low = (F.poa > 300) & (y / (F.rel * pr_ref) < thr)
    flag |= low & (low.groupby(F.index.normalize()).transform("sum") >= 3)
    return flag & day

def calibrate(fn, y, daylight):
    """most sensitive threshold on GRID that flags <= BUDGET daylight hours a month on an uninjected year"""
    months = daylight.index.normalize().nunique() / 30.44
    rate = lambda t: float((fn(y, t) & daylight).sum() / months)
    best = None
    for t in GRID:                      # flags grow with t, so keep the largest t inside the budget
        if rate(t) <= BUDGET: best = float(t)
        else: break
    return best, rate(best)

def peer_base(r, rp, year, clip):
    m = r.index.year == year
    ok = (r.elev[m] > 15) & (rp.ac[m] > 0.05 * clip) & r.ac[m].notna()
    rr = (r.ac[m] / rp.ac[m])[ok]
    return rr.groupby(rr.index.hour).median()

POSTHOC = "--posthoc" in sys.argv     # added after the planned run: budget applies to the ratio part alone (README)
# diagnostic added after the planned run: the trip rule fires only where the unit's own envelope says it normally makes
# >20% of capacity (sun elevation alone counts hours when the sun is up but behind a fixed array, or trackers are stowed)
TRIP_ENV = "--trip-env" in sys.argv
# 26 Dec follow-up 2 (plan in README, written before running): the trip rule fires only where the modelled clear-sky
# irradiance on the array is above 200 W/m2. Computed from location, time and geometry; nothing measured on site.
POA_GATE = "--poa-gate" in sys.argv
GEOM = {"2107": dict(kind="fixed", tilt=25, azimuth=180),                                  # PVDAQ metadata
        "9068-inv1": dict(kind="tracker", max_angle=60, gcr=0.35), "9068-inv2": dict(kind="tracker", max_angle=60, gcr=0.35)}  # assumed
# 30 Dec follow-up 3 (plan in README, written before running): geometry recovered from AC power by src/orientation.py,
# and/or "both gates" (sun above 15 degrees AND clear-sky POA above 200 W/m2)
GEOM_RECOVERED = "--geom-recovered" in sys.argv
BOTH_GATES = "--both-gates" in sys.argv
POA_GATE = POA_GATE or BOTH_GATES
if GEOM_RECOVERED:
    GEOM = {u: v["best"] for u, v in json.load(open("results/orientation_clockfix.json" if "--clock-dst" in sys.argv else "results/orientation.json")).items()}

def clearsky_poa(unit, idx):
    """modelled clear-sky plane-of-array irradiance (Ineichen, isotropic sky) at the middle of each hour"""
    cfg, g = p.UNITS[unit], GEOM[unit]
    t = localize(unit, idx) + pd.Timedelta(minutes=30)
    loc = pvlib.location.Location(cfg["lat"], cfg["lon"], tz=cfg["tz"])
    sp, cs = loc.get_solarposition(t), loc.get_clearsky(t, model="ineichen")
    if g["kind"] == "fixed":
        tilt, azim = g["tilt"], g["azimuth"]
    else:
        tr = pvlib.tracking.singleaxis(sp.apparent_zenith, sp.azimuth, axis_tilt=0, axis_azimuth=180, max_angle=g["max_angle"],
                                       backtrack=g.get("backtrack", True), gcr=g["gcr"])
        tilt, azim = tr.surface_tilt.fillna(0), tr.surface_azimuth.fillna(180)
    poa = pvlib.irradiance.get_total_irradiance(tilt, azim, sp.apparent_zenith, sp.azimuth, cs.dni, cs.ghi, cs.dhi, model="isotropic")
    return pd.Series(poa.poa_global.fillna(0).values, index=idx)

def run_unit(unit):
    TY = p.UNITS[unit]["test_year"]; CY = TY - 1
    d = p.load(unit)
    hist, test = d[d.index.year < TY], d[d.index.year == TY]
    k, clip = p.fit_physics(hist[hist.index.year >= TY - 2])     # same clip as pipeline.py, so the injected events are identical
    r = raw(unit)
    # calibration year: envelope from the two years before it; test year: from the two years before the test year
    cal = r[(r.index.year == CY) & r.ac.notna()]
    ctx_c = {"elev": cal.elev, "clip": clip, "env": envelope(r, [CY - 2, CY - 1], cal.index)}
    ctx_t = {"elev": r.elev[test.index], "clip": clip, "env": envelope(r, [TY - 2, TY - 1], test.index)}
    if POA_GATE:
        ctx_c["cs_poa"], ctx_t["cs_poa"] = clearsky_poa(unit, cal.index), clearsky_poa(unit, test.index)
    dets, thr, cal_rate = {}, {}, {}
    def _d(y, t, ctx=ctx_c): return ac_rules(y, ctx, t, ratio_only=POSTHOC)
    thr["ac_rules"], cal_rate["ac_rules"] = calibrate(_d, cal.ac, cal.elev > 5)
    dets["ac_rules"] = lambda y: ac_rules(y, ctx_t, thr["ac_rules"])
    if unit in PEER:
        rp = raw(PEER[unit])
        ctx_c.update(peer=rp.ac[cal.index], peer_base=peer_base(r, rp, CY - 1, clip))
        ctx_t.update(peer=rp.ac[test.index], peer_base=peer_base(r, rp, CY, clip))
        def _e(y, t, ctx=ctx_c): return peer_rule(y, ctx, t) if t is not None else pd.Series(False, index=y.index)
        thr["peer_ratio"], cal_rate["peer_ratio"] = calibrate(_e, cal.ac, cal.elev > 5)
        dets["peer_ratio"] = lambda y: peer_rule(y, ctx_t, thr["peer_ratio"]) & (ctx_t["elev"] > 5)
        dets["ac_rules+peer"] = lambda y: dets["ac_rules"](y) | dets["peer_ratio"](y)
    # (a') irradiance rules: performance-ratio threshold from the same budget on the same calibration year
    F = p.features(d, k, clip); Fc, Ft = F[F.index.year == CY], F.loc[test.index]
    ref = lambda t: p.clean(t, clip).pipe(lambda u: u[(u.poa > 300) & (u.ac_kw < 0.95 * clip)]).pipe(lambda u: float((u.ac_kw / u.rel).median()))
    pr_c, pr_t = ref(F[F.index.year < CY]), ref(F[F.index.year < TY])
    assert irr_rules(test.ac_kw, Ft, clip, pr_t, 0.85).equals(p.rules(Ft, test.ac_kw, clip, pr_t) & (Ft.poa > 50))
    def _a(y, t): return irr_rules(y, Fc, clip, pr_c, t if t is not None else 0.0, ratio_only=POSTHOC)
    thr["irr_rules_budget"], cal_rate["irr_rules_budget"] = calibrate(_a, Fc.ac_kw, Fc.poa > 50)
    dets["irr_rules_budget"] = lambda y: irr_rules(y, Ft, clip, pr_t, thr["irr_rules_budget"] or 0.0)

    base = {n: f(test.ac_kw) for n, f in dets.items()}
    out = []
    for seed in p.SEEDS:
        y, lab, events = p.inject(test, clip, seed)
        for name, f in dets.items():
            fl = f(y)
            fa = float((fl & (lab == "none")).sum() / 12)
            for e in events:
                out.append({"unit": unit, "seed": seed, "detector": name, "type": e["type"],
                            "detected": bool((fl & e["mask"]).sum() >= 2), "detected_no_fault": bool((base[name] & e["mask"]).sum() >= 2),
                            "hour_recall": float((fl & e["mask"]).sum() / max(e["mask"].sum(), 1)),
                            "false_alarm_hours_per_month": fa})
    meta = {"unit": unit, "posthoc_ratio_part_only_budget": POSTHOC, "trip_uses_envelope": TRIP_ENV, "trip_uses_clear_sky_poa": POA_GATE, "test_year": TY, "calibration_year": CY, "clip_kw": float(clip), "threshold": thr,
            "calibration_flags_per_month": cal_rate,
            "test_year_flags_per_month_no_injection": {n: float(b.sum() / 12) for n, b in base.items()}}
    if BOTH_GATES or GEOM_RECOVERED or CLOCK_DST:
        meta.update(clock_dst=CLOCK_DST, trip_uses_both_gates=BOTH_GATES, geometry=GEOM[unit], geometry_recovered=GEOM_RECOVERED)
    if POA_GATE:   # trip rule alone on the uninjected test year, old gate vs new; measured POA is read here only to diagnose
        y0, poa = test.ac_kw, d.poa[test.index]
        for name, aw in (("sun_above_15", ctx_t["elev"] > 15), ("clear_sky_poa_200", ctx_t["cs_poa"] > 200),
                         ("both_gates", (ctx_t["cs_poa"] > 200) & (ctx_t["elev"] > 15))):
            trip = aw & (y0 <= 0.02 * clip) & (ctx_t["elev"] > 5)
            meta.setdefault("trip_only_test_year", {})[name] = {
                "flags_per_month": round(float(trip.sum() / 12), 2),
                "share_measured_poa_below_50_%": round(100 * float((poa[trip] < 50).mean()), 1) if trip.any() else None}
    return out, meta

def cluster_ci(g, col, n=2000, seed=0):
    """95% bootstrap interval, resampling (unit, seed) cells: events in one cell share a test year and are not independent"""
    rng = np.random.default_rng(seed); cells = g.groupby(["unit", "seed"])[col].agg(["sum", "count"]).values
    s = [cells[i].sum(0) for i in rng.integers(0, len(cells), (n, len(cells)))]
    v = np.array([a[0] / a[1] for a in s]) * 100
    return [round(float(np.percentile(v, 2.5)), 1), round(float(np.percentile(v, 97.5)), 1)]

if __name__ == "__main__":
    rows, meta = [], []
    for u in p.UNITS:
        r_, m = run_unit(u); rows += r_; meta.append(m); print(json.dumps(m)); sys.stdout.flush()
    d = pd.DataFrame(rows); d["net"] = d.detected.astype(int) - d.detected_no_fault.astype(int)
    tag = ("_posthoc" if POSTHOC else "") + ("_tripenv" if TRIP_ENV else "") + ("_bothgates" if BOTH_GATES else "_poagate" if POA_GATE else "") + ("_recovered" if GEOM_RECOVERED else "") + ("_clockdst" if CLOCK_DST else "")
    d.to_csv(f"results/inverter_only{tag}.csv", index=False)
    DETS = ["irr_rules_budget", "ac_rules", "peer_ratio", "ac_rules+peer"]
    res = {}
    for det in DETS:
        for scope, sub in (("all units", d[d.detector == det]), ("9068 only", d[(d.detector == det) & d.unit.str.startswith("9068")])):
            if sub.empty or (det.startswith("peer") or "+peer" in det) and scope == "all units": continue
            for t in TYPES:
                g = sub[sub.type == t]
                res.setdefault(f"{det} | {scope}", {})[t] = {
                    "with_fault_%": round(100 * g.detected.mean(), 1), "no_fault_%": round(100 * g.detected_no_fault.mean(), 1),
                    "net_%": round(100 * g.net.mean(), 1), "net_ci": cluster_ci(g, "net"),
                    "hour_recall_%": round(100 * g.hour_recall.mean(), 1), "events": int(len(g))}
            res[f"{det} | {scope}"]["false_alarm_hours_per_month"] = round(float(sub.drop_duplicates(["unit", "seed"]).false_alarm_hours_per_month.mean()), 1)
    json.dump({"budget_hours_per_month": BUDGET, "results": res, "units": meta}, open(f"results/inverter_only{tag}.json", "w"), indent=1)
    for k_, v in res.items():
        print(k_, "FA", v["false_alarm_hours_per_month"], {t: (v[t]["with_fault_%"], v[t]["no_fault_%"], v[t]["net_%"]) for t in TYPES})
