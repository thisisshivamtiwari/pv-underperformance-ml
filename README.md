# pv-underperformance-ml

Can an ML expected-power model catch the soft PV faults that simple rules miss, without losing
what rules already do well? This is a one-day pilot I built before applying to Dr Fiacre
Rougieux's UNSW Taste of Research project *"Detecting PV underperformance and degradation from
inverter data"*.

The rule-based baseline here is a simplified approximation of the kind of rules in Mendonca
Severiano et al., *A robust rule-based method for detecting and classifying underperformance in
photovoltaic systems using inverter data* (Solar Energy, 2026, doi:10.1016/j.solener.2026.114382).
That paper tests AC-side rules on 1,089 Australian systems. My rules are not a reimplementation
of theirs: I only had the abstract-level description, and my rules also use irradiance.

## Correction (17 Dec 2026): a missing control

The event recall table below has no control, and that makes the rules look better than they are.
I re-ran every detector on the **untouched** test year and scored it against the same event
windows (`src/no_fault_control.py`, `results/no_fault_control.json`). No fault was added there,
so every "catch" is an accident: a real fault, a cloudy spell, a sensor quirk. The rerun first
reproduces all 975 committed decisions exactly.

Events "caught", with the fault / with no fault added:

| detector | inverter trip | string outage | partial shading | soiling | power limit |
|---|---|---|---|---|---|
| (a) rules | 96% / 16% | 93% / 53% | 93% / 24% | 93% / 87% | 77% / 10% |
| (b) ML residual | 98% / 7% | 9% / 2% | 49% / 2% | 3% / 0% | 0% / 0% |
| (c) hybrid | 98% / 7% | 42% / 4% | 49% / 2% | 33% / 3% | 77% / 7% |
| (b′) ML residual, MAD | 98% / 11% | 58% / 18% | 91% / 24% | 40% / 23% | 33% / 0% |
| (c′) hybrid, MAD | 98% / 11% | 69% / 20% | 91% / 24% | 53% / 23% | 77% / 7% |

What this changes:
- **Soiling:** the rules' 93% says almost nothing; they "catch" 87% of the same 30-day windows
  with no soiling at all. A 2-flagged-hours bar over 30 days is too low for slow faults.
- **String outages:** more than half of the rules' 93% could be accidental (53% with no fault).
- **Trips, shading and power limits** hold up much better for the rules.
- The planned ML residual is low on recall but its catches are rarely accidental (0–7%).
- The detectors also run at different false-alarm rates (14.4 vs 4.5 hours a month for rules vs
  ML), so the recall columns are not a like-for-like comparison. Comparing them at an equal
  false-alarm rate is not done yet.
- The hybrid leaves out the performance-ratio rule, which is the rule that catches most soft
  faults, so it is not "rules plus ML".

The original takeaway 1 read: "Simple rules were already strong on this kind of fault." That does
not hold for soiling and only partly holds for string outages. It is corrected below; every
original number is kept.

## Follow-up (19 Dec 2026): inverter data only, no irradiance

### Plan (written before running)

**Question.** The Solar Energy paper works from inverter data alone, and my first version did not:
its performance-ratio rule needs a pyranometer. Without irradiance, how much of each fault type
can still be caught, at the same false-alarm budget and net of accidental catches?

**Setting.** The detectors read only AC power, the timestamp and the site's latitude and longitude
(for sun position, which is computed, not measured). No POA, no temperature, no wind. The fault
injection, the seeds, the event windows and the test years are exactly those of the first version,
so the events are the same 195.

**Detectors** (`src/inverter_only.py`):
- **(d) AC rules, self-referenced.**
  - trip: output at or below 2% of the clipping level with the sun above 15 degrees;
  - flat top: the same plateau rule as before (it never used irradiance);
  - clear-day ratio: the expected clear-day output for each hour is the 90th percentile of the
    unit's own output at that hour, within 10 days of the same date, in the two previous years.
    A day counts as "clear-looking" when its afternoon follows that envelope closely (correlation
    at least 0.98, spread of the hourly ratio at most 0.08). On clear-looking days I flag the whole
    day if the afternoon ratio is below a threshold, and the morning hours if the morning ratio
    (relative to the afternoon) is below the same threshold. A day is only flagged if another
    clear-looking day within 3 days is also below it (multi-day persistence, as in the paper).
- **(e) Sister-inverter ratio** (9068 only, the one site with two inverters): the hourly ratio of
  the tested inverter to its sister, divided by its median for that hour of day in the calibration
  year, flagged below a threshold for 2 or more hours in a row. Faults go into the tested inverter
  only.
- **(f) both:** (d) or (e), 9068 only.
- **(a′) irradiance rules at the same budget**, the reference: the first version's rules, but with
  the performance-ratio threshold set by the budget instead of fixed at 0.85.

**Threshold.** One threshold per detector, chosen on the year before the test year (no injected
faults; any real faults stay in) as the most sensitive value that flags at most **5 daylight hours a
month**. The envelope for that year is built from the two years before it, so nothing is fitted on
the year it is scored on. The test year is never used to pick a threshold.

**Measures.**
- event recall with the fault, event recall with no fault added (the 17 Dec control), and their
  difference, **net recall**;
- false-alarm hours a month on the test year, to see whether the budget holds out of sample.

**Predictions.**
1. Trips and power limits need no irradiance: (d) keeps net recall within 10 points of (a′).
2. Soiling without irradiance and without a peer fails: (d) net recall below 20%.
3. The sister inverter recovers string outages and soiling: (e) net recall at least 70% and 50%.
4. Morning shading on clear-looking days: (d) net recall at least 50%.

**What counts as failure.**
- For a fault type, the inverter-only setting fails if the best detector without a peer, (d), has
  less than half the net recall of (a′).
- A detector fails its budget if it flags more than 10 false-alarm hours a month on the test year.

**Known bias, stated in advance.** Real soiling hits a whole site, so it would hit both inverters
and the sister ratio would barely move. Here soiling is injected into one inverter only, so (e) on
soiling is optimistic. The same is partly true of shading.

## Data

From NREL PVDAQ (2023 Solar Data Prize datasets on OEDI), resampled to hourly
(`src/prepare.py`). Only the derived hourly files, about 0.7 MB each, are kept in `data/`.

| unit | site | what is measured |
|---|---|---|
| `2107` | Farm Solar Array, Arbuckle CA; 893 kW DC, fixed 25 degrees, facing south | revenue-meter AC power, POA irradiance, ambient temperature, wind |
| `9068-inv1` | SR_CO, Kersey CO; 4.7 MW DC, single-axis tracker | inverter 1 AC power, POA irradiance (pyranometer pad 2), back-of-module temperature, wind |
| `9068-inv2` | same site | inverter 2 AC power, same weather |

I first tried system 2105 (Maui). Its meter channel reads about 5.6 kW day and night, so it is
not PV output, and I dropped it. That leaves three units from two sites, not three separate systems.

At 9068, the pad 1 pyranometer reads near zero for most of 2019–2022 (95 daylight hours in all of
2020). My first run used it, and most injected faults landed on hours with no usable irradiance,
so every detector "missed" them. Pad 2 is healthy from 2019 to 2021, so I switched to pad 2 and
**test 9068 on 2021** (training on 2019–2020). Unit 2107 is tested on 2022.

## Method

1. **Physics expected power.** A PVWatts-style DC model:
   - P = k x POA/1000 x (1 + gamma (Tcell - 25)), with gamma = -0.35%/degree C;
   - Tcell comes from the back-of-module sensor where there is one, otherwise from the Faiman model;
   - k and the clipping level are fitted on the two years before the test year.
2. **Physics + ML.** A LightGBM model on top of the physics estimate, using irradiance,
   temperature, wind, sun position and calendar features.
   - Validation is walk-forward: for each quarter of the test year, the model trains only
     on data before that quarter.
   - Obvious outages are removed from the training data before fitting.
3. **Synthetic faults.** These are injected into a copy of the test-year AC series, with 5 random
   seeds per unit:
   - 3 inverter trips (1-3 days at zero);
   - 3 partial (string) outages (3-10 days, 8-20% loss);
   - 3 morning partial-shading episodes (14 days, 30-60% loss before 10:00);
   - 2 soiling ramps (30 days, loss growing to 8-15%, then cleaned);
   - 2 export power limits (7 days, capped at 70% of the clipping level).

   Only hours where the injection changes output by more than 1% of capacity are labelled as
   faulty.
4. **Detectors** (`src/pipeline.py`):
   - **(a) rules:**
     - zero output in daylight;
     - a flat top below the historic maximum for 3 or more hours;
     - performance ratio against the training median below 0.85 for 3 or more hours in a day.
   - **(b) ML residual:** relative residual below the 1st percentile of the residuals on the last
     90 days of training data, for 2 or more consecutive hours.
   - **(c) hybrid:** the trip and flat-top rules, plus the ML residual flags.
   - **(b′, c′) MAD variants, added after the first run:** the same, but the threshold is
     median − 4 x 1.4826 x MAD of those residuals. The first run showed that the 1st percentile
     sits at −40% to −90%, because real outages left in the training data drag it down. These
     two detectors were not planned in advance; read them as a follow-up, not as a fair test.
5. **Metrics.**
   - **Event recall:** an event counts as caught if at least 2 of its faulty hours are flagged.
   - **Hour-level precision:** among flagged daylight hours. Any real, unlabelled faults in the
     test year count against precision.
6. **Degradation.** The year-on-year degradation rate per unit comes from RdTools 3.2, using the
   fixed physics model as expected power.

## Results

195 injected events per detector: 3 units x 5 seeds x 13 events (`results/summary.json`).

**Event recall** (an event counts as caught if at least 2 of its faulty hours are flagged):

| detector | inverter trip | string outage | partial shading | soiling | power limit | hour precision | false-alarm hours / month |
|---|---|---|---|---|---|---|---|
| (a) rules | 96% | 93% | 93% | 93% | 77% | 62% | 14.4 |
| (b) ML residual | 98% | 9% | 49% | 3% | 0% | 65% | 4.5 |
| (c) hybrid | 98% | 42% | 49% | 33% | 77% | 71% | 5.3 |
| (b′) ML residual, MAD threshold | 98% | 58% | 91% | 40% | 33% | 57% | 11.9 |
| (c′) hybrid, MAD threshold | 98% | 69% | 91% | 53% | 77% | 61% | 12.5 |

**Hour recall** (share of faulty hours flagged): for partial shading, rules flag 47% of shaded
hours, the ML residual with the MAD threshold 82%. For soiling, rules flag 13% of hours and no
ML variant more than 4%.

![recall by fault type](results/recall_by_fault.png)

**Expected-power accuracy** on clean daylight hours of the test year (normalised MAE): physics
model 12.5% / 8.1% / 8.5% and LightGBM 10.1% / 4.4% / 5.0% for 2107 / 9068-inv1 / 9068-inv2.

**Degradation** (RdTools year-on-year, whole record): 9068-inv1 −1.25%/yr (CI −1.48 to −1.04),
9068-inv2 −1.80%/yr (CI −2.17 to −1.51). For 2107 it gives +1.57%/yr, which is not physical;
it most likely reflects drift in that site's irradiance sensor, so I don't trust it.

What I take from this:

1. **Rules were strong on trips, shading and power limits, but the soiling and string-outage
   scores are mostly not real** (corrected 17 Dec, see the correction above). With irradiance
   available, the performance-ratio rule flagged 93% of string-outage, shading and soiling
   windows, but with no fault added it still flags 87% of soiling windows and 53% of string-outage
   windows.
2. **A better expected-power model did not by itself make a better detector.** LightGBM cut
   expected-power error roughly in half at 9068. But with the pre-specified 1st-percentile
   threshold, its residual flags missed almost every soft fault. The threshold, not the model,
   was the bottleneck.
3. **Where ML helped was timing within the day.** Morning partial shading is a short daily dip
   that a daily performance-ratio rule smears out. The residual model (MAD threshold) flagged
   82% of shaded hours against 47% for rules, which matters for classifying the fault and not
   just noticing it.
4. **Soiling stayed hard at the hour level for every method.** A slow ramp to 8–15% loss looks
   like normal variation hour by hour, and only the daily aggregation in the rule catches it.

## Limitations

- The faults are synthetic and simple: fixed shapes, no real fault labels.
- Three units from two sites, in different test years (2022 and 2021), for the sensor reasons
  above.
- My rules use irradiance. The point of the Solar Energy paper is to work from inverter data
  alone, which is harder, and this pilot does not test that setting.
- The MAD variants were added after seeing the first run.
- Hour-level precision counts any real fault in the test year as a false alarm.
- Event recall had no no-fault control until 17 Dec (see the correction), and the detectors are
  not compared at an equal false-alarm rate.
- The five seeds reuse the same test year, so the 195 events are not 195 independent tests.

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pvlib rdtools lightgbm scikit-learn matplotlib pandas
.venv/bin/python src/prepare.py     # downloads about 400 MB from OEDI and keeps only the hourly files
.venv/bin/python src/pipeline.py    # results/detections.csv, results/units.json
.venv/bin/python src/report.py      # tables and figure
.venv/bin/python src/no_fault_control.py   # the 17 Dec control: same detectors, no fault added
```

## Licence

MIT for the code. PVDAQ data are published by NREL on OEDI. See the OEDI pages for their terms.
