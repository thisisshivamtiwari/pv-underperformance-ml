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

> **Follow-ups at a glance, latest first.** The original numbers further down are kept as they were.
>
> - *30 Dec, correction first:* the logger timestamps follow summer time and my code read them as standard time, so from March to October every modelled sun position was an hour late. This was behind much of what I blamed on geometry on 19 and 26 Dec. With the clock fixed, AC-only false alarms fall from 8.6 to 5.3 h/month, and the same fit then gets the fixed array within 10 degrees of its metadata and picks out the other site as a tracker, from the power data alone. The planned orientation fit (old clock) failed at 2107. See [Follow-up 3](#follow-up-3-30-dec-2026-recover-the-arrays-orientation-from-the-power-data).
> - *26 Dec:* a clear-sky daylight gate on the AC-only trip rule cut false alarms on the fixed array (2107) but raised them on the two trackers, where I had to assume the geometry. Pooled false alarms went up, not down, and two of the three failure lines were hit. See [Follow-up 2](#follow-up-2-26-dec-2026-a-daylight-gate-that-knows-the-array).
> - *19 Dec:* with AC power only and thresholds set on the previous year to allow at most 5 false-alarm hours a month, the budget ran out before the soft-fault rules could switch on. At that budget, even with irradiance, my rules catch 51% of string outages and 27% of soiling, not the 93% in the first table. See [Follow-up](#follow-up-19-dec-2026-inverter-data-only-no-irradiance).
> - *17 Dec:* a no-fault control, in the next section.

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

### Results (19 Dec run)

`results/inverter_only.json`, figure `results/inverter_only.png`. Net recall = caught with the fault
minus "caught" with no fault added. The intervals are 95% bootstrap intervals that resample unit x
seed cells, because events in one cell share a test year.

**The main finding is about the budget, not the detectors.** On all three units, the fixed rules
(trip and flat top) already flagged more than 5 hours a month in the calibration year, before any
threshold came in: 6.8 to 15.8 hours for the AC-only version, 7.6 to 8.9 for the irradiance version
on two units. So the clear-day ratio part of (d) **never switched on**, and the irradiance
performance-ratio rule switched on for only one unit (9068-inv1, threshold 0.79). On most units,
the planned comparison is trip + flat top against trip + flat top. The calibration year is not
clean: its real outages count as false alarms and use up the budget. A budget like this needs a year
with known events, which is the event-log point in the Solar Energy paper's future work.

Planned run, all units (with fault / no fault / **net**):

| detector | inverter trip | string outage | partial shading | soiling | power limit | false-alarm h/month, test year |
|---|---|---|---|---|---|---|
| (a′) rules with irradiance, budgeted | 96 / 2 / **93** [87, 100] | 53 / 2 / **51** [38, 67] | 33 / 2 / **31** [11, 56] | 53 / 27 / **27** [13, 43] | 77 / 7 / **70** [53, 83] | 4.3 |
| (d) AC power only | 98 / 0 / **98** [93, 100] | 38 / 2 / **36** [24, 47] | 9 / 0 / **9** [2, 18] | 33 / 3 / **30** [13, 50] | 77 / 7 / **70** [53, 83] | 8.6 |

The sister inverter (9068-inv1 only: on inv2 even a 0.50 ratio threshold flagged more than 5 hours
a month in 2020, so it stayed off) had net recall of 73 / 47 / 80 / 20 / 60% at 11.7 false-alarm
hours a month. The irradiance rules on the same unit had 93 / 80 / 93 / 30 / 80% at 6.7.

Predictions, as written above:
1. Trips and power limits within 10 points without irradiance: **held** (98 vs 93, 70 vs 70), but
   on two units the two detectors were nearly the same rules, so this is weak evidence.
2. Soiling without a peer below 20% net: **did not hold** (30%). These catches come from the
   flat-top rule (checked: every one), on days when soiling pulled a clipped peak under the 90%
   line (daily peaks at 76% to 90% of the clipping level), not from a soiling test. I would not
   rely on them.
3. Sister inverter at least 70% on string outages and 50% on soiling: **failed** (47% and 20% on
   inv1). Its threshold of 0.98 was too tight for the next year: 12 flagged hours a month with no
   fault added, against 4.9 in the calibration year. That breaks the 10-hour budget line too.
4. Morning shading at least 50% net without irradiance: **failed** (9%), because the ratio part
   never switched on.

Failure lines: without irradiance and without a peer, **partial shading fails** (9% against 31%).
String outages (36 vs 51), soiling, trips and power limits do not cross the "less than half" line.
Out of sample, (d) flagged 10.8 hours a month at 2107, over the 10-hour line on that unit; 8.6
pooled.

**Why the AC-only trip rule raises false alarms.** It treats "sun above 15 degrees" as daylight. On
its zero-output hours in the test years, the pyranometer read under 50 W/m² 44% to 66% of the time:
summer mornings and evenings when the sun is up but behind the fixed south-facing array at 2107,
and probably stowed or backtracking trackers at 9068 (I have no tracker log to confirm that). Sun elevation is not the same as "this array should be producing".

**Post-hoc 1 (added after the planned run): the budget on the ratio part only.** This shows what the
ratio rules can do once switched on (`--posthoc`, `results/inverter_only_posthoc.json`). Net recall
for AC-only vs irradiance: trips 91 vs 93, string outages 47 vs 53, shading 47 vs 49, soiling 33 vs
37, power limits 70 vs 70. So without irradiance the rules come within 7 points on every fault type,
**but at about twice the false alarms on the test year: 10.9 vs 5.7 hours a month.** The ratio
part was calibrated at 3.2 to 4.4 hours a month but did not hold that the next year. All intervals
overlap; with 30 to 45 events per cell, this pilot cannot separate differences of this size.

**Post-hoc 2 (diagnostic): trip rule gated by the unit's own envelope** (fires only where the unit
normally makes more than 20% of capacity; `--trip-env`). This cut 2107's test-year false alarms from
10.8 to 3.8 hours a month, but raised them at 9068 (5.8 to 9.8 and 8.9 to 13.1), and the ratio
part still never switched on. It is not a fix, so I stopped there rather than try more variants.

What I take from this follow-up:
1. Without irradiance, trips and power limits are as easy as before. Partial shading is the fault
   that suffers most under a strict budget.
2. **At an equal budget, my rules' numbers are much lower than in the first version.** With
   irradiance, at about 4 to 6 false-alarm hours a month, net recall is 51% on string outages, 31% on
   shading and 27% on soiling. The first version said 93% for each, at 14.4 false-alarm hours a
   month and with no control.
3. Detection is not the hard part; choosing the budget is. Measured on an ordinary year, the budget
   is eaten by real events, and a threshold set on one year did not hold the next (peer 4.9 → 12
   hours a month; AC ratio about 4 → 11). This needs labelled events or a maintenance log.
4. A sister inverter is not automatically a clean reference. At this site the two inverters' ratio
   moved between 2020 and 2021 by more than a tight threshold allows.

## Follow-up 2 (26 Dec 2026): a daylight gate that knows the array

### Plan (written before running)

**Question.** On 19 Dec the AC-only trip rule raised most of the inverter-only false alarms, because
it counted every hour with the sun above 15 degrees as "should be producing". If instead the trip rule
only fires when the **modelled clear-sky irradiance on the panels** is above 200 W/m² (the same level
the irradiance version uses, computed from location, time and array geometry, with no sensor), do
the false alarms fall, and does trip recall hold?

**Geometry.** 2107: fixed, 25 degrees tilt, facing south, as in the PVDAQ metadata (Data table below).
9068: single-axis tracker; I don't have its parameters, so I assume a horizontal north-south axis,
±60 degrees rotation, backtracking, ground coverage ratio 0.35. Clear-sky irradiance: pvlib's Ineichen
model with its built-in turbidity climatology, transposed to the plane of the array (isotropic sky).
Nothing measured on site is used by the detector.

**Runs.** Only the trip rule's gate changes (`--poa-gate`); everything else is as on 19 Dec:
- (g1) the 19 Dec planned setting (5 h/month budget on the whole detector);
- (g2) the 19 Dec post-hoc 1 setting (budget on the ratio part only), because that is the setting in
  which the ratio part actually runs. Both are planned now.

**Measures.** For the AC-only detector (d): false-alarm hours a month on the test year, pooled and per
unit; the trip rule's own flagged hours a month on the uninjected test year; net recall per fault
type; and whether the ratio part switches on under the budget in (g1). As a diagnostic only, the
share of the trip rule's test-year alarms with measured irradiance under 50 W/m² (19 Dec: 44% to 66%).

**Predictions.** 2107 (fixed array, known geometry) improves most. 9068 improves less, because a
tracker that is stowed (wind, snow, maintenance) cannot be modelled.

**What counts as failure.**
1. Pooled test-year false alarms of (d) fall by less than 30% against 19 Dec (8.6 h/month in g1,
   10.9 in g2).
2. Trip net recall falls by more than 5 points (98% in g1, 91% in g2).
3. False alarms rise on any unit (as the envelope gate did at 9068 on 19 Dec).

### Results (26 Dec run)

`results/inverter_only_poagate.json` (g1), `results/inverter_only_posthoc_poagate.json` (g2).

**Two of the three failure lines were hit.** The gate helped where I know the array's geometry and
hurt where I assumed it. Pooled false alarms went **up**, not down.

| AC-only detector (d) | false-alarm h/month, test year: pooled | 2107 | 9068-inv1 | 9068-inv2 | trip net recall |
|---|---|---|---|---|---|
| g1, sun above 15 degrees (19 Dec) | 8.6 | 10.8 | 5.8 | 8.9 | 98% |
| g1, clear-sky POA above 200 W/m² | **11.4** | **7.9** | 11.6 | 14.4 | 98% |
| g2, sun above 15 degrees (19 Dec post-hoc 1) | 10.9 | 13.2 | 8.9 | 10.5 | 91% |
| g2, clear-sky POA above 200 W/m² | **13.6** | **10.4** | 14.5 | 15.8 | 91% |

The trip rule on its own, uninjected test year (flagged hours a month; in brackets, the share with
measured irradiance under 50 W/m², read only to diagnose):

| unit | sun above 15 degrees | clear-sky POA above 200 W/m² |
|---|---|---|
| 2107 (fixed, geometry from metadata) | 9.6 (66%) | **6.8** (52%) |
| 9068-inv1 (tracker, geometry assumed) | 5.3 (63%) | 11.1 (72%) |
| 9068-inv2 (tracker, geometry assumed) | 8.9 (44%) | 14.4 (60%) |

- Failure line 1 (pooled false alarms fall by less than 30%): **hit**. They rose by 33% in g1 and 25%
  in g2.
- Failure line 2 (trip net recall falls by more than 5 points): not hit; it did not move.
- Failure line 3 (false alarms rise on any unit): **hit**, on both 9068 inverters.
- In g1 the ratio part still never switched on: the fixed rules alone used 11.6 to 19.0 hours a month
  of the 5-hour budget in the calibration year.
- Prediction "2107 improves most, 9068 less": half right. 2107 improved (trip alarms down 30%, the
  whole detector 10.8 to 7.9). 9068 got worse.

**Why 9068 got worse** (diagnostic, after the run). The new gate removed no alarms at 9068 and added
69 and 66 hours, every one of them with the sun between 5 and 15 degrees. An ideal tracker would face
a low sun and see more than 200 W/m², but the site's own pyranometer read under 50 W/m² in 81% and 86%
of those hours. So the real trackers do not behave like my assumed ones at low sun: they may start
late, stow, or sit behind a horizon. I have no tracker log to tell which. At 2107 the gate removed 52
alarm hours and added 18, all 18 at low sun with measured irradiance under 50 W/m².

What I take from this:
1. **Knowing the array's geometry cuts false alarms; guessing it adds them.** With the real tilt and
   azimuth (2107), the trip rule's alarms fell by 30% with no loss of recall. With a textbook tracker
   in place of the real one (9068), they rose by 60% and 110%.
2. The obvious next rule is "both gates": the sun above 15 degrees **and** clear-sky POA above 200.
   From the counts above it would keep 2107's 52 removed hours and drop all of 9068's added ones,
   so its trip rule would flag about 5.3 h/month at 2107 and the same as before at 9068. That is
   arithmetic from this run, not a scored result.
3. This is the same point as on 19 Dec from another side: orientation has to come from metadata or be
   recovered from the power data, as his group's method does, and a tracker's real schedule needs its
   own log.

## Follow-up 3 (30 Dec 2026): recover the array's orientation from the power data

### Plan (written before running)

**Question.** On 26 Dec the clear-sky gate cut the trip rule's false alarms by 30% at 2107, where I
used the tilt and direction from the PVDAQ metadata, and raised them at 9068, where I guessed a
textbook tracker. Small systems often have no reliable metadata, and his group recovers tilt and
azimuth from the power data instead. So: **if the geometry is recovered from the unit's own AC
power, with no metadata and no sensor, does the gate keep the 2107 gain without the 9068 loss?**
And, as a second planned run, the "both gates" rule that the 26 Dec README only worked out by
arithmetic: the trip rule fires only when the sun is above 15 degrees **and** the clear-sky POA
is above 200 W/m².

**Recovering the geometry** (`src/orientation.py`). Only AC power, timestamps and the site location
from the two years before the calibration year (2107: 2019-2020; 9068: 2018-2019), so neither the
calibration year nor the test year is seen.
- Candidates: fixed arrays with tilt 0 to 60 degrees (step 5) and azimuth 90 to 270 (step 10), and
  horizontal north-south single-axis trackers with maximum rotation 30, 45 or 60 degrees, with or
  without backtracking, ground coverage ratio 0.35, 0.5 or 0.7.
- Days used: in each month, the 20% of days with the most AC energy (a proxy for clear days; no
  weather data). Hours with the sun above 0 degrees and power under 95% of the clipping level.
- Score: the median, over those days, of the correlation between hourly AC power and the candidate's
  clear-sky POA (Ineichen, isotropic, as on 26 Dec). The candidate with the highest score wins.
  Correlation includes low-sun hours, so a tracker that really starts late should pull the fit
  toward a geometry that sees less at low sun.

**Runs.**
- (r1) the 26 Dec gate (clear-sky POA above 200) with the **recovered** geometry, g1 setting (5 h/month
  budget on the whole detector);
- (r2) the same, g2 setting (budget on the ratio part only);
- (b1) "both gates" with the 26 Dec geometry (metadata at 2107, assumed tracker at 9068), g1;
- (b2) "both gates" with the recovered geometry, g1.

**Measures.** Same as 26 Dec: the trip rule's own flagged hours a month on the uninjected test year,
per unit and pooled; the AC-only detector's (d) false-alarm hours a month on the test year; trip net
recall. For the recovery itself: the fitted geometry at each unit, and at 2107 its distance from the
metadata (25 degrees tilt, 180 azimuth).

**Predictions.** 2107 recovers close to 25/180. 9068 recovers as a tracker, with a fit that sees less
than my 26 Dec guess at low sun, so its added alarms mostly go away. b1 at 2107 comes out near 5.3 trip
hours a month (the 26 Dec arithmetic) and at 9068 equal to the 19 Dec numbers.

**What counts as failure.**
1. Recovery at 2107 more than 10 degrees off in tilt or 20 degrees off in azimuth.
2. r1: the trip rule's pooled test-year flagged hours (19 Dec, sun above 15: 7.9 h/month, the mean of
   9.6, 5.3 and 8.9) fall by less than 15%, or rise on any unit.
3. r1: the AC-only detector's pooled false alarms are not below the 19 Dec 8.6 h/month.
4. Trip net recall falls by more than 5 points in any run.
5. b1 differs from the 26 Dec arithmetic by more than 1 hour a month at any unit (that would mean I
   misread my own counts).

### Results (30 Dec run)

`results/orientation.json`, `results/inverter_only_poagate_recovered.json` (r1),
`..._posthoc_poagate_recovered.json` (r2), `..._bothgates.json` (b1), `..._bothgates_recovered.json` (b2).

**The planned runs.** Failure line 1 was hit. Lines 2 to 5 were not.

| unit | geometry recovered from AC power (planned fit) | metadata or 26 Dec assumption |
|---|---|---|
| 2107 | fixed, tilt 20, azimuth **250** (score 0.981) | fixed, tilt 25, azimuth 180 |
| 9068-inv1 | fixed, tilt 25, azimuth 210 (0.785) | tracker, ±60, backtracking, GCR 0.35 |
| 9068-inv2 | fixed, tilt 45, azimuth 200 (0.782) | same |

| trip rule alone, uninjected test year (flagged h/month) | 2107 | 9068-inv1 | 9068-inv2 | pooled |
|---|---|---|---|---|
| sun above 15 degrees (19 Dec) | 9.6 | 5.3 | 8.9 | 7.9 |
| clear-sky POA above 200, 26 Dec geometry | 6.8 | 11.1 | 14.4 | 10.8 |
| r1: clear-sky POA above 200, recovered geometry | **1.8** | 5.0 | 8.0 | **4.9** |
| b1: both gates, 26 Dec geometry | 5.3 | 5.3 | 8.9 | 6.5 |
| b2: both gates, recovered geometry | 1.6 | 3.8 | 6.3 | 3.9 |

AC-only detector (d), pooled false alarms on the test year: 19 Dec 8.6; r1 5.6; b1 7.2; b2 4.6
(g2 setting: 19 Dec 10.9, r2 8.1). Trip net recall 97.8% in r1, b1 and b2 and 91.1% in r2, as before.

1. Recovery at 2107: **failed**. Azimuth 250 against 180, 70 degrees off.
2. r1 pooled trip alarms down 38% and down at every unit: not hit.
3. r1 detector false alarms 5.6, below 8.6: not hit.
4. Trip recall: not hit.
5. b1 against the 26 Dec arithmetic (5.3 at 2107, unchanged at 9068): matches to 0.05 h/month.

So the gate "worked" with a geometry that is plainly wrong at the one site where I know the right
answer. That made me look at why the fit preferred a south-west array, and the answer below changes
some of what I wrote on 19 and 26 Dec.

### The cause: the logger clock follows summer time (diagnostic, after the planned run)

I refitted with the timestamps shifted (`src/orientation_diag.py`), and then found the best shift
month by month against the 26 Dec geometry (`src/clock_diag.py`, figure `results/clock_shift.png`).

![best shift per month](results/clock_shift.png)

At all three units the best shift is 45 to 60 minutes from March or April to October and 0 from
November to February, every year. The timestamps are local clock time with daylight saving. My code
read them as standard time (`Etc/GMT+8` and `Etc/GMT+7`) **since the first pilot on 13 Dec**, so in
summer every modelled sun position was an hour late. A south-west array is how a fixed-geometry fit
absorbs a clock that is an hour off for half the year.

With the clock read as local time (`--clock-dst`; post hoc, labelled):
- The planned fit recovers 2107 as tilt 15, azimuth 170 (score 0.996; failure line 1 not hit, at
  10 degrees on both), and **both 9068 inverters as a ±60 degree backtracking tracker at GCR 0.35**,
  the geometry I assumed on 26 Dec (0.987 and 0.985, against 0.84 for the best fixed array). I have no
  record of 9068's real tracker settings, so this shows the fit agrees with my assumption, not that
  either is right.
- Fit scores rise from 0.78 to 0.99 at 9068, so the clock, not the tracker, was most of the misfit.

| clock read as local time (post hoc) | trip h/month 2107 | 9068-inv1 | 9068-inv2 | pooled | detector (d) false alarms | trip net recall |
|---|---|---|---|---|---|---|
| sun above 15 degrees | 3.0 | 3.8 | 7.1 | 4.6 | 5.3 | 97.8% |
| clear-sky POA above 200 | 2.5 | 6.8 | 10.4 | 6.6 | 7.2 | 97.8% |
| both gates | 1.8 | 3.8 | 7.1 | 4.2 | 4.8 | 97.8% |

Share of the 2107 trip alarms (sun above 15 degrees) with measured irradiance under 50 W/m², read only
to diagnose: **66% with the old clock, 2.8% with the clock fixed.** The remaining 2107 alarms are hours
with light and no power, which look like real outages.

### What this changes in the earlier follow-ups

- **19 Dec, "many AC-only trip alarms were hours when the sun was up but behind the fixed array":
  mostly wrong.** They were summer hours where my code had the sun an hour too high. With the clock
  fixed, the plain sun-above-15 rule flags 3.0 h/month at 2107 instead of 9.6, and the detector's pooled
  false alarms fall from 8.6 to 5.3.
- **19 Dec, "AC-only comes close to irradiance only at about twice the false alarms" (10.9 vs 5.7 h/month,
  post-hoc 1): overstated.** With the clock fixed, the same post-hoc setting gives 7.7 vs 5.7 h/month,
  with AC-only net recall of 96% trips, 51% string outages, 51% shading, 30% soiling and 70% power limits,
  against 93, 53, 49, 37 and 70 with irradiance (`results/inverter_only_posthoc_clockdst.json`).
  In the planned (g1) setting the ratio part still never switches on.
- **26 Dec, "knowing the geometry cut the trip false alarms by 30%": mostly the clock.** With the clock
  fixed, the clear-sky gate takes 2107 from 3.0 to 2.5 h/month. Its 26 Dec gain came from partly
  undoing the clock error.
- **26 Dec, "the real trackers don't behave like my assumed ones at low sun": weaker, but it survives.**
  With the clock fixed and the tracker geometry recovered from the data, the clear-sky gate still adds
  low-sun alarms at 9068 (3.8 to 6.8 and 7.1 to 10.4 h/month). So low-sun behaviour at 9068 still isn't
  modelled, but the size of the effect on 26 Dec was inflated by the clock.
- **Partial shading in the g1 setting:** its 8.9% net recall (19 Dec) falls to 2.2% with the clock fixed.
  Those catches were trip alarms in mis-timed hours, not real shading detection.
- **Not re-run:** the 13 Dec pipeline (physics and LightGBM expected power, residual flags) and the
  degradation rate also used the shifted sun position. The irradiance rules and the 17 Dec no-fault
  control use the measured irradiance, which shares the logger's clock, so they are not affected. The
  original tables are kept as they were.

**What I take from it.** Before any threshold or geometry, check the clock. A fit of the power data
against a clear-sky model found the summer-time shift with no metadata at all, and fixing it removed
more false alarms (8.6 to 5.3 h/month) than any detector change I have tried. After it, the orientation fit was right
within 10 degrees at the fixed array and chose a tracker at 9068, whose true settings I don't know.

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
  alone, which is harder, and this pilot does not test that setting. (The 19 Dec follow-up does,
  with the limits below.)
- The MAD variants were added after seeing the first run.
- Hour-level precision counts any real fault in the test year as a false alarm.
- Event recall had no no-fault control until 17 Dec (see the correction), and the detectors are
  not compared at an equal false-alarm rate.
- The five seeds reuse the same test year, so the 195 events are not 195 independent tests.
- 19 Dec follow-up:
  - the AC-only detectors are my own simple rules, not the rules of the Solar Energy paper;
  - they are scored on the same hours as the first version, which are the hours with a weather
    record, so a few hours an inverter-only system would see are left out;
  - the 5-hour budget was my choice and was not tuned;
  - the sister-inverter check exists for one site only, and faults go into one inverter, which
    flatters it on soiling;
  - both post-hoc runs were added after I saw the planned result.
- 30 Dec follow-up 3: every result before it read the logger's summer-time clock as standard time
  (see that section). The clock-fixed runs are post hoc. The orientation fit uses only the top 20% of
  days by energy as "clear", with no weather data, and only horizontal north-south trackers as
  candidates. I did not re-run the 13 Dec pipeline with the clock fixed.

## Reproduce

```bash
brew install libomp   # macOS only: LightGBM needs it
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pvlib rdtools lightgbm scikit-learn matplotlib pandas
.venv/bin/python src/prepare.py     # downloads about 400 MB from OEDI and keeps only the hourly files
.venv/bin/python src/pipeline.py    # results/detections.csv, results/units.json
.venv/bin/python src/report.py      # tables and figure
.venv/bin/python src/no_fault_control.py   # the 17 Dec control: same detectors, no fault added
.venv/bin/python src/inverter_only.py      # 19 Dec follow-up, planned run (a few seconds)
.venv/bin/python src/inverter_only.py --posthoc     # post-hoc 1: budget on the ratio part only
.venv/bin/python src/inverter_only.py --trip-env    # post-hoc 2: trip rule gated by the unit's envelope
.venv/bin/python src/report_inverter_only.py        # results/inverter_only.png
.venv/bin/python src/inverter_only.py --poa-gate             # 26 Dec follow-up 2, g1: clear-sky POA gate on the trip rule
.venv/bin/python src/inverter_only.py --poa-gate --posthoc   # follow-up 2, g2
.venv/bin/python src/orientation.py                          # 30 Dec follow-up 3: geometry from AC power
.venv/bin/python src/inverter_only.py --poa-gate --geom-recovered            # r1 (add --posthoc for r2)
.venv/bin/python src/inverter_only.py --both-gates                           # b1 (add --geom-recovered for b2)
.venv/bin/python src/orientation_diag.py && .venv/bin/python src/clock_diag.py && .venv/bin/python src/report_clock.py   # diagnostics
.venv/bin/python src/orientation.py --clock-dst                              # post hoc: clock read as local time
.venv/bin/python src/inverter_only.py --clock-dst                            # add --poa-gate, --both-gates, --geom-recovered, --posthoc
```

The hourly files for the three units are in `data/`, so every step after `prepare.py` runs without the
download. Checked from a fresh clone on 29 Dec 2026: the follow-up scripts reproduce the committed numbers.

## Licence

MIT for the code. PVDAQ data are published by NREL on OEDI. See the OEDI pages for their terms.
