"""Download the PVDAQ (2023 Solar Data Prize) files for systems 2107 and 9068 and resample to hourly.

Units analysed:
  2107      : Farm Solar Array, Arbuckle CA, 893 kW DC, fixed 25 deg, revenue meter AC power
  9068-inv1 : SR_CO, Kersey CO, single-axis tracker, inverter 1 AC power (POA from pyranometer pad 2)
  9068-inv2 : same site, inverter 2 AC power
Outputs data/hourly_<unit>.csv.gz (small; raw files are not kept).
"""
import pandas as pd, os
B = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize"
os.makedirs("data", exist_ok=True)

def hourly(url, cols, names, chunks=False):
    if chunks:
        parts = []
        for ch in pd.read_csv(url, usecols=["measured_on"] + cols, parse_dates=["measured_on"], chunksize=500_000):
            parts.append(ch.set_index("measured_on").resample("1h").mean())
        df = pd.concat(parts).groupby(level=0).mean()
    else:
        df = pd.read_csv(url, usecols=["measured_on"] + cols, parse_dates=["measured_on"], index_col="measured_on").resample("1h").mean()
    df = df[cols]; df.columns = names
    return df

# 2107
a = hourly(f"{B}/2107_OEDI/data/2107_meter_15m_data.csv", ["meter_revenue_grade_ac_output_meter_149578"], ["ac_kw"])
b = hourly(f"{B}/2107_OEDI/data/2107_irradiance_data.csv", ["poa_irradiance_o_149574"], ["poa"])
c = hourly(f"{B}/2107_OEDI/data/2107_environment_data.csv", ["ambient_temperature_o_149575", "wind_speed_o_149576"], ["tamb_f", "wind"])
df = pd.concat([a, b, c], axis=1)
df["tamb"] = (df.pop("tamb_f") - 32) / 1.8          # metadata/values are Fahrenheit (max 115.6)
df["tmod"] = float("nan")
df.round(3).to_csv("data/hourly_2107.csv.gz")
print("2107", df.shape, df.index.min(), df.index.max())

# 9068
p = hourly(f"{B}/9068_OEDI/data/9068_ac_power_data.csv", ["inverter_1_ac_power_(kw)_inv_150143", "inverter_2_ac_power_(kw)_inv_150144"], ["inv1", "inv2"], chunks=True)
# Pad 1 POA reads near zero for most of 2019-2022 (95 daylight hours in 2020); pad 2 is healthy 2019-2021, so we use
# pad 2 and test 9068 on 2021 (see README).
q = hourly(f"{B}/9068_OEDI/data/9068_irradiance_data.csv", ["pyranometer_(class_a)_pad_2_poa_irradiance_(w/m2)_o_149725"], ["poa"], chunks=True)
e = hourly(f"{B}/9068_OEDI/data/9068_environment_data.csv",
           ["weather_station_ambient_temperature_(c)_o_149727", "thermocouple_pad_1_back-of-module_temperature_1_(c)_o_149728", "wind_sensor_wind_speed_(m/s)_o_149736"],
           ["tamb", "tmod", "wind"], chunks=True)
for inv in ("inv1", "inv2"):
    d = pd.concat([p[[inv]].rename(columns={inv: "ac_kw"}), q, e], axis=1)
    d.round(3).to_csv(f"data/hourly_9068-{inv}.csv.gz")
    print(inv, d.shape, d.index.min(), d.index.max())
