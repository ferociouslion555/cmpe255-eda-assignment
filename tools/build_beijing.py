"""Builds part1/02_timeseries_beijing_air_quality.ipynb. Run: python tools/build_beijing.py"""
import sys; sys.path.insert(0, "tools")
from nbbuild import build, SETUP
from obs_beijing import OBS

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md(r"""
# Part 1(ii) — Time Series: Beijing Multi-Site Air Quality (2013–2017)

**Course:** CMPE 255 Data Mining, Fall 2026 · **Author:** Ameya Mathew

**Dataset:** [Beijing Multi-Site Air-Quality Data](https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set) (Kaggle mirror of the UCI repository). Hourly readings from 12 monitoring stations, 1 March 2013 – 28 February 2017: six pollutants (PM2.5, PM10, SO₂, NO₂, CO, O₃) and six meteorological variables (temperature, pressure, dew point, rain, wind direction, wind speed). 420,768 rows in total; 35,064 hours per station.

**Why this dataset.** The series has the problems that time-series preparation is meant to solve: gaps of 1–58 hours, stuck sensors that repeat the same value, physically impossible readings (PM2.5 above PM10), instrument ceilings, strong daily and yearly seasonality, and extreme but *genuine* pollution episodes that must not be deleted as outliers.

**Task.** Forecast PM2.5 at the Dongsi station (central Beijing) **24 hours ahead** from information available at time *t*.

| Step | Section | Methods |
|---|---|---|
| a | 1–4 | Audit, gap analysis, automated EDA (ydata-profiling in time-series mode, AutoViz), seasonality, STL decomposition, autocorrelation, stationarity tests |
| b | 5 | Anomaly detection: stuck sensors, physical-consistency rule, Hampel filter, Isolation Forest (diagnostic) |
| b | 6 | Imputation benchmark on simulated gaps (6 methods) and final hybrid imputation |
| b | 7 | Clustering of daily PM2.5 profiles (K-Means) and of stations (hierarchical) |
| b | 8–9 | Lag/rolling/calendar/wind/regional features and feature selection |
| c | 10 | Baselines (persistence, climatology, ridge, gradient boosting) and AutoViML |
| — | 11 | Results and summary |

The notebook was written with help from a coding agent (Claude); each step is explained, and every number quoted in the text is printed directly above it.
""")

md("## 0. Setup")
code(SETUP)
code(r'''
DATA = kaggle_download("sid321axn/beijing-multisite-airquality-data-set", "beijing_air_quality")
files = sorted(DATA.glob("PRSA_Data_*.csv"))
allst = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
allst["datetime"] = pd.to_datetime(allst[["year", "month", "day", "hour"]])
POLL = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
MET = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
STATION = "Dongsi"
print(allst.shape, "|", allst.station.nunique(), "stations |", allst.datetime.min(), "->", allst.datetime.max())
raw = allst[allst.station == STATION].set_index("datetime").sort_index().drop(columns=["No", "station"])
raw.head()
''')

md(r"""
## 1. Data audit

A time series needs two checks beyond the tabular audit: whether the time index is complete and regular, and how the missing values are arranged in time (many short gaps call for a different imputer than a few long ones).
""")
code(r'''
full_idx = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
print("expected hours:", len(full_idx), "| present:", len(raw), "| duplicated timestamps:", raw.index.duplicated().sum())
audit = pd.DataFrame({"dtype": raw.dtypes.astype(str), "missing": raw.isna().sum(),
                      "missing %": (raw.isna().mean() * 100).round(2)})
desc = raw[POLL + MET].describe(percentiles=[.01, .5, .99]).T[["mean", "std", "min", "1%", "50%", "99%", "max"]]
display(Markdown("**Table 1.** Missing values per column (Dongsi)."))
display(audit.T)
display(Markdown("**Table 2.** Summary statistics (Dongsi, raw). Units: µg/m³ for pollutants, °C, hPa, mm, m/s."))
desc.round(1)
''')
code(r'''
def gap_lengths(s):
    isn = s.isna()
    runs = isn.ne(isn.shift()).cumsum()
    g = isn.groupby(runs).sum()
    return g[g > 0].astype(int)

gaps = {c: gap_lengths(raw[c]) for c in POLL + MET}
gap_tab = pd.DataFrame({c: {"gaps": len(g), "median length (h)": g.median(), "max length (h)": g.max(),
                            "hours in gaps > 12 h": g[g > 12].sum()} for c, g in gaps.items()}).T
display(Markdown("**Table 3.** Gap structure per variable."))
display(gap_tab)
row_all = raw[POLL].isna().all(axis=1).sum()
print("hours where ALL six pollutants are missing:", row_all)

g = gaps["PM2.5"]
fig, ax = plt.subplots(1, 2, figsize=(9, 2.6))
vc = g.value_counts().sort_index()
ax[0].bar(vc.index.astype(str) if len(vc) < 25 else vc.index, vc.values, color="0.45", edgecolor="black", lw=0.4)
ax[0].set_xlabel("Gap length (hours)"); ax[0].set_ylabel("Number of gaps"); ax[0].set_title("(a) PM2.5 gap lengths")
ax[0].tick_params(axis="x", labelsize=7, rotation=90)
miss_m = raw[POLL].isna().resample("MS").mean() * 100
for i, c in enumerate(["PM2.5", "NO2", "CO"]):
    ax[1].plot(miss_m.index, miss_m[c], color="black", ls=LINES[i], lw=1, label=c)
ax[1].set_ylabel("Missing (%)"); ax[1].set_title("(b) Monthly missing rate"); ax[1].legend(fontsize=8)
savefig("bj_fig01_gaps", "Missing-data structure at Dongsi: (a) length distribution of PM2.5 gaps; (b) monthly missing rate for three pollutants.")
''')
md(OBS["audit"])

md(r"""
## 2. Automated EDA

* **ydata-profiling** in time-series mode (`tsmode=True`) adds per-variable stationarity and seasonality alerts and autocorrelation plots.
* **AutoViz** produces distribution, scatter and violin plots against PM2.5.

Reports are saved to `part1/reports/`.
""")
code(r'''
from ydata_profiling import ProfileReport
t0 = time.time()
prof_df = raw[POLL + MET + ["wd"]].reset_index()
profile = ProfileReport(prof_df, tsmode=True, sortby="datetime", title="Beijing Dongsi - ydata-profiling (time-series mode)",
                        minimal=True, progress_bar=False)
profile.to_file(REP / "beijing_ydata_profile.html")
alerts = [str(a) for a in profile.get_description().alerts]
print(f"finished in {time.time()-t0:.0f}s, {len(alerts)} alerts")
for a in alerts: print(" -", a)
''')
code(r'''
from autoviz.AutoViz_Class import AutoViz_Class
av_dir = REP / "autoviz_beijing"; av_dir.mkdir(exist_ok=True)
_ = AutoViz_Class().AutoViz(filename="", dfte=raw[POLL + MET + ["wd"]].reset_index(drop=True), depVar="PM2.5",
                            chart_format="png", max_rows_analyzed=15000, verbose=2, save_plot_dir=str(av_dir))
print("AutoViz charts saved:", sorted(p.name for p in av_dir.rglob("*.png")))
apply_style()
''')
md(OBS["auto_eda"])

md(r"""
## 3. Manual EDA

### 3.1 Level, trend and episodes
Figure 2 shows daily mean PM2.5 with a 30-day rolling mean.
""")
code(r'''
pm = raw["PM2.5"]
daily = pm.resample("D").mean()
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.plot(daily.index, daily, color="0.65", lw=0.6, label="daily mean")
ax.plot(daily.index, daily.rolling(30, center=True, min_periods=15).mean(), color="black", lw=1.4, label="30-day rolling mean")
ax.axhline(75, color="black", ls=":", lw=0.9, label="China Grade II 24-h limit (75 µg/m³)")
ax.set_ylabel("PM2.5 (µg/m³)"); ax.legend(fontsize=8, loc="upper left")
savefig("bj_fig02_daily", "Daily mean PM2.5 at Dongsi with 30-day rolling mean and the national 24-hour standard.")
yr = pm.groupby(pd.Grouper(freq="YS-MAR")).agg(["mean", "median", lambda s: (s.resample("D").mean() > 75).mean()])
yr.columns = ["mean", "median", "share of days > 75"]; yr.index = [f"{d.year}-{d.year+1}" for d in yr.index]
display(Markdown("**Table 4.** PM2.5 by measurement year (March–February)."))
yr.round(3)
''')
md(OBS["trend"])

md(r"""
### 3.2 Seasonality
Figure 3 shows the three seasonal cycles: hour of day (split by season), day of week, and month.
""")
code(r'''
season = pm.index.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                             6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
fig, ax = plt.subplots(1, 3, figsize=(11, 2.9))
for i, s in enumerate(["Winter", "Spring", "Summer", "Autumn"]):
    prof = pm[season == s].groupby(pm[season == s].index.hour).mean()
    ax[0].plot(prof.index, prof.values, color="black", ls=LINES[i], lw=1.2, label=s)
ax[0].set_xlabel("Hour of day"); ax[0].set_ylabel("Mean PM2.5 (µg/m³)"); ax[0].legend(fontsize=7); ax[0].set_title("(a) Diurnal cycle")
dow = pm.groupby(pm.index.dayofweek).mean()
ax[1].plot(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.values, "k--o", ms=5, lw=0.8)
ax[1].set_title("(b) Day of week (mean)")
mon = [pm[pm.index.month == m].dropna().values for m in range(1, 13)]
ax[2].boxplot(mon, showfliers=False, widths=0.6, medianprops=dict(color="black"))
ax[2].set_xticks(range(1, 13)); ax[2].set_xticklabels("JFMAMJJASOND"); ax[2].set_title("(c) Month (no fliers)")
savefig("bj_fig03_seasonality", "Seasonal structure of hourly PM2.5: (a) mean diurnal profile by season, (b) mean by weekday, (c) monthly distribution.")
''')
md(OBS["seasonality"])

md(r"""
### 3.3 STL decomposition, autocorrelation and stationarity
Figure 4 decomposes the daily series with STL (period = 365 days, robust fitting). Figure 5 shows the autocorrelation (ACF) and partial autocorrelation (PACF) of the hourly log series. Table 5 reports the augmented Dickey–Fuller (ADF) and KPSS tests.
""")
code(r'''
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

d_log = np.log1p(daily.interpolate(limit_direction="both"))
stl = STL(d_log, period=365, robust=True).fit()
fig, ax = plt.subplots(4, 1, figsize=(9, 5.6), sharex=True)
for a, (lab, ser) in zip(ax, [("log PM2.5", d_log), ("trend", stl.trend), ("seasonal", stl.seasonal), ("residual", stl.resid)]):
    a.plot(ser.index, ser, color="black", lw=0.7 if lab != "trend" else 1.3); a.set_ylabel(lab, fontsize=8)
savefig("bj_fig04_stl", "STL decomposition of daily log PM2.5 (period 365 days).")
var_r = np.var(stl.resid)
print(f"strength of trend = {max(0, 1 - var_r/np.var(stl.trend + stl.resid)):.2f}, "
      f"strength of yearly seasonality = {max(0, 1 - var_r/np.var(stl.seasonal + stl.resid)):.2f}")
''')
code(r'''
h_log = np.log1p(pm.interpolate(limit=3)).dropna()
fig, ax = plt.subplots(1, 2, figsize=(9, 2.6))
plot_acf(h_log, lags=168, ax=ax[0], color="black", vlines_kwargs={"colors": "0.4"}, markersize=2)
plot_pacf(h_log, lags=48, ax=ax[1], color="black", vlines_kwargs={"colors": "0.4"}, markersize=2, method="ywm")
ax[0].set_title("(a) ACF, lags 0-168 h"); ax[1].set_title("(b) PACF, lags 0-48 h")
for a in ax: a.set_xlabel("Lag (hours)")
savefig("bj_fig05_acf", "Autocorrelation of hourly log PM2.5.")
acf_vals = pd.Series(__import__("statsmodels.tsa.stattools", fromlist=["acf"]).acf(h_log, nlags=168))
print("ACF at lag 1, 24, 48, 168:", acf_vals[[1, 24, 48, 168]].round(3).to_dict())
rows = []
for name, ser in [("hourly log PM2.5", h_log), ("daily log PM2.5", d_log)]:
    adf = adfuller(ser, autolag="AIC")
    kp = kpss(ser, regression="c", nlags="auto")
    rows.append([name, adf[0], adf[1], kp[0], kp[1]])
display(Markdown("**Table 5.** Stationarity tests (ADF H₀: unit root; KPSS H₀: level-stationary)."))
pd.DataFrame(rows, columns=["series", "ADF stat", "ADF p", "KPSS stat", "KPSS p"]).set_index("series").round(4)
''')
md(OBS["stl"])

md(r"""
### 3.4 Drivers: co-pollutants, weather and wind
Figure 6 shows the Spearman correlations and the mean PM2.5 by wind direction.
""")
code(r'''
cm = raw[POLL + MET].corr("spearman")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]})
sns.heatmap(cm, annot=True, fmt=".2f", cmap="gray_r", vmin=-1, vmax=1, annot_kws={"size": 6.5}, linewidths=0.4,
            linecolor="white", cbar_kws={"shrink": 0.7}, ax=ax[0])
ax[0].set_title("(a) Spearman correlation"); ax[0].tick_params(labelsize=7)
DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
wd_mean = raw.groupby("wd")["PM2.5"].mean().reindex(DIRS)
ax[1].bar(wd_mean.index, wd_mean.values, color="0.55", edgecolor="black", lw=0.4)
ax[1].tick_params(axis="x", rotation=90, labelsize=8); ax[1].set_ylabel("Mean PM2.5 (µg/m³)"); ax[1].set_title("(b) By wind direction")
savefig("bj_fig06_drivers", "(a) Correlation between pollutants and weather; (b) mean PM2.5 by wind direction.")
ws = pd.cut(raw.WSPM, [-0.1, 1, 2, 3, 5, 12]); print(raw.groupby(ws, observed=True)["PM2.5"].mean().round(1).to_dict())
''')
md(OBS["drivers"])

md(r"""
### 3.5 Spatial view across the 12 stations
""")
code(r'''
st = allst.pivot_table(index="datetime", columns="station", values="PM2.5")
st_corr = st.corr()
print("median pairwise correlation of hourly PM2.5 between stations:", round(np.median(st_corr.values[np.triu_indices(12, 1)]), 3))
display(Markdown("**Table 6.** Mean PM2.5 and missing share per station."))
pd.DataFrame({"mean PM2.5": st.mean(), "missing %": st.isna().mean() * 100}).sort_values("mean PM2.5").round(2).T
''')
md(OBS["spatial"])

md(r"""
## 4. Summary of EDA findings
""")
md(OBS["eda_table"])

md(r"""
## 5. Anomaly detection

Extreme PM2.5 values in Beijing are mostly real (winter smog episodes) and are exactly what a forecast must capture. Anomaly handling therefore targets **measurement faults**, not large values:

1. **Stuck sensor** — PM2.5, PM10, NO₂ or O₃ repeating the identical value for ≥ 6 consecutive hours *above* its 5th percentile. Repeated values near the lower detection limit (3 µg/m³ for PM2.5, the series minimum) are genuine clean-air readings and are kept. CO (reported in 100 µg/m³ steps) and SO₂ (mostly 2–4 µg/m³) have such coarse resolution that identical consecutive values are normal, so the rule is not applied to them.
2. **Physical inconsistency** — PM2.5 is a subset of PM10, so PM2.5 > 1.2 × PM10 (with an absolute margin of 10 µg/m³) means at least one reading is wrong. To decide which, the Dongsi PM2.5 value is compared with the median PM2.5 of the other 11 stations at the same hour. If the ratio lies inside the central 95% range observed in consistent hours, PM2.5 is kept and only PM10 is cleared; otherwise both are cleared.
3. **Instrument limits** — O₃ above 500 µg/m³ (far above any recorded Beijing hourly value) and CO at the 10,000 µg/m³ ceiling are flagged.
4. **Hampel filter** — an isolated spike that deviates from the centred 13-hour median by more than 6 scaled MADs *and* returns to baseline within 2 hours.
5. **Isolation Forest** is run as a *diagnostic only*: Section 5.2 shows that its flags coincide with real pollution episodes, which supports not deleting statistical outliers.

Flagged values are replaced with NaN and filled in Section 6.
""")
code(r'''
df = raw.copy()
flags = pd.DataFrame(False, index=df.index, columns=["stuck", "inconsistent", "limit", "hampel"])

for c in ["PM2.5", "PM10", "NO2", "O3"]:
    same = df[c].diff().eq(0)
    run_id = same.ne(same.shift()).cumsum()
    run_len = same.groupby(run_id).transform("sum")
    floor = df[c].quantile(0.05)                         # detection-limit plateaus are real readings
    stuck = same & (run_len >= 5) & (df[c] > floor)      # 5 equal diffs = 6 identical values
    flags["stuck"] |= stuck if c == "PM2.5" else False
    df.loc[stuck, c] = np.nan
    if c != "PM2.5": print(f"{c}: {int(stuck.sum())} stuck values")
print("PM2.5:", int(flags.stuck.sum()), "stuck values")

incons = (df["PM2.5"] > 1.2 * df["PM10"]) & (df["PM2.5"] - df["PM10"] > 10)
regional_med = st.drop(columns=STATION).median(axis=1).reindex(df.index)
log_ratio = np.log1p(df["PM2.5"]) - np.log1p(regional_med)
lo, hi = log_ratio[~incons & log_ratio.notna()].quantile([0.025, 0.975])
pm25_agrees = incons & log_ratio.between(lo, hi)
flags["inconsistent"] = incons & ~pm25_agrees
df.loc[incons, "PM10"] = np.nan
df.loc[incons & ~pm25_agrees, "PM2.5"] = np.nan
print(f"inconsistent hours: {int(incons.sum())}; PM2.5 agrees with regional median in {int(pm25_agrees.sum())} "
      f"({pm25_agrees.sum() / incons.sum():.0%}) -> only PM10 cleared there")

o3_bad, co_ceiling = df.O3 > 500, df.CO >= 10000
flags["limit"] = o3_bad | co_ceiling
df.loc[o3_bad, "O3"] = np.nan; df.loc[co_ceiling, "CO"] = np.nan

x = df["PM2.5"]
med = x.rolling(13, center=True, min_periods=7).median()
mad = (x - med).abs().rolling(13, center=True, min_periods=7).median() * 1.4826
spike = ((x - med).abs() > 6 * mad.clip(lower=5)) & ((x.shift(2) - med).abs() < 3 * mad.clip(lower=5)) \
        & ((x.shift(-2) - med).abs() < 3 * mad.clip(lower=5))
flags["hampel"] = spike
df.loc[spike, "PM2.5"] = np.nan

display(Markdown("**Table 7.** Values set to missing by each rule (PM2.5 unless stated)."))
pd.Series({"stuck sensor (PM2.5)": int(flags.stuck.sum()),
           "PM2.5 > 1.2 x PM10: PM10 cleared": int(incons.sum()),
           "  ... and PM2.5 also cleared (disagrees with regional median)": int((incons & ~pm25_agrees).sum()),
           "O3 > 500": int(o3_bad.sum()), "CO at 10,000 ceiling": int(co_ceiling.sum()),
           "Hampel isolated spikes": int(spike.sum())}, name="hours").to_frame()
''')
code(r'''
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
iso_in = raw[POLL + MET].interpolate(limit_direction="both")
iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=RNG).fit_predict(StandardScaler().fit_transform(np.log1p(iso_in.clip(lower=0))))
iso_flag = pd.Series(iso == -1, index=raw.index)
print("Isolation Forest flags:", iso_flag.sum(), "hours")
print("median PM2.5 of IF-flagged hours:", raw.loc[iso_flag, "PM2.5"].median(), "vs overall", raw["PM2.5"].median())
print("share of IF-flagged hours inside a day with daily mean > 150:",
      round(daily.reindex(raw.index.normalize()).values[iso_flag.values].__gt__(150).mean(), 3))

cnt = flags.any(axis=1).astype(int).rolling("10D").sum()
w_end = cnt.idxmax(); w = slice(w_end - pd.Timedelta(days=10), w_end)
print("window with most fault flags:", w.start.date(), "->", w.stop.date(), "|", int(cnt.max()), "flags")
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.plot(raw.loc[w].index, raw.loc[w, "PM2.5"], color="0.6", lw=0.9, label="raw PM2.5")
ax.plot(df.loc[w].index, df.loc[w, "PM2.5"], color="black", lw=0.9, label="after fault removal")
f = flags.loc[w].any(axis=1)
ax.scatter(raw.loc[w].index[f], raw.loc[w, "PM2.5"][f], marker="x", color="black", s=25, label="removed (fault rules)")
ax.scatter(raw.loc[w].index[iso_flag.loc[w]], raw.loc[w, "PM2.5"][iso_flag.loc[w]], marker="o", facecolors="none",
           edgecolors="black", s=18, lw=0.6, label="Isolation Forest flag (kept)")
ax.set_ylabel("PM2.5 (µg/m³)"); ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
savefig("bj_fig07_anomalies", "Fault removal versus Isolation Forest flags in the 10-day window with the most fault flags.")
''')
md(OBS["anomaly"])

md(r"""
## 6. Imputation

### 6.1 Benchmark on simulated gaps
We hide PM2.5 values in fully observed stretches, using gap lengths **resampled from the real gap-length distribution** (Figure 1a) plus a set of long gaps (12–48 h), until about 6% of hours are masked. Six methods fill them:

| Method | Uses |
|---|---|
| forward fill | last observation |
| linear interpolation | neighbours in time |
| PCHIP interpolation | shape-preserving cubic in time |
| seasonal naive | value 24 h earlier (recursively) |
| KNN imputer (k = 10) | co-pollutants, weather, hour |
| iterative imputer (BayesianRidge) | co-pollutants, weather, hour, ±1 h interpolated context |

Errors are reported by gap-length bucket because the best method changes with gap length.
""")
code(r'''
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import KNNImputer, IterativeImputer

rs = np.random.RandomState(RNG)
base = df[POLL + MET].copy()
truth = base["PM2.5"].copy()
emp = gap_lengths(raw["PM2.5"]).values
lengths = list(rs.choice(emp, 260)) + list(rs.randint(12, 49, 25))
mask = pd.Series(False, index=base.index); glen = pd.Series(0, index=base.index)
obs_ok = truth.notna().values
for L in lengths:
    for _ in range(50):
        s0 = rs.randint(200, len(base) - L - 200)
        if obs_ok[s0 - 2:s0 + L + 2].all() and not mask.iloc[s0 - 2:s0 + L + 2].any():
            mask.iloc[s0:s0 + L] = True; glen.iloc[s0:s0 + L] = L; break
print(f"masked hours: {mask.sum()} ({mask.mean():.1%}), gaps: {len(lengths)}")

Bm = base.copy(); Bm.loc[mask, "PM2.5"] = np.nan
hr = Bm.index.hour
ctx = pd.DataFrame({"h_sin": np.sin(2*np.pi*hr/24), "h_cos": np.cos(2*np.pi*hr/24)}, index=Bm.index)
LB = np.log1p(Bm.clip(lower=0))

def multivariate(imp, with_ctx_interp=False):
    M = pd.concat([LB, ctx], axis=1)
    if with_ctx_interp:
        lin = LB["PM2.5"].interpolate(limit_direction="both")
        M["pm_prev"] = lin.shift(1).bfill(); M["pm_next"] = lin.shift(-1).ffill()
    sc = StandardScaler().fit(M)
    out = imp.fit_transform(sc.transform(M))
    return np.expm1(pd.Series(sc.inverse_transform(out)[:, 0], index=M.index))

t = {}
t["forward fill"] = Bm["PM2.5"].ffill()
t["linear"] = Bm["PM2.5"].interpolate("linear", limit_direction="both")
t["PCHIP"] = Bm["PM2.5"].interpolate("pchip", limit_direction="both")
sn = Bm["PM2.5"].copy()
for _ in range(5): sn = sn.fillna(sn.shift(24))
t["seasonal naive (t-24 h)"] = sn.fillna(t["linear"])
t0 = time.time(); t["KNN (k=10)"] = multivariate(KNNImputer(n_neighbors=10, weights="distance")); print(f"KNN {time.time()-t0:.0f}s")
t0 = time.time(); t["iterative + context"] = multivariate(IterativeImputer(max_iter=15, random_state=RNG), True); print(f"iterative {time.time()-t0:.0f}s")

bucket = pd.cut(glen[mask], [0, 1, 3, 12, 60], labels=["1 h", "2-3 h", "4-12 h", "13-48 h"])
rows = {}
for k, v in t.items():
    e = (v[mask] - truth[mask]).abs()
    r = e.groupby(bucket, observed=True).mean(); r["all (MAE)"] = e.mean()
    r["all (RMSE)"] = np.sqrt(((v[mask] - truth[mask]) ** 2).mean()); rows[k] = r
imp_tab = pd.DataFrame(rows).T.round(1)
imp_tab.columns = [f"MAE {c}" if not str(c).startswith("all") else c for c in imp_tab.columns]
display(Markdown("**Table 8.** Imputation error (µg/m³) on simulated PM2.5 gaps, by gap length."))
imp_tab
''')
code(r'''
fig, ax = plt.subplots(figsize=(7, 2.8))
cols_b = [c for c in imp_tab.columns if c.startswith("MAE")]
xs = np.arange(len(cols_b))
show = ["forward fill", "linear", "seasonal naive (t-24 h)", "iterative + context"]
for i, k in enumerate(show):
    ax.plot(xs, imp_tab.loc[k, cols_b].values, color="black", ls=LINES[i], marker=MARK[i], ms=4, lw=1.1, label=k)
ax.set_xticks(xs); ax.set_xticklabels([c.replace("MAE ", "") for c in cols_b]); ax.set_xlabel("Gap length")
ax.set_ylabel("MAE (µg/m³)"); ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
savefig("bj_fig08_impute_bench", "Imputation error as a function of gap length for four representative methods.")
''')
md(OBS["impute_bench"])

md(r"""
### 6.2 Final imputation
Following Table 8, the cleaned series is filled with a **hybrid rule**: linear interpolation for gaps of up to 3 hours, where neighbouring values in time are the best evidence, and the KNN imputer (k = 10, using co-pollutants, weather and hour) for longer gaps, where it has the lowest error. Weather variables are interpolated in time; wind direction is forward-filled (a categorical value cannot be averaged).
""")
code(r'''
SHORT = 3
clean = df.copy()
for c in POLL + MET:
    s = clean[c]
    gl_ = s.isna().groupby(s.notna().cumsum()).transform("sum")
    lin = s.interpolate("linear", limit_area="inside")
    short = s.isna() & (gl_ <= SHORT)
    clean.loc[short, c] = lin[short]
for c in MET:
    clean[c] = clean[c].interpolate("time", limit_direction="both")
clean["wd"] = clean["wd"].ffill().bfill()

LBc = np.log1p(clean[POLL + MET].clip(lower=0))
M = pd.concat([LBc, ctx], axis=1)
sc = StandardScaler().fit(M)
filled = pd.DataFrame(sc.inverse_transform(KNNImputer(n_neighbors=10, weights="distance").fit_transform(sc.transform(M))),
                      index=M.index, columns=M.columns)
for c in POLL:
    na = clean[c].isna()
    clean.loc[na, c] = np.expm1(filled.loc[na, c]).clip(lower=1)
print("missing after imputation:", int(clean.isna().sum().sum()))
print("hours imputed (PM2.5):", int(df["PM2.5"].isna().sum()), "of", len(df))
''')

md(r"""
## 7. Clustering

### 7.1 Daily PM2.5 profiles
Each day is represented by its 24 hourly log PM2.5 values. K-Means groups days with similar *level and shape*; the number of clusters is chosen by silhouette score. The resulting day type is used as a lagged feature (yesterday's type) for forecasting.
""")
code(r'''
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
D = np.log1p(clean["PM2.5"]).to_frame("v").assign(date=clean.index.normalize(), hour=clean.index.hour) \
     .pivot_table(index="date", columns="hour", values="v")
sil = {k: silhouette_score(D, KMeans(k, n_init=10, random_state=RNG).fit_predict(D)) for k in range(2, 9)}
print({k: round(v, 3) for k, v in sil.items()})
# The silhouette peaks at k = 2, which only separates clean from polluted days. We use k = 4 because
# it also separates diurnal shapes and severity levels; the silhouette cost is reported in the text.
K = 4
km = KMeans(K, n_init=20, random_state=RNG).fit(D)
order = np.argsort(km.cluster_centers_.mean(axis=1))
relabel = {old: new for new, old in enumerate(order)}
D_lab = pd.Series([relabel[l] for l in km.labels_], index=D.index, name="day_type")
cent = np.expm1(km.cluster_centers_[order])

fig, ax = plt.subplots(1, 2, figsize=(10, 2.9))
ax[0].plot(list(sil), list(sil.values()), "k-o", ms=4); ax[0].axvline(K, color="0.5", ls=":")
ax[0].set_xlabel("k"); ax[0].set_ylabel("Silhouette"); ax[0].set_title("(a) Model selection")
names = ["clean", "moderate", "polluted", "severe", "extreme", "c5", "c6", "c7"]
for i in range(K):
    ax[1].plot(range(24), cent[i], color="black", ls=LINES[i % 4], lw=1.3 if i < 4 else 0.8,
               label=f"{i}: {names[i]} (n={int((D_lab == i).sum())})")
ax[1].set_xlabel("Hour of day"); ax[1].set_ylabel("PM2.5 (µg/m³)"); ax[1].set_title("(b) Cluster centroids"); ax[1].legend(fontsize=7)
savefig("bj_fig09_day_clusters", f"K-Means clustering of daily PM2.5 profiles: (a) silhouette by k; (b) centroid profiles for k = {K}.")
seas_d = D_lab.index.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
display(Markdown("**Table 9.** Share of each season's days in each day type (rows sum to 1)."))
pd.crosstab(seas_d, D_lab, normalize="index").round(2)
''')
code(r'''
from scipy.cluster.hierarchy import linkage, dendrogram
ms = allst.groupby(["station", allst.datetime.dt.month])[POLL].mean().unstack()
Zs = StandardScaler().fit_transform(np.log1p(ms))
L = linkage(Zs, method="ward")
fig, ax = plt.subplots(figsize=(7, 2.8))
dendrogram(L, labels=ms.index.tolist(), color_threshold=0, above_threshold_color="black", ax=ax, leaf_rotation=45)
ax.set_ylabel("Ward distance"); ax.tick_params(axis="x", labelsize=8)
savefig("bj_fig10_station_dendrogram", "Hierarchical (Ward) clustering of the 12 stations by monthly mean pollutant profiles.")
''')
md(OBS["clusters"])

md(r"""
## 8. Feature engineering

The target is $y_t = \mathrm{PM2.5}_{t+24}$ in µg/m³. PM2.5 inputs are log-transformed to compress their tail, but the target is kept on the original scale: in a preliminary run, models trained on $\log(1+y)$ and back-transformed systematically under-predicted the high-pollution hours that dominate the error (Section 10.1 includes this comparison). Every feature uses information available at hour *t* only.

| Group | Features | Motivation |
|---|---|---|
| Lags | PM2.5 at t, t−1, t−2, t−3, t−6, t−12, t−24, t−48, t−72, t−168 | ACF/PACF (Figure 5) |
| Rolling | mean over 6/24/72 h, std and max over 24 h, 24-h difference | Episode build-up and level |
| Co-pollutants | PM10, SO₂, NO₂, CO, O₃ at t | Shared sources (Figure 6a) |
| Weather | temperature, pressure, dew-point depression, 24-h pressure change, 24-h rain, wind speed | Stagnation vs. ventilation |
| Wind | u/v components from direction and speed; 24-h mean v | Easterly and southerly winds bring high PM2.5; north-westerly winds clean the air (Figure 6b) |
| Calendar | hour, day-of-year (sine/cosine), weekday, weekend, heating season (15 Nov–15 Mar) | Seasonality (Figure 3) |
| Regional | mean PM2.5 of the other 11 stations at t, and its 24-h change | High spatial correlation (Section 3.5) |
| Cluster | day type of the previous day (Section 7.1) | Regime persistence |
""")
code(r'''
X = pd.DataFrame(index=clean.index)
p = clean["PM2.5"]
for l in [0, 1, 2, 3, 6, 12, 24, 48, 72, 168]:
    X[f"pm25_lag{l}"] = np.log1p(p.shift(l))
for w_ in [6, 24, 72]:
    X[f"pm25_roll{w_}_mean"] = np.log1p(p.rolling(w_).mean())
X["pm25_roll24_std"] = np.log1p(p).rolling(24).std()
X["pm25_roll24_max"] = np.log1p(p.rolling(24).max())
X["pm25_diff24"] = np.log1p(p) - np.log1p(p.shift(24))
for c in ["PM10", "SO2", "NO2", "CO", "O3"]:
    X[c.lower()] = np.log1p(clean[c])
X["temp"] = clean.TEMP; X["pres"] = clean.PRES; X["dewp"] = clean.DEWP
X["dew_depression"] = clean.TEMP - clean.DEWP
X["pres_change24"] = clean.PRES - clean.PRES.shift(24)
X["rain24"] = clean.RAIN.rolling(24).sum()
X["wspm"] = clean.WSPM
ang = clean.wd.map({d: i * 22.5 for i, d in enumerate(DIRS)})
X["wind_u"] = -clean.WSPM * np.sin(np.deg2rad(ang)); X["wind_v"] = -clean.WSPM * np.cos(np.deg2rad(ang))
X["wind_v_mean24"] = X.wind_v.rolling(24).mean()
h, doy = clean.index.hour, clean.index.dayofyear
X["hour_sin"], X["hour_cos"] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
X["doy_sin"], X["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
X["dow"] = clean.index.dayofweek; X["weekend"] = (X.dow >= 5).astype(int)
md_ = clean.index.month * 100 + clean.index.day
X["heating"] = ((md_ >= 1115) | (md_ <= 315)).astype(int)
others = st.drop(columns=STATION).mean(axis=1).reindex(clean.index).interpolate(limit_direction="both")
X["regional_pm25"] = np.log1p(others); X["regional_diff24"] = X.regional_pm25 - X.regional_pm25.shift(24)
X["prev_day_type"] = D_lab.shift(1).reindex(clean.index.normalize()).values
X["target"] = p.shift(-24)
X = X.dropna()
SPLIT = "2016-03-01"
tr, te = X[X.index < SPLIT], X[X.index >= SPLIT]
print("feature frame:", X.shape, "| train", tr.index.min().date(), "->", tr.index.max().date(), len(tr),
      "| test", te.index.min().date(), "->", te.index.max().date(), len(te))
''')

md(r"""
## 9. Feature selection
Selection uses the training period only: (1) remove one feature from each pair with |Spearman ρ| > 0.95, keeping the one with higher mutual information; (2) rank by mutual information with the target (Figure 11). AutoViML then applies SULOV and recursive XGBoost selection.
""")
code(r'''
from sklearn.feature_selection import mutual_info_regression
feats = [c for c in X.columns if c != "target"]
sub = tr.sample(12000, random_state=RNG)
mi = pd.Series(mutual_info_regression(sub[feats], sub.target, random_state=RNG), index=feats)
cmx = sub[feats].corr("spearman").abs()
drop = set()
for i, a in enumerate(feats):
    for b in feats[i + 1:]:
        if cmx.loc[a, b] > 0.95 and a not in drop and b not in drop:
            drop.add(a if mi[a] < mi[b] else b)
FEATS = [f for f in mi.sort_values(ascending=False).index if f not in drop]
print("removed for |rho| > 0.95:", sorted(drop))
mi_s = mi[FEATS].sort_values()
fig, ax = plt.subplots(figsize=(6, 6.5))
ax.barh(mi_s.index, mi_s.values, color="0.55", edgecolor="black", lw=0.4)
ax.set_xlabel("Mutual information with PM2.5 at t+24 h"); ax.tick_params(axis="y", labelsize=7)
savefig("bj_fig11_mutual_info", "Mutual information of retained features with the 24-hour-ahead target (training period).")
FEATS = [f for f in FEATS if mi[f] > 0.01]
print(len(FEATS), "features kept:", FEATS)
''')
md(OBS["selection"])

md(r"""
## 10. Modelling

### 10.1 Baselines
* **Persistence:** forecast = PM2.5 now (equivalent to the seasonal naive forecast at a 24-h horizon).
* **24-h mean:** forecast = mean PM2.5 over the last 24 h.
* **Climatology:** training-period mean by month and hour.
* **Ridge** and **HistGradientBoosting** on the selected features, plus one gradient-boosting model trained on the log target to document why that option was rejected.

All models are trained on March 2013 – February 2016 and evaluated on the unseen year March 2016 – February 2017 (chronological hold-out). Errors are reported in µg/m³ and computed only on hours whose target was actually measured, so imputed values never count as ground truth.
""")
code(r'''
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Score only hours whose t+24 target was actually measured (not imputed and not a removed fault).
measured = df["PM2.5"].notna()
EVAL = measured.shift(-24).reindex(te.index).fillna(False).values.astype(bool)
y_true = te.target[EVAL]
print(f"test hours: {len(te)}, of which scored (measured target): {EVAL.sum()}")

def score(name, pred, secs=np.nan):
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)[EVAL]
    return {"model": name, "RMSE": mean_squared_error(y_true, pred) ** 0.5, "MAE": mean_absolute_error(y_true, pred),
            "R2": r2_score(y_true, pred), "RMSE (log)": mean_squared_error(np.log1p(y_true), np.log1p(pred)) ** 0.5,
            "train s": secs}

res = [score("Persistence (t)", np.expm1(te.pm25_lag0)), score("24-h mean", np.expm1(te.pm25_roll24_mean))]
clim = tr.assign(m=tr.index.month, h=tr.index.hour).groupby(["m", "h"]).target.mean()
res.append(score("Climatology (month x hour)", clim.reindex(list(zip(te.index.month, te.index.hour))).values))
sc_m = StandardScaler().fit(tr[FEATS])
t0 = time.time(); rg = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(sc_m.transform(tr[FEATS]), tr.target)
res.append(score("Ridge", rg.predict(sc_m.transform(te[FEATS])), time.time() - t0))
t0 = time.time(); hgb = HistGradientBoostingRegressor(random_state=RNG).fit(tr[FEATS], tr.target)
res.append(score("HistGradientBoosting (default)", hgb.predict(te[FEATS]), time.time() - t0))
hgb_log = HistGradientBoostingRegressor(random_state=RNG).fit(tr[FEATS], np.log1p(tr.target))
res.append(score("HistGradientBoosting, log target (rejected)", np.expm1(hgb_log.predict(te[FEATS]))))
pd.DataFrame(res).set_index("model").round(3)
''')

md(r"""
### 10.2 AutoViML
AutoViML is run with the random-forest and XGBoost families on the same features. Because its randomized search on all 26,000 training hours took more than two hours on two CPU cores, AutoViML is trained on every third hour (about 8,700 rows). Adjacent hours are nearly duplicates (lag-1 autocorrelation 0.957), so little information is lost, but the baselines in Section 10.1 do see three times more rows. Its internal cross-validation shuffles rows, which is optimistic for time series; this does not bias the comparison below because every model is scored on the same chronological hold-out year that AutoViML never sees.
""")
code(r'''
from autoviml.Auto_ViML import Auto_ViML
out_dir = Path("automl_outputs/beijing"); out_dir.mkdir(parents=True, exist_ok=True)
# AutoViML's randomized search on all 26k hourly rows exceeded two hours on 2 CPU cores. Adjacent hours
# are almost duplicates (lag-1 autocorrelation 0.957), so AutoViML is trained on every third hour.
train_av = tr[FEATS + ["target"]].iloc[::3].reset_index(drop=True)
print("AutoViML training rows:", len(train_av), "of", len(tr))
test_av = te[FEATS].reset_index(drop=True)
train_av["prev_day_type"] = train_av.prev_day_type.astype(int).astype(str)
test_av["prev_day_type"] = test_av.prev_day_type.astype(int).astype(str)
automl = {}
cwd = os.getcwd(); os.chdir(out_dir)
try:
    for label, flag in [("AutoViML - Random Forest", False), ("AutoViML - XGBoost", True)]:
        t0 = time.time()
        model, sel, trm, tem = Auto_ViML(train_av, "target", test_av, sample_submission="", hyper_param="RS",
                                         feature_reduction=True, scoring_parameter="rmse", Boosting_Flag=flag,
                                         Binning_Flag=False, Add_Poly=0, Stacking_Flag=False, KMeans_Featurizer=False,
                                         verbose=0)
        automl[label] = dict(model=model, feats=sel, pred=tem["target_predictions"].values, secs=time.time() - t0, tem=tem)
finally:
    os.chdir(cwd)
    apply_style()   # AutoViML switches matplotlib to a seaborn theme
for k, v in automl.items():
    print(f"{k}: {type(v['model']).__name__}, {len(v['feats'])} features, {v['secs']:.0f}s\n   {v['feats']}")
''')
code(r'''
for k, v in automl.items():
    res.append(score(k, v["pred"], v["secs"]))
    if "target_Ensembled_predictions" in v["tem"].columns:
        res.append(score(f"{k} (AutoViML ensemble)", v["tem"]["target_Ensembled_predictions"].values))
R = pd.DataFrame(res).set_index("model").round(3)
display(Markdown("**Table 10.** Hold-out results, 24-hour-ahead PM2.5 forecast (March 2016 – February 2017). RMSE and MAE in µg/m³."))
R
''')
code(r'''
best = R.loc[[i for i in R.index if i in automl or i in ("Ridge", "HistGradientBoosting (default)")], "RMSE"].idxmin()
best_pred = automl[best]["pred"] if best in automl else (hgb.predict(te[FEATS]) if "Hist" in best else rg.predict(sc_m.transform(te[FEATS])))
pred_s = pd.Series(np.clip(best_pred, 0, None), index=te.index)
w = slice("2016-12-10", "2016-12-31")
fig, ax = plt.subplots(figsize=(9, 3))
tt = te.index[(te.index >= "2016-12-10") & (te.index < "2017-01-01")] + pd.Timedelta(hours=24)
ax.plot(tt, te.target.loc[w].values, color="black", lw=1.1, label="observed (t+24 h)")
ax.plot(tt, pred_s.loc[w].values, color="black", ls="--", lw=1.0, label=f"{best}")
ax.plot(tt, np.expm1(te.pm25_lag0.loc[w]).values, color="0.6", ls=":", lw=1.0, label="persistence")
ax.set_ylabel("PM2.5 (µg/m³)"); ax.legend(fontsize=8, loc="upper left")
savefig("bj_fig12_forecast", "24-hour-ahead forecasts during December 2016, including the 16-21 December red-alert episode.")
band = pd.cut(y_true, [0, 35, 75, 150, 250, 1000], labels=["0-35", "35-75", "75-150", "150-250", ">250"])
err = pd.DataFrame({"band": band, "best": (pred_s[EVAL] - y_true).abs(),
                    "persistence": (np.expm1(te.pm25_lag0[EVAL]) - y_true).abs()})
display(Markdown("**Table 11.** MAE (µg/m³) by observed pollution band."))
err.groupby("band", observed=True).agg(hours=("best", "size"), best=("best", "mean"), persistence=("persistence", "mean")).round(1)
''')
md(r"""
### 10.3 Effect of the forecast horizon
To put the 24-hour result in context, the gradient-boosting model is refitted with the same features for 1-hour and 6-hour horizons (Table 12).
""")
code(r'''
rows = []
for H in [1, 6, 24]:
    yH = p.shift(-H).reindex(X.index)
    ok = yH.notna() & measured.shift(-H).reindex(X.index).fillna(False)
    trH, teH = X[ok & (X.index < SPLIT)], X[ok & (X.index >= SPLIT)]
    yH_tr, yH_te = yH[trH.index], yH[teH.index]
    mH = HistGradientBoostingRegressor(random_state=RNG).fit(trH[FEATS], yH_tr)
    pr = mH.predict(teH[FEATS])
    rows.append([f"{H} h", r2_score(yH_te, np.expm1(teH.pm25_lag0)), r2_score(yH_te, pr),
                 mean_squared_error(yH_te, np.expm1(teH.pm25_lag0)) ** 0.5, mean_squared_error(yH_te, pr) ** 0.5])
display(Markdown("**Table 12.** Persistence versus gradient boosting by forecast horizon (test year)."))
pd.DataFrame(rows, columns=["horizon", "R2 persistence", "R2 HGB", "RMSE persistence", "RMSE HGB"]).set_index("horizon").round(3)
''')
code(r'''
m = automl["AutoViML - XGBoost"]["model"]
if hasattr(m, "feature_importances_"):
    imp = pd.Series(m.feature_importances_, index=automl["AutoViML - XGBoost"]["feats"]).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp.index, imp.values, color="0.5", edgecolor="black", lw=0.4)
    ax.set_xlabel("XGBoost feature importance"); ax.tick_params(axis="y", labelsize=8)
    savefig("bj_fig13_importance", "Top-15 feature importances of the AutoViML XGBoost forecaster.")
''')
md(OBS["results"])

md("## 11. Summary")
md(OBS["summary"])
code(r'''
clean.to_csv(ROOT / "data" / "beijing_dongsi_clean.csv")
R.to_csv(REP / "beijing_results.csv")
print("saved cleaned series and results")
''')

build(C, "part1/02_timeseries_beijing_air_quality.ipynb")
