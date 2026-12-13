OBS = {
"audit": r"""
**Observations.** The time index is complete: all 35,064 hourly timestamps are present and none is duplicated, so no rows need to be inserted. Missing values are concentrated in the pollutant columns (Table 1). CO is the worst (9.1%), followed by NO₂ (4.6%) and PM2.5 (2.1%); the weather columns miss only 20 hours. The gap structure differs by variable (Table 3). PM2.5 has 214 gaps with a median length of 1 hour and a maximum of 58 hours, and only 388 PM2.5 hours fall in gaps longer than 12 hours. NO₂ and CO instead contain long outages of 900 and 1,517 hours. In 451 hours all six pollutants are missing together, which points to station-level outages rather than individual sensor faults. Table 2 also shows suspicious extremes: O₃ reaches 1,071 µg/m³ against a 99th percentile of 230, and CO stops at exactly 10,000 µg/m³, which looks like an instrument ceiling.
""",
"auto_eda": r"""
**Observations.** ydata-profiling in time-series mode raised 30 alerts: missing values in all six pollutants, a "non-stationary" and a "seasonal" flag for every pollutant and weather variable, and 96.0% zeros in `RAIN`. The non-stationarity alert conflicts with the formal tests in Table 5, where the ADF test rejects a unit root (p < 0.001) and the KPSS test does not reject stationarity at the 5% level (p = 0.078 hourly). The profiler flags the strong seasonality as non-stationarity, so its alerts are a starting point rather than a conclusion. AutoViz typed `wd` correctly as categorical and generated 55 pairwise scatter plots against PM2.5.
""",
"trend": r"""
**Observations.** Figure 2 shows a series dominated by short, intense episodes rather than a smooth trend. Daily means rise above 400 µg/m³ in several winters, and the highest values occur in December 2015. The 30-day rolling mean peaks every winter and falls to roughly 30–60 µg/m³ in late summer. Annual means fall from 93.2 µg/m³ (2013–14) to 79.5 µg/m³ (2015–16) and then rise again to 88.1 µg/m³ in 2016–17 (Table 4). The share of days above the 75 µg/m³ national standard follows the same path (48.8% → 37.7% → 44.1%). The test year used in Section 10 is therefore *more* polluted than the last training year, which makes the forecasting task harder.
""",
"seasonality": r"""
**Observations.** The daily cycle depends on the season (Figure 3a). In winter, mean PM2.5 rises through the evening to about 128 µg/m³ around midnight and falls to about 81 µg/m³ late in the morning. This pattern matches night-time heating emissions combined with a shallow nocturnal boundary layer. In summer the cycle is almost flat at 64–75 µg/m³. By weekday, Monday has the lowest mean (78 µg/m³) and Saturday the highest (95 µg/m³) (Figure 3b). Monthly medians vary less than the monthly spread (Figure 3c): October to March show far wider upper whiskers, so the cold season is characterised by more frequent extreme episodes rather than a uniformly higher level.
""",
"stl": r"""
**Observations.** The STL decomposition (Figure 4) attributes little variance to trend (strength 0.01) and only a modest share to yearly seasonality (strength 0.27); most of the daily variance is in the residual, that is, in episodes lasting a few days. Hourly autocorrelation is very high at lag 1 (0.957), falls to 0.333 at lag 24 and to 0.071 at lag 48, and is negligible at one week (0.017). The ACF decays smoothly to zero at about 55 hours without a visible 24-hour peak, and the PACF cuts off after lag 1 (Figure 5). Both features describe a persistent, AR(1)-like process: the daily cycle in Figure 3a is real but small compared with multi-day episodes. Two consequences follow for the 24-hour forecast: the most recent value is far less useful 24 hours ahead than one hour ahead, and lagged and rolling features beyond about 72 hours are unlikely to help. Both stationarity tests agree that the log series is stationary around a seasonal mean (Table 5), so no differencing is applied.
""",
"drivers": r"""
**Observations.** PM2.5 is strongly correlated with PM10 (ρ = 0.89) and CO (ρ = 0.84) and moderately with NO₂ (0.68) and SO₂ (0.60), which reflects shared combustion sources (Figure 6a). O₃ is negatively correlated with PM2.5 (−0.24) and NO₂ (−0.65) through photochemistry. Among the weather variables, wind speed is the strongest driver (ρ = −0.36). Mean PM2.5 falls from 116.5 µg/m³ when the wind is 1 m/s or less to 27.0 µg/m³ above 5 m/s. Direction matters as much as speed (Figure 6b): easterly and south-easterly winds bring the highest means (about 115 µg/m³), and north-westerly winds the lowest (about 35 µg/m³), consistent with clean, dry air arriving from the Mongolian plateau.
""",
"spatial": r"""
**Observations.** Hourly PM2.5 is highly synchronous across Beijing: the median correlation between station pairs is 0.885. Station means range from 66.0 µg/m³ at Dingling (suburban, north-west) to 86.2 µg/m³ at Dongsi (central). This synchrony has two uses: the other stations can validate a suspicious Dongsi reading (Section 5), and their mean is an informative regional feature for forecasting (Section 8).
""",
"eda_table": r"""
**Table 5b.** EDA findings and the preparation decisions they lead to.

| Finding | Evidence | Decision |
|---|---|---|
| Complete hourly index | 35,064 of 35,064 hours present | No resampling needed |
| Mostly short gaps, a few long ones | PM2.5 median gap 1 h, max 58 h; CO/NO₂ outages up to 1,517 h | Gap-length-aware imputation, benchmarked (Section 6) |
| Instrument limits and impossible values | O₃ = 1,071; CO capped at 10,000; PM2.5 > PM10 | Fault rules, not statistical outlier removal (Section 5) |
| Extreme values are real episodes | Daily means > 400 µg/m³ in winter (Figure 2) | Do not delete large values |
| Daily and yearly seasonality | Winter night peak, seasonal STL component (Figures 3–4) | Cyclical hour/day-of-year features, heating-season flag |
| Persistence decays within 2 days | ACF 0.957 (1 h), 0.333 (24 h), 0.071 (48 h) | Lags up to 72 h plus a weekly lag; rolling statistics |
| Ventilation drives clean-up | Wind speed ρ = −0.36; NW winds cleanest | Wind u/v components, pressure change |
| Stations move together | Median inter-station ρ = 0.885 | Regional feature and cross-station fault check |
| Heavy right tail | Mean 86 vs median 61 µg/m³ | Log-transform PM2.5 inputs |
""",
"anomaly": r"""
**Observations.** Table 7 shows that faults are rare once detection-limit plateaus are excluded. Only 6 PM2.5, 17 PM10 and 5 NO₂ values belong to stuck-sensor runs; O₃ is the exception, with 521 values. PM2.5 exceeded PM10 by more than 20% in 1,106 hours. In 1,024 of them (93%), the Dongsi PM2.5 reading agreed with the median of the other 11 stations, so the PM10 reading was the faulty one and only PM10 was cleared. A rule that cleared both readings would have deleted about a thousand valid PM2.5 values. Five O₃ readings above 500 µg/m³, ten CO readings at the 10,000 µg/m³ ceiling and 73 isolated one-to-two-hour spikes (Hampel filter) were also cleared. Figure 7 shows the window with the most fault flags: the removed points are short jumps that return to the previous level, while multi-day build-ups are untouched.

Isolation Forest behaves differently. Its 351 flagged hours have a median PM2.5 of 60 µg/m³, essentially the overall median (61), and 29% of them fall on days with a daily mean above 150 µg/m³. The method therefore flags unusual *combinations* of weather and pollutant levels, including genuine episodes, rather than measurement errors. Deleting its flags would remove valid data from the very conditions a forecast must handle, so it is kept as a diagnostic only.
""",
"impute_bench": r"""
**Observations.** The benchmark hid 1,524 hours (4.3%) in 285 simulated gaps. No method wins at every gap length (Table 8, Figure 8):
* For **1–3 h gaps**, methods that use neighbouring values in time are best: the iterative imputer with ±1 h context (MAE 6.5 and 7.9 µg/m³), PCHIP (7.2, 8.9) and linear interpolation (7.6, 9.5).
* For **gaps longer than 3 h**, information from the same hour becomes more valuable than temporal neighbours, and the **KNN imputer** is clearly best: 13.1 µg/m³ for 4–12 h gaps and 21.8 µg/m³ for 13–48 h gaps, against 18.7 and 36.7 for linear interpolation. KNN uses the co-pollutants and weather at the missing hour.
* Forward fill and the seasonal naive method (value 24 h earlier) are the worst at every length. The 24-hour copy fails because the series loses most of its memory within a day (ACF 0.333 at lag 24).

Error grows with gap length for every method, which justifies analysing gaps by length rather than reporting a single average.
""",
"clusters": r"""
**Observations.** The silhouette score is highest at k = 2 (0.426) and drops to 0.292 at k = 4 (Figure 9a). The two-cluster solution only separates clean days from polluted days. With k = 4, four interpretable day types appear (Figure 9b; the legend labels follow mean level):
* **Type 0, clean** (359 days): below 35 µg/m³ all day.
* **Type 1, clearing day** (184 days): about 105 µg/m³ at midnight, falling to about 12 µg/m³ by mid-afternoon. This is the signature of a cold front or north-westerly wind flushing out an episode.
* **Type 2, moderate** (502 days): a flat 55–70 µg/m³.
* **Type 3, severe** (416 days): 145–160 µg/m³ around the clock.

We accept the lower silhouette in exchange for these distinctions, because type 1 in particular tells a forecaster that an episode is ending. The seasonal shares in Table 9 show that winter is the most polarised season: it has the largest share of both clean days (32%) and severe days (32%), whereas summer is dominated by moderate days (43%). Winter air quality therefore alternates between stagnation and clean-out, and its *mean* level hides this.

Station clustering (Figure 10) splits Beijing into two groups: the four northern suburban stations (Changping, Shunyi, Dingling, Huairou) and the eight urban stations, which include Dongsi. Within the urban group, Dongsi is closest to Nongzhanguan and Wanshouxigong. This grouping supports using the mean of the other stations as a regional feature, because most of them share Dongsi's pollution regime.
""",
"selection": r"""
**Observations.** The correlation filter removed the four most recent PM2.5 lags (t to t−3), which are almost identical to the 6-hour rolling mean (|ρ| > 0.95). In the mutual-information ranking (Figure 11), seasonal position (day of year), the maximum PM2.5 of the last 24 hours, the regional PM2.5 level and the 6-hour mean lead, followed by CO, PM10 and NO₂. Weekday, hour of day and the weekend flag carry almost no information about the value 24 hours later; `weekend` and `hour_cos` fall below the 0.01-nat threshold. Thirty-five features are kept.
""",
"results": r"""
**Observations.** A 24-hour PM2.5 forecast is hard. Persistence, the usual first baseline, does *worse* than predicting the mean (R² = −0.12), because the series loses most of its memory within a day (Section 3.3). Every learned model improves on it (Table 10). The best model is the **AutoViML random forest**: RMSE 78.9 µg/m³, MAE 55.2 µg/m³, R² = 0.25, an 18% lower RMSE than persistence. The AutoViML ensemble (RMSE 79.4) and the hand-built ridge and gradient-boosting models (80.6–80.7) follow closely. The AutoViML XGBoost model (RMSE 81.8) took 46 minutes to tune, against 2.7 minutes for the random forest and under one second for the baselines.

The log-target model scores R² = 0.01 on the original scale, against 0.22 for the same model trained on raw values. The reason is that back-transformation predicts something closer to a median and under-predicts episodes, which confirms the decision in Section 8.

The errors depend on the pollution level (Table 11). Between 35 and 150 µg/m³ the model roughly halves the persistence error (for example 30.9 vs 55.7 µg/m³ for 75–150). Above 250 µg/m³ it is *worse* than persistence (202.5 vs 147.3 µg/m³). Figure 12 shows why: the model produces a smoothed forecast that rarely exceeds 250 µg/m³, so it under-predicts the December 2016 red-alert peaks of 450–590 µg/m³ and lags the sudden clean-outs. The horizon comparison (Table 12) puts this in context. At 1 hour, persistence is already near-perfect (R² = 0.95) and the model adds nothing. At 6 hours the model raises R² from 0.55 to 0.65, and at 24 hours from −0.12 to 0.24.

The XGBoost importances (Figure 13) are spread across many features rather than dominated by one. The leading features are seasonal position, the 24-hour maximum, the regional level, NO₂ and the 24-hour change in the regional level, which matches the mutual-information ranking.

The main limitation is that every input is observed at time *t*. Whether an episode starts or ends within the next 24 hours depends largely on *future* weather (fronts, wind shifts), so numerical weather forecasts would be the most useful additional input.
""",
"summary": r"""
1. **Data quality.** The hourly index was complete, but the pollutant columns had gaps of 1 hour to 1,517 hours, as well as stuck sensors, instrument limits and PM2.5 > PM10 conflicts. A cross-station check showed that in 93% of those conflicts PM10, not PM2.5, was wrong, which kept about 1,000 valid PM2.5 readings that a blanket rule would have deleted.
2. **Anomalies versus episodes.** Fault rules removed fewer than 200 PM2.5 values. Isolation Forest flagged genuine pollution episodes as well as faults, so it was used only as a diagnostic.
3. **Imputation.** A benchmark on realistic simulated gaps showed that the best method depends on gap length. The final hybrid uses linear interpolation for gaps of up to 3 hours and multivariate KNN for longer gaps.
4. **Structure.** Daily profiles form four day types (clean, clearing, moderate, severe). Winter is the most polarised season, and the 12 stations split into an urban group and a northern suburban group.
5. **Forecasting.** For a 24-hour horizon, the AutoViML random forest reduces RMSE by 18% relative to persistence (R² 0.25 vs −0.12). Gains are largest at moderate pollution levels, and extreme peaks remain under-predicted without weather-forecast inputs.
""",
}
