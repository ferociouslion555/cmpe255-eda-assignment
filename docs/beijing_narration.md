# Video 2 narration: Part 1(ii), Beijing Air Quality Time Series

Target length is about 12 minutes. Open the notebook in Colab:
https://colab.research.google.com/github/ferociouslion555/cmpe255-eda-assignment/blob/main/part1/02_timeseries_beijing_air_quality.ipynb

Lines in *italics* are actions; quoted lines are what to say. All numbers match the saved notebook outputs.

---

## 0:00 Introduction (header cell and pipeline table)
*Show the title cell and scroll to the pipeline table.*

"This is Part 1(ii) of my CMPE 255 EDA assignment: the time-series dataset. It is the Beijing Multi-Site Air-Quality data from Kaggle: hourly readings from 12 monitoring stations between March 2013 and February 2017. There are six pollutants, PM2.5, PM10, SO₂, NO₂, CO and ozone, and six weather variables, 420,768 rows in total."

"I focus on the Dongsi station in central Beijing. The task is to forecast PM2.5 24 hours ahead using only information available now."

"I chose this dataset because it has the problems time-series preparation is meant to solve: gaps from 1 to 58 hours, stuck sensors, physically impossible readings, instrument ceilings, strong seasonality, and extreme smog episodes that are *real* and must not be deleted as outliers. The table maps each assignment requirement to a section of the notebook."

## 0:45 Setup and audit (Section 0–1, Tables 1–3, Figure 1)
*Run or show the setup and loading cells.*

"The setup cell installs the packages and downloads the data automatically. For a time series, the first check is whether the time index is complete. All 35,064 hourly timestamps are present with no duplicates, so no rows need to be inserted."

*Table 1 and Table 3.*

"Missing values are in the pollutant columns: CO is missing 9.1%, NO₂ 4.6%, PM2.5 2.1%. What matters is *how* they are missing. PM2.5 has 214 gaps; most are one hour long and the longest is 58 hours. CO and NO₂, in contrast, have outages lasting up to 1,517 hours. That difference decides the imputation strategy later."

*Table 2.*

"The summary statistics show two suspicious values: ozone reaches 1,071 against a 99th percentile of 230, and CO stops at exactly 10,000, which looks like an instrument ceiling."

## 2:00 Automated EDA (Section 2; open `beijing_ydata_profile.html` in the browser)
"ydata-profiling has a time-series mode. It raised 30 alerts, including a 'non-stationary' flag on every variable. Later, the formal ADF and KPSS tests show the series *is* stationary around its seasonal pattern. The profiler confuses strong seasonality with non-stationarity, which is a good example of why automated alerts are a starting point, not a conclusion. AutoViz generated 55 scatter plots against PM2.5."

*Spend about 30 seconds scrolling the HTML report: overview, alerts, PM2.5 variable.*

## 3:00 Manual EDA (Section 3, Figures 2–6)
*Figure 2.* "The daily series is dominated by short, intense episodes. Daily means exceed 400 µg/m³ in several winters, and the worst is December 2015. The annual mean fell from 93 to 80 and then rose again to 88 in the last year, which is my test year. So the forecast is tested on a *more* polluted year than it was trained on."

*Figure 3.* "Seasonality: in winter, PM2.5 peaks around midnight at about 128, which is consistent with night-time heating and a shallow boundary layer. In summer the daily cycle is almost flat. The cold season isn't uniformly worse; it has more *extreme* episodes."

*Figures 4–5 and Table 5.* "The STL decomposition puts most of the variance in the residual, meaning multi-day episodes, not in trend or yearly season. The autocorrelation is 0.957 at one hour but only 0.333 at 24 hours. That single number explains why a 24-hour forecast is hard. Both stationarity tests agree the series is stationary, so no differencing is needed."

*Figure 6.* "Wind is the main cleaning mechanism. Mean PM2.5 drops from 117 in calm conditions to 27 above 5 metres per second. North-westerly winds bring the cleanest air, about 35, and easterly winds the dirtiest, about 115."

*Section 3.5 and Table 6.* "Across the 12 stations, hourly PM2.5 is highly correlated, median 0.885. I use that twice: to validate suspicious readings and as a regional forecasting feature."

## 5:00 Anomaly detection (Section 5, Table 7, Figure 7)
"Here is the key decision of this notebook. Extreme values in Beijing are usually real smog, so I don't remove statistical outliers. I only remove *measurement faults*."

"Four rules: stuck sensors repeating the same value for six or more hours; PM2.5 larger than PM10, which is physically impossible because PM2.5 is part of PM10; instrument limits; and isolated one- or two-hour spikes with a Hampel filter."

"The interesting one is PM2.5 greater than PM10: 1,106 hours. But which sensor is wrong? I compared Dongsi's PM2.5 with the median of the other 11 stations. In 93% of cases PM2.5 agreed with the city, so PM10 was the faulty sensor, and only PM10 was cleared. A blanket rule would have deleted about a thousand valid PM2.5 readings."

*Isolation Forest output.* "For comparison, Isolation Forest flagged 351 hours, many of them on real high-pollution days. That's why I use it only as a diagnostic: it can't tell a fault from a smog episode."

*Figure 7.* "The crosses are removed points: short jumps that return to baseline. The multi-day build-ups are untouched."

## 6:45 Imputation (Section 6, Table 8, Figure 8)
"I benchmarked six imputation methods by hiding real values in gaps whose lengths are drawn from the actual gap distribution: 1,524 hours in 285 gaps."

"No single method wins. For gaps of up to three hours, interpolation in time is best, with errors around 7 to 9 µg/m³. For longer gaps, KNN, which uses the other pollutants and the weather at that same hour, is clearly best: 13.1 against 18.7 for linear interpolation at 4 to 12 hours. Copying yesterday's value is the worst, because the series forgets most of itself within a day. So the final rule is a hybrid: linear interpolation for short gaps, KNN for long ones."

## 8:00 Clustering (Section 7, Figures 9–10, Table 9)
"I clustered each day's 24-hour PM2.5 profile with K-Means. The silhouette score is highest at k = 2, but that only separates clean from polluted days. With k = 4 I get four meaningful day types: clean, moderate, severe, and a *clearing day*, polluted at midnight and clean by afternoon. That is the signature of a cold front. I accept a lower silhouette for that interpretability, and yesterday's day type becomes a forecasting feature."

*Table 9.* "Winter is the most polarised season: it has the most clean days *and* the most severe days, 32% each. It alternates between stagnation and clean-out."

*Figure 10.* "Clustering the 12 stations splits Beijing into an urban group, which includes Dongsi, and four northern suburban stations."

## 9:00 Features and selection (Sections 8–9, Figure 11)
"The target is PM2.5 24 hours ahead, in µg/m³. Every feature uses only information available now: lags up to a week, rolling means and maxima, other pollutants, weather, wind components, pressure change, calendar terms, the regional mean of the other stations, and yesterday's day type."

"For selection, I removed near-duplicate features with correlation above 0.95 and ranked the rest by mutual information. The top features are season, the 24-hour maximum, and the regional level. Hour of day and weekday carry almost nothing for a 24-hour horizon. 35 features remain."

## 9:45 Models (Section 10, Tables 10–12, Figures 12–13)
"Evaluation uses a chronological split: three years for training, the final year for testing, and only hours whose target was actually measured are scored. Imputed values never count as ground truth."

*Table 10.* "Persistence, which simply repeats the current value, scores R² of −0.12, worse than predicting the average. AutoViML's random forest is the best model: RMSE 78.9 µg/m³ and R² 0.25, 18% better than persistence. Ridge and gradient boosting are close behind at about 80.6. AutoViML's XGBoost took 46 minutes to tune and scored 81.8."

"The table also includes a model trained on the log of PM2.5. It scored R² of only 0.01, because back-transforming underestimates the episodes. That's why the target is kept in raw units."

*Table 11 and Figure 12.* "Errors depend on the pollution level. In the 75 to 150 range, the model roughly halves the persistence error. Above 250, it does worse, because it smooths the forecast and misses the December 2016 red-alert peaks of 450 to 590."

*Table 12.* "At one hour ahead persistence is nearly perfect, R² 0.95. At six hours, the model improves R² from 0.55 to 0.65; at 24 hours, from −0.12 to 0.24."

*Figure 13.* "The most important features match the mutual-information ranking: season, recent maximum, regional level, and NO₂."

## 11:15 Summary (Section 11)
"To summarise:
1. The cross-station check kept about a thousand valid readings that a simple rule would have deleted.
2. Outlier detectors like Isolation Forest can't distinguish faults from real smog, so fault rules were used instead.
3. The best imputation method depends on gap length, so I used a hybrid of linear interpolation and KNN.
4. Daily profiles form four day types, and winter alternates between clean and severe.
5. AutoViML's random forest beats persistence by 18% at 24 hours, but extreme peaks need weather-forecast inputs that this dataset doesn't contain.

Thank you."

---

## YouTube details

**Title**
```
Time Series EDA, Data Preparation & AutoML: Beijing Air Quality PM2.5 Forecast (AutoViML) | CMPE 255 Data Mining – Part 1(ii)
```

**Description**
```
Code walkthrough and user journey for Part 1(ii) of my CMPE 255 Data Mining (SJSU, Fall 2026) exploratory data analysis assignment.

Dataset: Beijing Multi-Site Air-Quality Data 2013–2017 (Kaggle), hourly readings from 12 stations
Task: forecast PM2.5 at the Dongsi station 24 hours ahead

What's covered:
• Time-index audit and gap-length analysis
• Automated EDA (ydata-profiling time-series mode, AutoViz)
• Seasonality, STL decomposition, ACF/PACF, ADF and KPSS tests, wind and inter-station analysis
• Anomaly detection: sensor faults vs genuine smog episodes, cross-station validation, Hampel filter, Isolation Forest
• Imputation benchmark on realistic simulated gaps (6 methods) and a hybrid linear/KNN strategy
• Clustering of daily PM2.5 profiles (K-Means) and of stations (hierarchical)
• Lag, rolling, wind, calendar and regional features; mutual-information selection
• Baselines vs AutoML with AutoViML on a chronological train/test split

Result: AutoViML random forest RMSE 78.9 µg/m³ (R² 0.25), 18% better than persistence

GitHub repo: https://github.com/ferociouslion555/cmpe255-eda-assignment
Notebook: https://github.com/ferociouslion555/cmpe255-eda-assignment/blob/main/part1/02_timeseries_beijing_air_quality.ipynb

Chapters:
0:00 Introduction and dataset
0:45 Data audit and gaps
2:00 Automated EDA
3:00 Manual EDA: trend, seasonality, STL, drivers
5:00 Anomaly detection
6:45 Imputation benchmark
8:00 Clustering
9:00 Feature engineering and selection
9:45 Models and AutoViML
11:15 Summary
```

**Tags**
```
time series analysis, exploratory data analysis, EDA, air quality, PM2.5 forecasting, Beijing, data preprocessing, missing data imputation, anomaly detection, STL decomposition, AutoML, AutoViML, ydata-profiling, KMeans clustering, Kaggle, data mining, Google Colab, Python, machine learning
```
