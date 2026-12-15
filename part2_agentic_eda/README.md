# Part 2: Agentic EDA with the Gemini Data Science Agent in Colab

## 1. Tool selection

The course deck (slide 210) points to the **Data Science Agent in Colab** ([Google Developers Blog, March 2025](https://developers.googleblog.com/en/data-science-agent-in-colab-with-gemini/)). We chose it over the other agentic options for three reasons:

| Criterion | Gemini Data Science Agent (Colab) | Open-source agent (PandasAI / LangChain pandas agent) | automl-agent (slide 205) |
|---|---|---|---|
| Interface | Natural-language prompt in the Colab side panel | Python API, needs an LLM key | Research code, needs an LLM key |
| Output | A full, editable notebook built from a multi-step plan | Single answers or charts per question | AutoML pipeline, little EDA |
| Human control | Plan shown before execution; each step accepted or edited | Implicit | Limited |
| Reproducibility | Generated code stays in the notebook and can be re-run | Code hidden unless logged | Logged |
| Cost | Free Colab tier | API usage | API usage |

The main factor is that the agent writes an ordinary notebook, so its EDA can be checked line by line against the manual EDA from Part 1.

## 2. Inputs

To compare the two approaches, the agent receives the **same raw data** as Part 1:

| File | Rows | Used for |
|---|---|---|
| `input/AB_NYC_2019.csv` | 48,895 | Tabular EDA (Part 1(i) counterpart) |
| `input/beijing_dongsi_hourly.csv` | 35,064 | Time-series EDA (Part 1(ii) counterpart) |

## 3. How to run it (about 20 minutes per dataset)

1. Open <https://colab.research.google.com> and choose **File → New notebook in Drive**. Sign in with a personal Google account (age 18+). The agent may not be enabled for SJSU Workspace accounts.
2. Rename the notebook `agentic_eda_airbnb.ipynb`.
3. Click the **folder icon** in the left bar → **Upload** → select `part2_agentic_eda/input/AB_NYC_2019.csv`.
4. Click the **Gemini (spark) button** at the bottom or top-right of the notebook to open the chat panel.
5. Paste **Prompt A1** (below) and send. The agent replies with a **plan**. Read it, and if a required step is missing, ask it to add that step before accepting.
6. Click **Accept & run** (or **Execute plan**). The agent writes and runs the cells. When a cell fails, it usually fixes the error on its own; if it stops, click **Fix error** or reply "continue".
7. When it finishes, send the follow-up prompts **A2–A4** one at a time.
8. Use **File → Download → Download .ipynb**, then copy the file into `part2_agentic_eda/agent_notebooks/`. Alternatively, use **File → Save a copy in GitHub** and choose the `cmpe255-eda-assignment` repository with the path `part2_agentic_eda/agent_notebooks/agentic_eda_airbnb.ipynb`.
9. Take 4–6 screenshots (prompt, plan, a few generated charts) and save them in `part2_agentic_eda/screenshots/`.
10. Repeat steps 1–9 for the time series with `beijing_dongsi_hourly.csv` and prompts **B1–B4**, saving the notebook as `agentic_eda_beijing.ipynb`.

Record the screen during steps 5–7 for the YouTube video (see `docs/video_scripts.md`).

## 4. Prompts

### Dataset A: Airbnb NYC 2019 (tabular)

**A1 (main task)**
```
You are a data scientist. Using AB_NYC_2019.csv (New York City Airbnb listings, 2019), perform a complete exploratory data analysis and data preparation with the goal of predicting nightly price.
1. Load the data, report shape, dtypes, and the semantic type of each column (identifier, text, categorical, geographic, date, numeric).
2. Quantify missing values and explain whether they are random or structural (check last_review and reviews_per_month against number_of_reviews).
3. Analyse the price distribution, including zero and extreme prices, and decide on a transform.
4. Visualise price by neighbourhood_group and room_type, plot the listings on latitude/longitude coloured by price, and show a correlation heatmap.
5. Detect anomalies with both the IQR rule and Isolation Forest, show how many rows each flags, and remove only justified ones.
6. Impute missing values and justify each choice.
7. Cluster the listings (K-Means, choose k with the silhouette score) and describe each cluster.
8. Engineer features (distance to Times Square, text features from name, log transforms) and select features with mutual information.
9. Train and compare at least three regression models on log price, reporting RMSE, MAE and R2 on a 20% hold-out set.
Summarise the key insights in a markdown cell at the end.
```

**A2 (critique)**
```
Review the analysis you just produced. List any data-leakage risks, questionable cleaning decisions, or steps where the evidence does not support the conclusion, and fix them in new cells.
```

**A3 (deeper insight)**
```
Which neighbourhoods are the most over- and under-priced relative to the model's prediction? Show the top 10 of each with counts, and explain what the model might be missing.
```

**A4 (report)**
```
Write a concise markdown summary of the EDA findings as a table with columns: finding, evidence (number or chart), and preparation decision taken.
```

### Dataset B: Beijing Dongsi hourly air quality (time series)

**B1 (main task)**
```
Using beijing_dongsi_hourly.csv (hourly air quality at the Dongsi station in Beijing, March 2013 to February 2017; columns year, month, day, hour, PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, wd, WSPM), perform a time-series EDA and data preparation for forecasting PM2.5 24 hours ahead.
1. Build a datetime index, check that it is complete and regular, and analyse the gap-length distribution of missing values.
2. Plot the series with a rolling mean, the diurnal profile by season, the weekday profile, and monthly boxplots.
3. Run an STL decomposition, ACF/PACF plots, and ADF and KPSS stationarity tests.
4. Detect measurement faults (stuck sensors, PM2.5 greater than PM10, implausible spikes) separately from genuine pollution episodes, and justify what you remove.
5. Compare at least three imputation methods by masking known values, then apply the best one.
6. Cluster daily 24-hour PM2.5 profiles with K-Means and describe the day types.
7. Create lag, rolling, calendar and wind features, then select features.
8. Train a persistence baseline and at least two ML models with a chronological train/test split (test = the last 12 months), and report RMSE and MAE in µg/m3.
Summarise the key insights at the end.
```

**B2 (critique)**
```
Check your pipeline for look-ahead leakage (features or scaling that use future information) and for any random train/test split. Fix any problems and re-run the evaluation.
```

**B3 (deeper insight)**
```
How does forecast error change across pollution bands (0-35, 35-75, 75-150, 150-250, >250 µg/m3)? Plot the forecast against observations for December 2016.
```

**B4 (report)**
```
Write a markdown table summarising each EDA finding, its evidence, and the preparation decision taken.
```

## 5. Comparison: agentic vs. manual EDA

The agent was run on both datasets. Its notebooks are [`agent_notebooks/agentic_eda_airbnb.ipynb`](agent_notebooks/agentic_eda_airbnb.ipynb) (prompts A1–A3) and [`agent_notebooks/agentic_eda_beijing.ipynb`](agent_notebooks/agentic_eda_beijing.ipynb) (prompts B1–B2); cell numbers below refer to them.

**Table P2-1.** Manual (Part 1) versus agent-generated EDA on the Airbnb data.

| Aspect | Part 1 (manual + auto-EDA + AutoViML) | Gemini Data Science Agent |
|---|---|---|
| Time to a first complete EDA | about one day of work | minutes, from a single prompt (A1) |
| Semantic column types | Audit table (Table 1) | Yes, semantic-type table (cell 3) |
| Structural missingness of `last_review` identified | Yes (Section 3.1) | Yes, when prompted: confirmed all 10,052 missing values have zero reviews (cell 5) |
| Imputation of review fields | `reviews_per_month` → 0; `last_review` → days since last review + `has_reviews` flag | `reviews_per_month` → 0 (correct); `last_review` → dummy far-past date, no indicator (cell 14) |
| Imputation choice backed by an experiment | Yes, masked benchmark of three imputers (Table 9) | No; rule-based only |
| Invalid values ($0 price, min nights > 365) | Both removed (25 rows, Table 6) | $0 removed; min nights > 365 not handled |
| Anomaly method | IQR on log price per room type + Isolation Forest + LOF, majority vote; 133 removed | Global IQR on raw price flagged 2,972 (6%) and Isolation Forest flagged 978, but **neither was used**: rows were removed with a hand-picked cap 0 < price < 2,500 (88 removed, cell 12) |
| Clustering | Spatial (k = 12) and behavioural (k = 3) K-Means; silhouette over a wide k range | Spatial K-Means only; k searched over 2–5 and k = 5 chosen at the edge of the range while the silhouette was still rising (cell 16) |
| Feature engineering | Haversine distances (km), keywords, out-of-fold neighbourhood encoding, cluster labels | Euclidean distance to Times Square in degrees, title length/keywords, log transforms, cluster dummies |
| Leakage control | Split before any target-based or fitted step | First version fitted scaling, clustering and mutual information on all rows; prompt A2 made it re-do these on the training split only (cells 21–25) |
| Best hold-out score (RMSE on log price) | **0.405 (R² 0.650)**, HistGradientBoosting; AutoViML XGBoost 0.42 | 0.438 (R² 0.577), Gradient Boosting (cell 25) |
| Follow-up analysis (A3) | — | Ranked over- and under-priced neighbourhoods, but several groups have only 5–6 test listings, so the ranking is noisy (cell 27) |
| Errors the agent fixed itself | — | Leakage after the A2 self-critique (the scores barely changed: R² 0.5765 → 0.5765) |
| Errors a human had to catch | — | Unused anomaly detectors and arbitrary price cap; global IQR on a skewed target; min nights > 365; truncated k search; distance in degrees |

**Table P2-2.** Manual (Part 1) versus agent-generated EDA on the Beijing (Dongsi) time series.

| Aspect | Part 1 (manual + auto-EDA + AutoViML) | Gemini Data Science Agent |
|---|---|---|
| Index completeness and gap analysis | 35,064 hours, complete; 214 PM2.5 gaps, median 1 h, max 58 h | Same result: complete index, 214 gaps, median 1 h, max 58 h (cell 3) |
| STL, ACF/PACF, ADF/KPSS | STL with yearly period on daily data; both tests indicate stationarity | STL with a 24-h period on hourly data; ADF p ≈ 0, KPSS p = 0.10, same conclusion (cell 5) |
| Stuck-sensor rule | ≥ 6 identical hours *above* the 5th percentile; 6 PM2.5 values (detection-limit plateaus kept) | ≥ 6 identical hours with no floor; 282 hours cleared, including genuine clean-air readings at the 3 µg/m³ detection limit (cell 6) |
| PM2.5 > PM10 conflicts | 20% tolerance; cross-station check showed PM10 was faulty in 93% of 1,106 hours, so mostly PM10 cleared | 1% tolerance; PM2.5 cleared in all 2,133 hours, no check of which sensor was wrong (cell 6) |
| Total PM2.5 values set to missing by fault rules | 161 | 2,410 (750 → 3,160 missing) |
| Faults vs genuine episodes | Explicit; Isolation Forest kept as a diagnostic only | Fault rules only, no statistical outlier deletion (consistent with the prompt) |
| Imputation benchmark | 6 methods on simulated gaps drawn from the real gap-length distribution, scored by gap length | 3 methods (linear, 24-h rolling mean, forward fill) on randomly masked *single* hours; linear chosen (MAE 7.0) (cell 7) |
| Final imputation | Linear ≤ 3 h, multivariate KNN for longer gaps | Linear interpolation for all gaps, including the 58-h gap |
| Clustering of daily profiles | K-Means, k chosen by silhouette and interpretability (k = 4); seasonal shares; station clustering | K-Means with fixed k = 3, no model selection (cell 8) |
| Features | Lags to 168 h, rolling stats, co-pollutants, weather, wind u/v, pressure change, calendar, regional mean, previous day type (35 kept) | Lags 1–24 h, rolling stats, calendar, wind u/v, weather (20); no co-pollutants or regional information (cell 9) |
| Chronological split / leakage | Yes; only measured targets scored | Yes, test = last 12 months; causal forward-fill of features. Targets are taken from the imputed series, so interpolated values are scored as ground truth |
| Persistence baseline | Value at *t* (RMSE 96.5) | Value at *t − 24* used to predict *t + 24*, a 48-hour persistence, although the code comment says "current PM2.5 at t". RMSE 112.3 inflates the agent's apparent gain (cell 10) |
| Best 24-h forecast | **RMSE 78.9 µg/m³**, AutoViML random forest | RMSE 80.8 µg/m³, random forest; LightGBM 81.1 (cell 10). Not strictly comparable: different scored hours |
| Errors a human had to catch | — | Wrong persistence lag; no detection-limit exception; PM2.5 cleared on every PM2.5 > PM10 conflict; single-hour masking favours linear imputation; fixed k; imputed values used as targets |

## 6. Observations

1. **Speed and coverage.** From one detailed prompt per dataset, the agent produced complete, runnable notebooks covering every requested step in minutes. The plan-then-execute interface makes its intended steps visible before any code runs.
2. **Mechanical steps are reliable.** Where a step has one correct procedure (index completeness, gap statistics, stationarity tests, a chronological split, causal rolling features), the agent's results match Part 1 exactly, including 214 gaps with a maximum of 58 h and the same ADF/KPSS conclusion.
3. **Judgement calls are the weak point.** On Airbnb it ran two anomaly detectors and then removed rows with an arbitrary price cap; on Beijing it cleared PM2.5 in all 2,133 PM2.5 > PM10 conflicts and in detection-limit plateaus. That turned 750 missing values into 3,160, whereas the cross-station check in Part 1 showed PM10 was the faulty sensor in 93% of conflicts.
4. **Subtle errors pass silently.** The Beijing persistence baseline uses the value from 24 hours *before* the current hour, so it is a 48-hour persistence, contradicting the code's own comment. Likewise the benchmark masks single hours, which favours linear interpolation. None of these raise an error, so the agent's self-repair loop cannot catch them.
5. **Self-critique helps, but only partly.** Prompt A2 found and fixed a real leakage issue on Airbnb (scaling, clustering and feature selection fitted before the split). It did not revisit cleaning decisions.
6. **Accuracy.** On Airbnb the agent's best model (R² 0.577) is clearly below Part 1 (R² 0.650). On Beijing its best RMSE (80.8 µg/m³) is close to Part 1 (78.9), helped by the strong signal in lagged PM2.5, but it relies on imputed targets and an inflated baseline.
7. **Conclusion.** The agent is a fast and useful first draft. It is reliable for standard, well-specified procedures, but it needs human review wherever a decision depends on the data's semantics or on the evaluation protocol.
