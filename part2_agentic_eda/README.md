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

The agent was run on the Airbnb dataset with prompts A1–A3; its notebook is [`agent_notebooks/agentic_eda_airbnb.ipynb`](agent_notebooks/agentic_eda_airbnb.ipynb) (cell numbers below refer to it). The Beijing prompts (B1–B2) were not run, so the time-series rows compare against Part 1 only.

**Table P2-1.** Manual (Part 1) versus agent-generated EDA on the same Airbnb data.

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
| Time series: chronological split | Yes | not run |
| Time series: faults vs genuine episodes distinguished | Yes: stuck sensor, PM2.5 > PM10 with cross-station check, Hampel; Isolation Forest only diagnostic (Section 5) | not run |
| Best hold-out score (Beijing, RMSE µg/m³, 24 h ahead) | 78.9 (R² 0.25), AutoViML random forest; persistence 96.5 | not run |

## 6. Observations

1. **Speed and coverage.** From one detailed prompt, the agent produced a complete, runnable notebook covering all nine requested steps in minutes. The plan-then-execute interface makes its intended steps visible before any code runs.
2. **It follows instructions literally.** When the prompt named a check (missingness against `number_of_reviews`), the agent ran it correctly and imputed `reviews_per_month` with zero. When the prompt asked for two anomaly detectors, it ran both but did not base the removal on either, and the IQR rule was applied to the raw, highly skewed price.
3. **Judgement calls are the weak point.** The k range for clustering stopped where the silhouette was still increasing, the distance feature was computed in degrees, and invalid minimum stays were missed. None of these raises an error, so none was corrected by the agent's self-repair loop.
4. **Self-critique helps, but only partly.** Prompt A2 found and fixed a real leakage issue (scaling, clustering and feature selection fitted before the split). It did not revisit the cleaning decisions in item 2.
5. **Accuracy.** The agent's best model (R² 0.577) is clearly below the Part 1 best (R² 0.650) on the same data and target. The gap is consistent with Part 1's richer features (out-of-fold neighbourhood encoding, behavioural segments) and more careful cleaning.
6. **Conclusion.** The agent is a fast and useful first draft. Its output is reliable where the prompt states exactly what to check, and it needs human review wherever a decision depends on the data's semantics.
