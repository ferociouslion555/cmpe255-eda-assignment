# YouTube walkthrough scripts

The assignment requires videos that walk through the **code** and the **user journey** for both parts. Plan three videos (one long video with chapters also works). Upload each as *Unlisted* or *Public*, then paste the links into the table at the top of the main `README.md`.

Recording setup: OBS Studio, Zoom (record to computer), or QuickTime (*File → New Screen Recording*), at 1080p with the browser zoomed to 125%. Talk over the screen. Timings are approximate.

---

## Video 1: Part 1(i) Tabular EDA, Airbnb NYC (about 12 min)

| Time | Screen | What to say |
|---|---|---|
| 0:00 | GitHub repo page, README | "This is my CMPE 255 EDA assignment. Part 1 has two notebooks, tabular and time series; Part 2 uses the Gemini Data Science Agent." Show the folder layout. |
| 0:45 | Kaggle dataset page | Why Airbnb: mixed data types (ID, text, categories, coordinates, dates, counts) and real quality problems. |
| 1:30 | Notebook §0–1 (Tables 1–3) | The setup cell downloads data automatically. The semantic audit shows dtypes mislead (`id` is not numeric, `last_review` is a date). Read the quality checks: 11 zero prices, 14 stays > 365 nights, 10,052 missing review dates. |
| 3:00 | §2 Auto-EDA, open `reports/airbnb_ydata_profile.html` and `airbnb_sweetviz.html` in the browser | What each tool flags, and what auto-EDA cannot decide for you (it flags missing values but not why they are missing). |
| 4:30 | §3 Figures 1–7 | Missingness is structural; log transform of price; borough × room type; map; Spearman heatmap; availability spike at 0; review recency. One sentence per figure. |
| 6:00 | §5 Cleaning log (Table 6) | Each removal and its reason. |
| 6:45 | §6 Anomalies (Table 7, Figure 8) | Three detectors and majority vote; show the removed listings table (the $10,000 listings). |
| 7:45 | §7 Imputation benchmark (Table 9) | Masking experiment; why the final rule is still rpm = 0 for unreviewed listings. |
| 8:30 | §8 Clustering (Figures 9–10, Tables 10–11) | Silhouette choice, what the segments mean, and how clusters become features. |
| 9:30 | §9–10 Feature engineering and selection (Figure 11) | Out-of-fold neighbourhood encoding to avoid leakage; correlation filter; mutual information. |
| 10:30 | §11 AutoViML (Table 12, Figures 12–13) | AutoViML settings, models inside each run, best model, error by room type, feature importance. |
| 11:30 | §12 Summary | Three takeaways. |

## Video 2: Part 1(ii) Time-series EDA, Beijing air quality (about 12 min)

| Time | Screen | What to say |
|---|---|---|
| 0:00 | Notebook header | Dataset, 12 stations, Dongsi chosen; task = forecast PM2.5 24 h ahead. |
| 0:45 | §1 Gap analysis (Table 3, Figure 1) | Most gaps are 1–2 h, a few are > 12 h; this shapes the imputation choice. |
| 2:00 | §2 Auto-EDA report (`beijing_ydata_profile.html`, time-series mode) | Alerts, autocorrelation plots. |
| 3:00 | §3 Figures 2–6 | Trend over four years, diurnal/seasonal cycles, STL, ACF peak at 24 h, ADF/KPSS, wind direction effect, spatial correlation between stations. |
| 5:30 | §5 Anomalies (Table 7, Figure 7) | Faults (stuck sensor, PM2.5 > PM10, spikes) vs. genuine smog. Isolation Forest flags real episodes, which is why it is used only as a diagnostic. |
| 7:00 | §6 Imputation benchmark (Table 8, Figure 8) | Realistic simulated gaps; error grows with gap length; hybrid rule. |
| 8:15 | §7 Clustering (Figures 9–10, Table 9) | Day types and their seasonality; station dendrogram. |
| 9:15 | §8–9 Features and selection (Figure 11) | Lags from ACF, regional feature, no look-ahead. |
| 10:15 | §10 Models (Tables 10–11, Figures 12–13) | Persistence baseline, chronological split, AutoViML vs baselines, December 2016 red-alert plot, error by pollution band. |
| 11:30 | §11 Summary | Takeaways. |

## Video 3: Part 2 Agentic EDA with the Gemini Data Science Agent (about 10 min)

This is the **user journey** video. Record it live while doing the steps in `part2_agentic_eda/README.md`.

| Time | Screen | What to say |
|---|---|---|
| 0:00 | Course slide 210 and Part 2 README | Which tool and why (Section 1 table). |
| 0:45 | Blank Colab notebook → upload CSV → open Gemini panel | Steps 1–4 of the guide. |
| 1:30 | Paste prompt A1 → plan appears | Read the plan aloud. Point out anything missing and ask the agent to add it. |
| 2:30 | Accept & run; let it work (speed up the video ×4 in editing) | Narrate: the agent writes and executes cells and fixes its own errors. |
| 4:30 | Scroll through generated notebook | Point out where it agrees and disagrees with Part 1 (missingness, anomalies, imputation). |
| 5:30 | Prompts A2–A3 | The agent critiques itself; leakage check. |
| 6:30 | Dataset B: upload, prompt B1, plan, run (sped up) | Same journey for the time series. |
| 8:00 | Prompt B2 (leakage check) | Did it use a chronological split? |
| 8:45 | Comparison table P2-1 | Fill in live or show the completed version: strengths, mistakes, when to trust an agent. |
| 9:30 | Save to GitHub | *File → Save a copy in GitHub*, show the file in the repo. |
