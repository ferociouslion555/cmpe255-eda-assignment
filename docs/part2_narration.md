# Video 3 narration: Part 2, Agentic EDA with the Gemini Data Science Agent

Target length is about 10 minutes. Record the screen while you do the steps; speed up the waiting parts (×4) when editing.
Lines in *italics* are actions; quoted lines are what to say. Text in [brackets] is filled in with what the agent actually does.

**Before recording:** have `AB_NYC_2019.csv` and `beijing_dongsi_hourly.csv` downloaded from `part2_agentic_eda/input/` on GitHub (open each file, click **Download raw file**). Keep `part2_agentic_eda/README.md` open in another tab to copy the prompts.

---

## 0:00 Introduction (GitHub, `part2_agentic_eda/README.md`)
*Show the Part 2 README, Section 1 table.*

"Part 2 repeats the exploratory data analysis from Part 1, but this time an AI agent does the work instead of me. From the tools in the course slides, I chose the Data Science Agent in Google Colab, which is powered by Gemini. I picked it for three reasons: it takes a plain-English request, it shows a plan before running anything, and it produces an ordinary notebook, so I can check every line of its code against my manual analysis from Part 1."

"To make the comparison fair, the agent gets exactly the same raw data as Part 1: the NYC Airbnb listings and the Beijing air-quality series."

## 0:45 Setting up (Colab)
*colab.research.google.com → File → New notebook in Drive → rename to `agentic_eda_airbnb.ipynb`.*
*Folder icon → Upload → `AB_NYC_2019.csv`.*
*Click the Gemini button to open the agent panel.*

"The setup is the whole user journey on the human side: create a blank notebook, upload the CSV, and open the Gemini panel. No code is written by me."

## 1:30 Prompt and plan, Airbnb
*Paste prompt A1 and send.*

"My prompt is deliberately specific. It asks for the same nine steps as Part 1: data types, missing-value analysis, price distribution, visualisations, anomaly detection with two methods, imputation, clustering with the silhouette score, feature engineering and selection, and at least three models evaluated on a 20% hold-out set."

*Plan appears. Read it aloud briefly.*

"Before running anything, the agent proposes a plan. This is the main control point for the user. [Say whether every step is there. If a step is missing, type: 'Add a step for X' and show the revised plan.]"

## 2:30 Execution (speed up in editing)
*Click Accept & run / Execute plan.*

"Now the agent writes and executes each cell on its own. [Point out any moment where a cell fails and the agent fixes itself: 'Here a cell failed with … and the agent corrected it without my help.']"

## 4:00 Reviewing the agent's Airbnb analysis
*Scroll through the generated notebook and stop at these points:*

1. **Missing values.** "Part 1 found that `last_review` and `reviews_per_month` are missing only for listings with zero reviews, so they should be filled with zero, not estimated. The agent [did / did not] notice this; it [filled them with zero / used the mean / the median]."
2. **Invalid values.** "Part 1 removed 11 zero-price listings and 14 with minimum stays over a year. The agent [handled / ignored] these."
3. **Anomalies.** "Part 1 used a three-detector vote and removed 133 listings. The agent used [method] and removed [n] rows."
4. **Clustering.** "The agent chose k = [ ] with silhouette [ ]; Part 1 used spatial and behavioural clustering."
5. **Models.** "Its best model reached R² of [ ] / RMSE of [ ]; my best in Part 1 was R² 0.65 on log price."

## 5:00 Follow-up prompts A2 and A3
*Paste A2 (self-critique).*

"Next I ask the agent to critique its own work for leakage and weak decisions. [Read one issue it found and whether it fixed it.]"

*Paste A3 (over- and under-priced neighbourhoods).*

"A follow-up question shows the conversational side: I can ask a new analytical question and get code plus an answer in seconds. [One sentence on the result.]"

## 6:15 Time series, Beijing
*New notebook `agentic_eda_beijing.ipynb`, upload `beijing_dongsi_hourly.csv`, paste prompt B1, show plan, run (speed up).*

"The time series is the harder test, because a standard EDA recipe makes two classic mistakes here: deleting real smog episodes as outliers, and using a random train/test split on time-ordered data. My prompt explicitly asks for a chronological split and for separating sensor faults from genuine pollution episodes."

*Stop at:*
- "Faults versus episodes: the agent [removed extreme values with an IQR rule / kept them]. In Part 1, a cross-station check showed that in 93% of PM2.5 > PM10 conflicts PM10 was the faulty sensor."
- "Imputation: it compared [methods]; Part 1 found linear interpolation best for short gaps and KNN for long gaps."
- "Forecast: its best 24-hour RMSE is [ ] µg/m³; persistence in Part 1 was 96.5 and my best model 78.9."

## 8:00 Leakage check, prompt B2
*Paste B2.*

"Prompt B2 checks for look-ahead leakage. [Say whether its first version used a random split or future information, and whether it fixed it.] This is where human review matters most."

## 8:45 Comparison and conclusions (Part 2 README, Section 5 table)
*Show the comparison table, filled in.*

"Comparing the two approaches:
- **Speed:** the agent produced a complete EDA notebook in minutes; the manual version took about a day.
- **Where it matched me:** [e.g. distributions, correlations, model comparison].
- **Where it fell short:** [e.g. structural missingness, outlier removal on the time series, leakage].
- **What I learned:** an agent is a strong first draft. It is reliable when the prompt states the evaluation protocol (metric, split, horizon), but data-specific judgements still need a human who checks the evidence."

## 9:30 Saving to GitHub
*File → Save a copy in GitHub → repository `ferociouslion555/cmpe255-eda-assignment`, path `part2_agentic_eda/agent_notebooks/agentic_eda_airbnb.ipynb` → OK. Show the file on GitHub.*

"Both agent notebooks are saved in the repository next to my Part 1 notebooks, so the comparison can be checked."

---

## YouTube details

**Title**
```
Agentic EDA with the Gemini Data Science Agent in Colab vs Manual EDA | CMPE 255 Data Mining – Part 2
```

**Description**
```
Part 2 of my CMPE 255 Data Mining (SJSU, Fall 2026) EDA assignment: exploratory data analysis performed by an AI agent instead of manually.

Tool: Data Science Agent in Google Colab (Gemini)
Datasets (same raw data as Part 1): NYC Airbnb 2019 (tabular) and Beijing Dongsi hourly air quality 2013–2017 (time series)

In this video:
• Why I chose the Gemini Data Science Agent
• Full user journey: upload data, prompt, review the plan, execute
• Reviewing the agent's EDA, cleaning, anomaly handling, imputation, clustering and models
• Follow-up prompts: self-critique and leakage checks
• Agent vs. manual EDA comparison and lessons learned

GitHub repo: https://github.com/ferociouslion555/cmpe255-eda-assignment
Part 2 guide and prompts: https://github.com/ferociouslion555/cmpe255-eda-assignment/tree/main/part2_agentic_eda

Chapters:
0:00 Introduction and tool choice
0:45 Setting up Colab
1:30 Prompt and plan (Airbnb)
2:30 Agent execution
4:00 Reviewing the agent's Airbnb analysis
5:00 Follow-up prompts
6:15 Time series (Beijing)
8:00 Leakage check
8:45 Agent vs manual comparison
9:30 Saving to GitHub
```

**Tags**
```
agentic AI, AI agent, Gemini, Data Science Agent, Google Colab, exploratory data analysis, EDA, automated data analysis, LLM agents, data mining, Airbnb NYC, Beijing air quality, time series, machine learning, data science
```
