"""Builds part1/01_tabular_airbnb_nyc.ipynb. Run: python tools/build_airbnb.py"""
import sys; sys.path.insert(0, "tools")
from nbbuild import build, SETUP
from obs_airbnb import OBS

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md(r"""
# Part 1(i) — Tabular Data: Airbnb New York City 2019

**Course:** CMPE 255 Data Mining, Fall 2026 · **Author:** Ameya Mathew

**Dataset:** [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) (Kaggle, `dgomonov`), 48,895 listings × 16 columns.

**Why this dataset.** It mixes every data type the assignment asks for: identifiers, free text (`name`), nominal categories with low and high cardinality (`room_type`, `neighbourhood`), geographic coordinates, a date (`last_review`), counts, a heavy-tailed numeric target (`price`), and structurally missing values. It also contains data-quality problems that must be fixed before modelling ($0 and $10,000 prices, minimum stays above three years, 10,052 missing review dates).

**Task.** Predict the nightly listing price (regression on `log(1 + price)`).

**Pipeline.** The notebook follows the order required by the assignment:

| Step | Section | Methods |
|---|---|---|
| a | 1–4 | Data audit, automated EDA (ydata-profiling, Sweetviz, AutoViz), manual EDA and visualisation |
| a | 5 | Cleaning: invalid values, structural missingness, type conversion |
| b | 6 | Anomaly detection and removal (IQR, Isolation Forest, LOF, majority vote) |
| b | 7 | Imputation benchmark (median, KNN, iterative) and final imputation |
| b | 8 | Clustering (spatial K-Means, behavioural K-Means segments) |
| b | 9–10 | Feature engineering and feature selection (variance, correlation, mutual information) |
| c | 11 | Baselines and AutoML with AutoViML (random-forest and XGBoost families) |
| — | 12 | Results and summary |

The notebook was written with help from a coding agent (Claude). Every step is explained in the markdown cells, and every number quoted in the text comes from the outputs printed directly above it.
""")

md("## 0. Setup")
code(SETUP)
code(r'''
DATA = kaggle_download("dgomonov/new-york-city-airbnb-open-data", "airbnb_nyc")
raw = pd.read_csv(DATA / "AB_NYC_2019.csv")
print(raw.shape)
raw.head()
''')

md(r"""
## 1. Data audit

Before any plot, we record what each column *is*. Pandas dtypes alone are misleading here: `id` and `host_id` are stored as integers but carry no numeric meaning, and `last_review` is stored as text although it is a date. Table 1 assigns a semantic type to each column and a planned treatment.
""")
code(r'''
semantic = {
    "id": "identifier", "host_id": "identifier", "name": "free text", "host_name": "free text (PII)",
    "neighbourhood_group": "nominal (5 levels)", "neighbourhood": "nominal (high cardinality)",
    "latitude": "geographic", "longitude": "geographic", "room_type": "nominal (3 levels)",
    "price": "numeric target", "minimum_nights": "count", "number_of_reviews": "count",
    "last_review": "date", "reviews_per_month": "rate", "calculated_host_listings_count": "count",
    "availability_365": "bounded count (0-365)",
}
audit = pd.DataFrame({
    "pandas dtype": raw.dtypes.astype(str),
    "semantic type": pd.Series(semantic),
    "n unique": raw.nunique(),
    "missing": raw.isna().sum(),
    "missing %": (raw.isna().mean() * 100).round(2),
    "example": raw.iloc[0],
})
display(Markdown("**Table 1.** Column audit of the raw Airbnb data."))
audit
''')
code(r'''
num_cols = ["price", "minimum_nights", "number_of_reviews", "reviews_per_month",
            "calculated_host_listings_count", "availability_365"]
display(Markdown("**Table 2.** Summary statistics of the numeric columns (raw data)."))
display(raw[num_cols].describe(percentiles=[.01, .25, .5, .75, .99]).T.round(2))
checks = {
    "duplicate rows": raw.duplicated().sum(),
    "duplicate listing ids": raw["id"].duplicated().sum(),
    "price == 0": (raw.price == 0).sum(),
    "price > 1000": (raw.price > 1000).sum(),
    "minimum_nights > 365": (raw.minimum_nights > 365).sum(),
    "availability_365 == 0": (raw.availability_365 == 0).sum(),
    "missing last_review & reviews == 0": (raw.last_review.isna() & (raw.number_of_reviews == 0)).sum(),
    "missing last_review total": raw.last_review.isna().sum(),
}
display(Markdown("**Table 3.** Data-quality checks."))
pd.Series(checks, name="rows").to_frame()
''')
md(OBS["audit"])

md(r"""
## 2. Automated EDA

Three automated tools give a fast first pass. Their full reports are saved under `part1/reports/` so they can be opened in a browser; here we print only what they flag.

* **ydata-profiling** — per-column statistics, correlations and an alert list.
* **Sweetviz** — target-aware report that relates each feature to `price`.
* **AutoViz** — automatic chart selection by variable type (scatter, distribution, violin, heat map).
""")
code(r'''
from ydata_profiling import ProfileReport
t0 = time.time()
profile = ProfileReport(raw.drop(columns=["id", "host_id"]), title="Airbnb NYC 2019 - ydata-profiling",
                        minimal=True, progress_bar=False)
profile.to_file(REP / "airbnb_ydata_profile.html")
alerts = [str(a) for a in profile.get_description().alerts]
print(f"ydata-profiling finished in {time.time()-t0:.0f}s, {len(alerts)} alerts")
for a in alerts:
    print(" -", a)
''')
code(r'''
import sweetviz as sv
sv_df = raw.drop(columns=["id", "host_id", "name", "host_name", "last_review"])
report = sv.analyze(sv_df, target_feat="price", pairwise_analysis="off")
report.show_html(str(REP / "airbnb_sweetviz.html"), open_browser=False, layout="vertical")
''')
code(r'''
from autoviz.AutoViz_Class import AutoViz_Class
av_dir = REP / "autoviz_airbnb"; av_dir.mkdir(exist_ok=True)
av_df = raw.drop(columns=["id", "host_id", "name", "host_name"]).assign(price=lambda d: d.price.clip(upper=1000))
_ = AutoViz_Class().AutoViz(filename="", dfte=av_df, depVar="price", chart_format="png",
                            max_rows_analyzed=20000, max_cols_analyzed=20, verbose=2,
                            save_plot_dir=str(av_dir))
print("AutoViz charts saved:", sorted(p.name for p in av_dir.rglob("*.png")))
apply_style()
''')
md(OBS["auto_eda"])

md(r"""
## 3. Manual EDA and visualisation

Automated reports list symptoms; the plots below test specific hypotheses about price, location and host behaviour.

### 3.1 Missing values
Figure 1 shows the missing fraction per column.
""")
code(r'''
miss = raw.isna().mean().sort_values()
miss = miss[miss > 0] * 100
fig, ax = plt.subplots(figsize=(6, 2.4))
ax.barh(miss.index, miss.values, color="0.35", edgecolor="black", height=0.55)
for y, v in enumerate(miss.values):
    ax.text(v + 0.3, y, f"{v:.2f}%", va="center", fontsize=8)
ax.set_xlabel("Missing values (%)")
savefig("airbnb_fig01_missing", "Missing values per column in the raw Airbnb data.")
both = (raw.last_review.isna() == raw.reviews_per_month.isna()).all()
print("last_review and reviews_per_month missing in exactly the same rows:", both)
print("of those rows, share with number_of_reviews == 0:",
      (raw.loc[raw.last_review.isna(), "number_of_reviews"] == 0).mean())
''')
md(OBS["missing"])

md(r"""
### 3.2 Target distribution
Figure 2 compares the raw price with its log transform.
""")
code(r'''
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
ax[0].hist(raw.price.clip(upper=1000), bins=80, color="0.45", edgecolor="black", linewidth=0.3)
ax[0].set_xlabel("Price (USD/night, clipped at 1000)"); ax[0].set_ylabel("Listings")
ax[0].set_title("(a) Raw price")
ax[1].hist(np.log1p(raw.price), bins=80, color="0.45", edgecolor="black", linewidth=0.3)
ax[1].set_xlabel("log(1 + price)"); ax[1].set_title("(b) Log-transformed price")
savefig("airbnb_fig02_price_dist", "Distribution of nightly price before and after the log transform.")
from scipy.stats import skew
print(f"skewness raw = {skew(raw.price):.2f}, log1p = {skew(np.log1p(raw.price)):.2f}")
print("price quantiles:", raw.price.quantile([.5, .9, .99, .999]).to_dict())
''')
md(OBS["target"])

md(r"""
### 3.3 Price by borough and room type
Figure 3 crosses the two low-cardinality categorical variables.
""")
code(r'''
d = raw[raw.price > 0].assign(log_price=lambda x: np.log1p(x.price))
order = d.groupby("neighbourhood_group").price.median().sort_values(ascending=False).index
rooms = ["Entire home/apt", "Private room", "Shared room"]
fig, ax = plt.subplots(figsize=(8, 3.2))
bp = sns.boxplot(data=d, x="neighbourhood_group", y="log_price", hue="room_type", order=order,
                 hue_order=rooms, palette=GRAYS[1:], fliersize=0.6, linewidth=0.8, ax=ax)
for i, patch in enumerate([p for p in ax.patches if hasattr(p, "get_path")][:15]):
    patch.set_hatch(HATCH[(i // len(order)) % 3]); patch.set_edgecolor("black")
ax.set_xlabel(""); ax.set_ylabel("log(1 + price)")
ax.legend(title="", loc="upper right", fontsize=8)
savefig("airbnb_fig03_box_borough_room", "Log price by borough and room type (outlier markers shown as small points).")
tab = d.pivot_table(index="neighbourhood_group", columns="room_type", values="price", aggfunc="median").loc[order]
tab["listings"] = d.neighbourhood_group.value_counts()
display(Markdown("**Table 4.** Median price (USD) by borough and room type, with listing counts."))
tab.round(0)
''')
md(OBS["borough"])

md(r"""
### 3.4 Spatial structure
Figure 4 plots every listing at its coordinates, shaded by log price.
""")
code(r'''
fig, ax = plt.subplots(figsize=(5.5, 5))
s = d.sample(20000, random_state=RNG).sort_values("log_price")
sc = ax.scatter(s.longitude, s.latitude, c=s.log_price.clip(3, 7), cmap="Greys", s=2, linewidths=0)
cb = plt.colorbar(sc, ax=ax, shrink=0.7); cb.set_label("log(1 + price)")
ax.scatter([-73.9855], [40.7580], marker="*", s=120, color="white", edgecolor="black", zorder=3, label="Times Square")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(loc="upper left", fontsize=8)
ax.set_aspect(1 / np.cos(np.deg2rad(40.7)))
savefig("airbnb_fig04_map", "Listing locations (20,000-listing sample) shaded by log price; darker points are more expensive.")
''')
md(OBS["map"])

md(r"""
### 3.5 Correlations and host behaviour
Figure 5 shows Spearman rank correlations (robust to the heavy tails seen in Table 2). Figure 6 examines three count variables with spikes or long tails.
""")
code(r'''
corr = d[["log_price", "minimum_nights", "number_of_reviews", "reviews_per_month",
          "calculated_host_listings_count", "availability_365", "latitude", "longitude"]].corr("spearman")
fig, ax = plt.subplots(figsize=(6, 4.6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="gray_r", vmin=-1, vmax=1, cbar_kws={"shrink": 0.7},
            linewidths=0.5, linecolor="white", annot_kws={"size": 7}, ax=ax)
ax.tick_params(labelsize=8)
savefig("airbnb_fig05_spearman", "Spearman correlation matrix of numeric variables (darker cells = stronger positive correlation).")
''')
code(r'''
fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
ax[0].hist(raw.availability_365, bins=73, color="0.45", edgecolor="black", linewidth=0.3)
ax[0].set_xlabel("availability_365 (days)"); ax[0].set_ylabel("Listings"); ax[0].set_title("(a)")
ax[1].hist(np.log10(raw.minimum_nights), bins=60, color="0.45", edgecolor="black", linewidth=0.3)
ax[1].set_xlabel("log10(minimum_nights)"); ax[1].set_title("(b)")
hl = raw.groupby("host_id").size()
ax[2].hist(np.log10(hl), bins=40, color="0.45", edgecolor="black", linewidth=0.3, log=True)
ax[2].set_xlabel("log10(listings per host)"); ax[2].set_title("(c)")
savefig("airbnb_fig06_counts", "(a) Days available per year, (b) minimum nights (log scale), (c) listings per host (log-log).")
print("availability_365 == 0:", (raw.availability_365 == 0).mean().round(3))
print("minimum_nights in {30,31}:", raw.minimum_nights.isin([30, 31]).sum())
print("hosts with >= 10 listings:", (hl >= 10).sum(), "| share of listings they own:", round(hl[hl >= 10].sum() / len(raw), 3))
''')
md(OBS["corr"])

md(r"""
### 3.6 Review recency
Figure 7 counts listings by the month of their most recent review.
""")
code(r'''
lr = pd.to_datetime(raw.last_review)
monthly = lr.dt.to_period("M").value_counts().sort_index()
monthly = monthly[monthly.index >= pd.Period("2015-01", "M")]
fig, ax = plt.subplots(figsize=(7, 2.5))
ax.plot(monthly.index.to_timestamp(), monthly.values, color="black", lw=1.2)
ax.set_ylabel("Listings"); ax.set_xlabel("Month of last review")
savefig("airbnb_fig07_last_review", "Listings by month of most recent review (2015 onward).")
print("latest review date:", lr.max().date(), "| reviewed in 2019:", (lr.dt.year == 2019).sum())
''')
md(OBS["recency"])

md(r"""
## 4. Summary of EDA findings

The EDA leads to concrete preparation decisions, listed in Table 5. Sections 5–10 implement them.
""")
md(OBS["eda_table"])

md(r"""
## 5. Data cleaning

Cleaning is limited to errors and type problems. Statistical outliers are handled separately in Section 6, so the two decisions can be audited independently.
""")
code(r'''
df = raw.copy()
log = []
def step(msg, before):
    log.append((msg, before, len(df), before - len(df)))

n = len(df); df = df.drop_duplicates(); step("drop exact duplicate rows", n)
n = len(df); df = df[df.price > 0]; step("drop price == 0 (invalid)", n)
n = len(df); df = df[df.minimum_nights <= 365]; step("drop minimum_nights > 365 (not a short-term rental)", n)
df = df.drop(columns=["host_name"])            # personal data, no predictive value
df["name"] = df["name"].fillna("").str.strip()  # 16 missing titles -> empty string
df["last_review"] = pd.to_datetime(df["last_review"])
df["neighbourhood_group"] = df["neighbourhood_group"].astype("category")
df["room_type"] = df["room_type"].astype("category")

# Structural missingness: no reviews -> no review date and no review rate.
assert (df.loc[df.last_review.isna(), "number_of_reviews"] == 0).all()
df["has_reviews"] = (df.number_of_reviews > 0).astype(int)
display(Markdown("**Table 6.** Cleaning log."))
pd.DataFrame(log, columns=["step", "rows before", "rows after", "removed"])
''')
md(OBS["cleaning"])

md(r"""
## 6. Anomaly detection and removal

A single rule is unreliable for a target this skewed, so three detectors vote:

1. **IQR rule** on log price, computed *within* each room type (a $400 shared room is anomalous; a $400 apartment is not). Fence: $[Q_1 - 3\,\mathrm{IQR},\; Q_3 + 3\,\mathrm{IQR}]$.
2. **Isolation Forest** on a standardised multivariate view (log price, log minimum nights, availability, review rate, location).
3. **Local Outlier Factor (LOF)** on the same view, which captures *local* density anomalies such as a listing priced far above its immediate neighbours.

A listing is removed when at least two detectors agree. Table 7 reports the overlap between detectors, and Figure 8 plots the removed listings against the retained ones.
""")
code(r'''
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

df["log_price"] = np.log1p(df.price)
def iqr_flag(g, k=3.0):
    q1, q3 = g.quantile([.25, .75]); iqr = q3 - q1
    return (g < q1 - k * iqr) | (g > q3 + k * iqr)
df["out_iqr"] = df.groupby("room_type", observed=True)["log_price"].transform(iqr_flag).astype(int)

view = pd.DataFrame({
    "log_price": df.log_price, "log_min_nights": np.log1p(df.minimum_nights),
    "availability": df.availability_365, "rpm": df.reviews_per_month.fillna(0),
    "lat": df.latitude, "lon": df.longitude,
    "room": df.room_type.cat.codes,
})
Z = StandardScaler().fit_transform(view)
df["out_iforest"] = (IsolationForest(n_estimators=300, contamination=0.01, random_state=RNG).fit_predict(Z) == -1).astype(int)
df["out_lof"] = (LocalOutlierFactor(n_neighbors=35, contamination=0.01).fit_predict(Z) == -1).astype(int)
df["votes"] = df[["out_iqr", "out_iforest", "out_lof"]].sum(axis=1)

flags = df[["out_iqr", "out_iforest", "out_lof"]]
display(Markdown("**Table 7.** Listings flagged by each detector and pairwise overlap."))
overlap = pd.DataFrame({a: [int((flags[a] & flags[b]).sum()) for b in flags] for a in flags}, index=flags.columns)
display(overlap)
print("votes distribution:", df.votes.value_counts().sort_index().to_dict())
''')
code(r'''
fig, ax = plt.subplots(figsize=(6.5, 3))
keep = df[df.votes < 2]; drop = df[df.votes >= 2]
ax.scatter(np.log1p(keep.minimum_nights), keep.log_price, s=2, color="0.75", label=f"kept (n={len(keep):,})", rasterized=True)
ax.scatter(np.log1p(drop.minimum_nights), drop.log_price, s=10, marker="x", color="black", linewidths=0.7,
           label=f"removed, >= 2 votes (n={len(drop):,})")
ax.set_xlabel("log(1 + minimum_nights)"); ax.set_ylabel("log(1 + price)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, markerscale=1.5)
savefig("airbnb_fig08_anomalies", "Listings removed by majority vote of IQR, Isolation Forest and LOF.")
display(Markdown("**Table 8.** Removed listings compared with retained listings (medians)."))
display(pd.DataFrame({"kept": keep[["price", "minimum_nights", "availability_365", "number_of_reviews"]].median(),
                      "removed": drop[["price", "minimum_nights", "availability_365", "number_of_reviews"]].median()}))
display(drop.sort_values("price", ascending=False)[["name", "room_type", "neighbourhood", "price", "minimum_nights"]].head(8))
df = df[df.votes < 2].drop(columns=["out_iqr", "out_iforest", "out_lof", "votes"]).reset_index(drop=True)
print("rows after anomaly removal:", len(df))
''')
md(OBS["anomaly"])

md(r"""
## 7. Imputation

### 7.1 Benchmark
The only remaining missing values (`last_review`, `reviews_per_month`) are structural: a listing without reviews has no review date. Imputing a *rate* for those rows would invent information, so they receive a rule-based value (Section 7.2).

To choose an imputer for genuinely missing data, we still run a controlled benchmark: hide 10% of the *observed* `reviews_per_month` values completely at random, impute them with four methods, and compare against the hidden truth. The predictors are the other numeric columns.
""")
code(r'''
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error

obs = df[df.has_reviews == 1].copy()
cols = ["reviews_per_month", "number_of_reviews", "availability_365", "minimum_nights",
        "calculated_host_listings_count", "latitude", "longitude", "log_price"]
B = obs[cols].copy()
B["days_since"] = (obs.last_review.max() - obs.last_review).dt.days
B["reviews_per_month"] = np.log1p(B.reviews_per_month)
truth = B["reviews_per_month"].copy()
mask = np.random.RandomState(RNG).rand(len(B)) < 0.10
Bm = B.copy(); Bm.loc[mask, "reviews_per_month"] = np.nan
Bs = pd.DataFrame(StandardScaler().fit_transform(Bm), columns=Bm.columns, index=Bm.index)
mu, sd = Bm.reviews_per_month.mean(), Bm.reviews_per_month.std()

imputers = {
    "median": SimpleImputer(strategy="median"),
    "KNN (k=10)": KNNImputer(n_neighbors=10, weights="distance"),
    "iterative (BayesianRidge)": IterativeImputer(max_iter=10, random_state=RNG),
}
rows = []
for name, imp in imputers.items():
    t0 = time.time()
    filled = pd.DataFrame(imp.fit_transform(Bs), columns=Bs.columns, index=Bs.index)
    pred = filled.loc[mask, "reviews_per_month"] * sd + mu
    rows.append([name, mean_absolute_error(truth[mask], pred), mean_squared_error(truth[mask], pred) ** 0.5, time.time() - t0])
imp_res = pd.DataFrame(rows, columns=["method", "MAE (log rpm)", "RMSE (log rpm)", "seconds"]).set_index("method").round(3)
display(Markdown("**Table 9.** Imputation benchmark on 10% masked `reviews_per_month` values (log scale)."))
imp_res
''')
md(OBS["impute_bench"])
md(r"""
### 7.2 Final imputation
* `reviews_per_month` → 0 when `number_of_reviews == 0` (exact, not estimated).
* `last_review` → converted to `days_since_last_review`; listings without reviews get the maximum observed gap plus one day, and the `has_reviews` indicator lets the model separate the two cases.
""")
code(r'''
ref_date = df.last_review.max()
df["reviews_per_month"] = df.reviews_per_month.fillna(0.0)
df["days_since_last_review"] = (ref_date - df.last_review).dt.days
df["days_since_last_review"] = df.days_since_last_review.fillna(df.days_since_last_review.max() + 1)
print("reference date:", ref_date.date())
print("missing values outside the raw last_review column:", int(df.drop(columns="last_review").isna().sum().sum()))
''')

md(r"""
## 8. Clustering

Two clusterings serve different purposes:

* **Spatial K-Means** on coordinates groups listings into data-driven districts that are finer than boroughs but coarser than the 221 neighbourhoods. The cluster label becomes a feature.
* **Behavioural K-Means** on host and demand variables (no price) finds listing segments, e.g. long-stay listings or high-turnover listings. It is used for profiling and as a feature.

The number of clusters is chosen with the silhouette score on a 10,000-listing sample.
""")
code(r'''
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

geo = df[["latitude", "longitude"]].to_numpy() * [1.0, np.cos(np.deg2rad(40.7))]   # ~equal-distance axes
samp = np.random.RandomState(RNG).choice(len(df), 10000, replace=False)
geo_scores = {k: silhouette_score(geo[samp], KMeans(k, n_init=5, random_state=RNG).fit_predict(geo[samp]))
              for k in range(4, 21, 2)}

beh_cols = ["minimum_nights", "number_of_reviews", "reviews_per_month",
            "calculated_host_listings_count", "availability_365", "days_since_last_review"]
Xb = StandardScaler().fit_transform(np.log1p(df[beh_cols]))
beh_scores = {k: silhouette_score(Xb[samp], KMeans(k, n_init=5, random_state=RNG).fit_predict(Xb[samp]))
              for k in range(2, 9)}

fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
ax[0].plot(list(geo_scores), list(geo_scores.values()), "k-o", ms=4); ax[0].set_title("(a) Spatial K-Means")
ax[1].plot(list(beh_scores), list(beh_scores.values()), "k--s", ms=4); ax[1].set_title("(b) Behavioural K-Means")
for a in ax: a.set_xlabel("k"); a.set_ylabel("Silhouette")
savefig("airbnb_fig09_silhouette", "Silhouette score versus number of clusters.")
print({k: round(v, 3) for k, v in geo_scores.items()}); print({k: round(v, 3) for k, v in beh_scores.items()})
''')
code(r'''
K_GEO = 12   # spatial granularity: silhouette is flat beyond ~8, and 12 districts separate Manhattan sub-areas
K_BEH = max(beh_scores, key=beh_scores.get)
df["geo_cluster"] = KMeans(K_GEO, n_init=10, random_state=RNG).fit_predict(geo).astype(str)
df["segment"] = KMeans(K_BEH, n_init=10, random_state=RNG).fit_predict(Xb).astype(str)

geo_prof = df.groupby("geo_cluster").agg(listings=("id", "size"), median_price=("price", "median"),
                                         main_borough=("neighbourhood_group", lambda s: s.mode()[0]),
                                         lat=("latitude", "mean"), lon=("longitude", "mean")).sort_values("median_price", ascending=False)
display(Markdown(f"**Table 10.** Spatial clusters (k = {K_GEO}) ordered by median price."))
display(geo_prof.round(3))
seg_prof = df.groupby("segment")[beh_cols + ["price"]].median()
seg_prof.insert(0, "listings", df.segment.value_counts())
display(Markdown(f"**Table 11.** Behavioural segments (k = {K_BEH}, chosen by silhouette): medians per segment."))
seg_prof.round(2)
''')
code(r'''
from sklearn.decomposition import PCA
P = PCA(2, random_state=RNG).fit(Xb); pc = P.transform(Xb)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ss = np.random.RandomState(1).choice(len(df), 8000, replace=False)
for i, seg in enumerate(sorted(df.segment.unique())):
    m = (df.segment.values[ss] == seg)
    ax[0].scatter(pc[ss][m, 0], pc[ss][m, 1], s=6, marker=MARK[i], facecolors="none",
                  edgecolors=GRAYS[i % 4], linewidths=0.5, label=f"segment {seg}")
ax[0].set_xlabel(f"PC1 ({P.explained_variance_ratio_[0]:.0%})"); ax[0].set_ylabel(f"PC2 ({P.explained_variance_ratio_[1]:.0%})")
ax[0].legend(fontsize=7, markerscale=2); ax[0].set_title("(a) Behavioural segments (PCA)")
for i, c in enumerate(geo_prof.index):
    m = df.geo_cluster.values[ss] == c
    ax[1].scatter(df.longitude.values[ss][m], df.latitude.values[ss][m], s=2, color=GRAYS[i % 4], marker=".")
    ax[1].text(geo_prof.loc[c, "lon"], geo_prof.loc[c, "lat"], c, fontsize=8, ha="center", va="center",
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.5))
ax[1].set_aspect(1 / np.cos(np.deg2rad(40.7))); ax[1].set_title("(b) Spatial clusters (labels = cluster id)")
ax[1].set_xlabel("Longitude"); ax[1].set_ylabel("Latitude")
savefig("airbnb_fig10_clusters", "(a) Behavioural segments projected on the first two principal components; (b) spatial clusters.")
''')
md(OBS["clusters"])

md(r"""
## 9. Feature engineering

New features encode the patterns found in the EDA:

| Feature | Source | Rationale |
|---|---|---|
| `dist_times_sq_km`, `dist_downtown_km` | coordinates | Price falls with distance from Midtown/Downtown (Figure 4) |
| `geo_cluster`, `segment` | Section 8 | Data-driven district and listing type |
| `name_len`, `name_words`, `name_upper_ratio` | `name` | Effort/marketing signal in the title |
| `kw_*` (luxury, cozy, studio, private, spacious, view, loft, …) | `name` | Words associated with size and quality |
| `log_min_nights`, `is_monthly_min` | `minimum_nights` | Heavy tail and the 30-day spike (Figure 6b) |
| `host_multi`, `log_host_listings` | `calculated_host_listings_count` | Commercial hosts behave differently (Figure 6c) |
| `avail_zero`, `avail_frac` | `availability_365` | Zero availability marks inactive listings (Figure 6a) |
| `neigh_freq`, `neigh_median_lp` (out-of-fold) | `neighbourhood` | Compact encoding of a 221-level category without target leakage |
""")
code(r'''
from sklearn.model_selection import train_test_split, KFold

def haversine(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.deg2rad, [lat, lon, lat0, lon0])
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

F = df.copy()
F["dist_times_sq_km"] = haversine(F.latitude, F.longitude, 40.7580, -73.9855)
F["dist_downtown_km"] = haversine(F.latitude, F.longitude, 40.7075, -74.0113)
F["name_len"] = F.name.str.len()
F["name_words"] = F.name.str.split().str.len().fillna(0)
F["name_upper_ratio"] = F.name.apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
for kw in ["luxury", "cozy", "studio", "private", "spacious", "view", "loft", "penthouse",
           "townhouse", "bedroom", "shared", "sunny", "garden", "subway", "park"]:
    F[f"kw_{kw}"] = F.name.str.lower().str.contains(kw, regex=False).astype(int)
F["log_min_nights"] = np.log1p(F.minimum_nights)
F["is_monthly_min"] = (F.minimum_nights >= 28).astype(int)
F["log_host_listings"] = np.log1p(F.calculated_host_listings_count)
F["host_multi"] = (F.calculated_host_listings_count > 1).astype(int)
F["avail_zero"] = (F.availability_365 == 0).astype(int)
F["avail_frac"] = F.availability_365 / 365
F["log_reviews"] = np.log1p(F.number_of_reviews)
F["neigh_freq"] = F.neighbourhood.map(F.neighbourhood.value_counts(normalize=True))

# Hold-out split BEFORE any target-based encoding.
train_idx, test_idx = train_test_split(F.index, test_size=0.2, random_state=RNG)
F["neigh_median_lp"] = np.nan
kf = KFold(5, shuffle=True, random_state=RNG)
tr = F.loc[train_idx]
for a, b in kf.split(tr):
    med = tr.iloc[a].groupby("neighbourhood").log_price.median()
    F.loc[tr.index[b], "neigh_median_lp"] = tr.iloc[b].neighbourhood.map(med).values
full_med = tr.groupby("neighbourhood").log_price.median()
F.loc[test_idx, "neigh_median_lp"] = F.loc[test_idx, "neighbourhood"].map(full_med).values
F["neigh_median_lp"] = F.neigh_median_lp.fillna(tr.log_price.median())
print("engineered frame:", F.shape, "| train", len(train_idx), "| test", len(test_idx))
''')

md(r"""
## 10. Feature selection

Selection runs on the training split only:
1. drop identifiers, raw text and raw dates;
2. drop near-constant binary flags (prevalence below 1%);
3. drop one feature of every pair with |Spearman ρ| > 0.90;
4. rank the remainder by mutual information with `log_price` (Figure 11).

AutoViML then applies its own SULOV (Searching for Uncorrelated List Of Variables) and recursive XGBoost selection on this reduced set.
""")
code(r'''
from sklearn.feature_selection import mutual_info_regression
TARGET = "log_price"
drop_cols = ["id", "host_id", "name", "last_review", "price", "neighbourhood"]
cand = [c for c in F.columns if c not in drop_cols + [TARGET]]
cat_cols = ["neighbourhood_group", "room_type", "geo_cluster", "segment"]
num_cand = [c for c in cand if c not in cat_cols]
Xtr = F.loc[train_idx, num_cand]

# Near-constant binary flags (prevalence < 1% or > 99%). A raw variance threshold would wrongly drop
# latitude/longitude, whose variance in degrees is tiny although they are highly informative.
binary = [c for c in num_cand if set(Xtr[c].unique()) <= {0, 1}]
low_var = [c for c in binary if not 0.01 <= Xtr[c].mean() <= 0.99]
num_cand = [c for c in num_cand if c not in low_var]

cm = Xtr[num_cand].corr("spearman").abs()
upper = cm.where(np.triu(np.ones(cm.shape, dtype=bool), 1))
mi_quick = mutual_info_regression(Xtr[num_cand].fillna(0), F.loc[train_idx, TARGET], random_state=RNG)
mi_q = pd.Series(mi_quick, index=num_cand)
high_corr = []
for c in upper.columns:
    for r in upper.index[upper[c] > 0.90]:
        high_corr.append(c if mi_q[c] < mi_q[r] else r)
high_corr = sorted(set(high_corr))
num_sel = [c for c in num_cand if c not in high_corr]

enc = pd.get_dummies(F.loc[train_idx, cat_cols].astype(str), drop_first=False)
mi = pd.Series(mutual_info_regression(pd.concat([Xtr[num_sel], enc], axis=1).fillna(0), F.loc[train_idx, TARGET],
                                      random_state=RNG), index=num_sel + list(enc.columns))
# aggregate one-hot MI back to the parent categorical for readability
agg = {c: mi[[k for k in mi.index if k.startswith(c + "_")]].sum() for c in cat_cols}
mi_all = pd.concat([mi[num_sel], pd.Series(agg)]).sort_values()
print("low-variance removed:", low_var); print("high-correlation removed:", high_corr)

fig, ax = plt.subplots(figsize=(6, 6.5))
ax.barh(mi_all.index, mi_all.values, color=["0.25" if c in cat_cols else "0.6" for c in mi_all.index], edgecolor="black", lw=0.4)
ax.set_xlabel("Mutual information with log price (nats)")
ax.tick_params(axis="y", labelsize=7)
savefig("airbnb_fig11_mutual_info", "Mutual information of candidate features with the target (dark bars: categorical features, one-hot MI summed).")
FEATURES = [c for c in mi_all.index if mi_all[c] > 0.005]
print(len(FEATURES), "features kept (MI > 0.005):", FEATURES)
''')
md(OBS["selection"])

md(r"""
## 11. Modelling

### 11.1 Baselines
Three references give AutoML a bar to clear: the training mean, a ridge regression on one-hot features, and a histogram gradient-boosting model with default settings. All models are scored on the same 20% hold-out split, in log space and in dollars.
""")
code(r'''
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

cats_used = [c for c in FEATURES if c in cat_cols]
nums_used = [c for c in FEATURES if c not in cat_cols]
X_all = pd.get_dummies(F[FEATURES], columns=cats_used, dtype=float)
Xtr_, Xte_ = X_all.loc[train_idx], X_all.loc[test_idx]
ytr, yte = F.loc[train_idx, TARGET], F.loc[test_idx, TARGET]

def score(name, pred_log, secs):
    p_usd, y_usd = np.expm1(pred_log), np.expm1(yte)
    return {"model": name, "RMSE (log)": mean_squared_error(yte, pred_log) ** 0.5,
            "MAE (log)": mean_absolute_error(yte, pred_log), "R2 (log)": r2_score(yte, pred_log),
            "MAE (USD)": mean_absolute_error(y_usd, p_usd), "MedAE (USD)": np.median(np.abs(y_usd - p_usd)),
            "train s": secs}

results = [score("Mean baseline", np.full(len(yte), ytr.mean()), 0)]
sc_ = StandardScaler().fit(Xtr_)
t0 = time.time(); ridge = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(sc_.transform(Xtr_), ytr)
results.append(score("Ridge (one-hot, scaled)", ridge.predict(sc_.transform(Xte_)), time.time() - t0))
t0 = time.time(); hgb = HistGradientBoostingRegressor(random_state=RNG).fit(Xtr_, ytr)
results.append(score("HistGradientBoosting (default)", hgb.predict(Xte_), time.time() - t0))
pd.DataFrame(results).set_index("model").round(3)
''')

md(r"""
### 11.2 AutoML with AutoViML
[AutoViML](https://github.com/AutoViML/Auto_ViML) automates the remaining steps: categorical encoding, scaling, feature reduction (SULOV + recursive XGBoost), model search with randomized hyper-parameter search, and optional ensembling. We run it twice on identical inputs:

* `Boosting_Flag=False` → random-forest family;
* `Boosting_Flag=True` → XGBoost.

AutoViML writes its predictions and plots to `part1/automl_outputs/airbnb/`.
""")
code(r'''
from autoviml.Auto_ViML import Auto_ViML
out_dir = Path("automl_outputs/airbnb"); out_dir.mkdir(parents=True, exist_ok=True)
train_av = F.loc[train_idx, FEATURES + [TARGET]].reset_index(drop=True)
test_av = F.loc[test_idx, FEATURES].reset_index(drop=True)
for c in cats_used:
    train_av[c] = train_av[c].astype(str); test_av[c] = test_av[c].astype(str)
# AutoViML treats integer columns with repeated values as categorical; cast numeric features to float
# so that counts such as number_of_reviews and minimum_nights stay numeric.
for c in nums_used:
    train_av[c] = train_av[c].astype(float); test_av[c] = test_av[c].astype(float)

automl = {}
cwd = os.getcwd(); os.chdir(out_dir)
try:
    for label, flag in [("AutoViML - Random Forest", False), ("AutoViML - XGBoost", True)]:
        t0 = time.time()
        model, feats, trainm, testm = Auto_ViML(train_av, TARGET, test_av, sample_submission="",
                                                hyper_param="RS", feature_reduction=True,
                                                scoring_parameter="rmse", Boosting_Flag=flag,
                                                Binning_Flag=False, Add_Poly=0, Stacking_Flag=False,
                                                Imbalanced_Flag=False, KMeans_Featurizer=False, verbose=0)
        automl[label] = dict(model=model, feats=feats, pred=testm[f"{TARGET}_predictions"].values,
                             secs=time.time() - t0, testm=testm)
finally:
    os.chdir(cwd)
    apply_style()   # AutoViML switches matplotlib to a seaborn theme
for k, v in automl.items():
    print(f"{k}: {type(v['model']).__name__}, {len(v['feats'])} features selected, {v['secs']:.0f}s")
    print("   selected:", v["feats"])
''')
code(r'''
for k, v in automl.items():
    results.append(score(k, v["pred"], v["secs"]))
    ens = f"{TARGET}_Ensembled_predictions"
    if ens in v["testm"].columns:
        results.append(score(f"{k} (AutoViML ensemble)", v["testm"][ens].values, np.nan))
res = pd.DataFrame(results).set_index("model").round(3)
display(Markdown(f"**Table 12.** Hold-out results on {len(yte):,} listings. RMSE/MAE/R² on log price; MAE and median absolute error (MedAE) in USD."))
res
''')
code(r'''
best_name = res.loc[[i for i in res.index if i in automl or i.startswith("Hist")], "RMSE (log)"].idxmin()
best_pred = automl[best_name]["pred"] if best_name in automl else hgb.predict(Xte_)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].scatter(yte, best_pred, s=3, color="0.4", alpha=0.5, rasterized=True)
lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("Actual log(1 + price)"); ax[0].set_ylabel("Predicted"); ax[0].set_title(f"(a) {best_name}")
err = pd.DataFrame({"room": F.loc[test_idx, "room_type"].values, "abs_err": np.abs(np.expm1(yte.values) - np.expm1(best_pred))})
med_err = err.groupby("room", observed=True).abs_err.median()
ax[1].bar(med_err.index.astype(str), med_err.values, color="0.6", edgecolor="black", hatch="//")
ax[1].set_ylabel("Median absolute error (USD)"); ax[1].set_title("(b) Error by room type")
savefig("airbnb_fig12_predictions", "Best model on the hold-out set: (a) predicted versus actual log price; (b) median absolute error by room type.")
m = automl["AutoViML - XGBoost"]["model"]
if hasattr(m, "feature_importances_"):
    imp = pd.Series(m.feature_importances_, index=automl["AutoViML - XGBoost"]["feats"]).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp.index, imp.values, color="0.5", edgecolor="black", lw=0.4)
    ax.set_xlabel("XGBoost feature importance (gain share)"); ax.tick_params(axis="y", labelsize=8)
    savefig("airbnb_fig13_importance", "Top-15 feature importances of the AutoViML XGBoost model.")
''')
md(OBS["results"])

md(r"""
## 12. Summary
""")
md(OBS["summary"])
code(r'''
# Save the prepared data set so Part 2 and later work can reuse it.
F.to_csv(ROOT / "data" / "airbnb_prepared.csv", index=False)
res.to_csv(REP / "airbnb_results.csv")
print("saved prepared data and results")
''')

build(C, "part1/01_tabular_airbnb_nyc.ipynb")
