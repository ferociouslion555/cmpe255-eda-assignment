OBS = {
"audit": r"""
**Observations.** The data contain no duplicate rows or listing identifiers, but four quality problems stand out in Table 3. Eleven listings have a price of $0, which is not a valid nightly rate. Fourteen listings require stays longer than 365 nights (maximum 1,250), which is incompatible with short-term rental. The price is heavily tailed: the 99th percentile is $799 while the maximum is $10,000 (Table 2). Finally, `last_review` and `reviews_per_month` are missing for 10,052 listings (20.6%), and every one of those listings has `number_of_reviews == 0`. The missingness is therefore structural rather than random, which determines how it is treated in Section 7. A further 17,533 listings (35.9%) report zero availability, a level too high to be measurement error; it more likely marks inactive or fully booked listings.
""",
"auto_eda": r"""
**Observations.** The three tools agree on the main symptoms. ydata-profiling raised five alerts: the two 20.6% missing columns, the extreme skew of `minimum_nights` (γ₁ = 21.8), and the large zero shares of `number_of_reviews` (20.6%) and `availability_365` (35.9%). Sweetviz adds a target-aware view that relates each feature to `price` (see the saved report). AutoViz classified `last_review` as an NLP text column, a mistake that shows why automated type inference has to be checked against the semantic audit in Table 1. None of the tools can tell *why* values are missing; the manual check in Section 3.1 resolves that.
""",
"missing": r"""
**Observations.** Only four columns contain missing values (Figure 1). `last_review` and `reviews_per_month` are missing in exactly the same rows, and all of those rows have zero reviews. The 16 missing `name` values and 21 missing `host_name` values are negligible; `host_name` is dropped in any case because it is personal data with no predictive role.
""",
"target": r"""
**Observations.** Raw price has a skewness of 19.1; after the log transform the skewness falls to 0.55 and the distribution is close to symmetric (Figure 2b). The median listing costs $106, the 90th percentile $269 and the 99.9th percentile $3,000. All models therefore predict `log(1 + price)`, and dollar errors are recovered by back-transformation.
""",
"borough": r"""
**Observations.** Room type separates prices more strongly than borough (Figure 3). Within every borough, an entire home costs roughly twice a private room: $191 vs $90 in Manhattan and $145 vs $65 in Brooklyn (Table 4). Across boroughs, Manhattan is the most expensive for every room type, and Staten Island and the Bronx are the cheapest. Manhattan and Brooklyn hold 85.4% of all listings (41,755 of 48,884), so models will be most reliable there.
""",
"map": r"""
**Observations.** Figure 4 shows a clear spatial price gradient: the darkest points cluster in Lower and Midtown Manhattan around Times Square and along the Brooklyn waterfront, and prices fade toward eastern Queens, the Bronx and Staten Island. Distance to the city centre is therefore a natural engineered feature (Section 9), and spatial clustering can capture districts at a finer scale than the five boroughs.
""",
"corr": r"""
**Observations.** The strongest rank correlation with log price is longitude (ρ = −0.44): listings further east, away from Manhattan, are cheaper (Figure 5). Every other numeric variable has |ρ| ≤ 0.14 with price, so the host and review variables carry little linear signal on their own. `number_of_reviews` and `reviews_per_month` are strongly correlated (ρ = 0.71), and `availability_365` correlates with host listing count (ρ = 0.41), which suggests that commercial hosts keep their calendars open.

Figure 6 shows three distributional features that a summary table hides: (a) the spike of 35.9% listings at zero availability; (b) a secondary peak at 30 nights (3,961 listings require 30 or 31 nights), consistent with hosts using monthly minimums to avoid New York's short-term rental rules; and (c) a heavy-tailed host distribution in which 115 hosts with 10 or more listings own 6.5% of the listings.
""",
"recency": r"""
**Observations.** The number of listings by month of last review stays low through 2018 and then rises sharply, peaking at about 12,600 listings in June 2019, the last full month before the snapshot date of 8 July 2019 (Figure 7). In total, 25,209 listings were reviewed in 2019. Listings whose last review is several years old are probably inactive. Review recency (`days_since_last_review`) is therefore kept as a feature instead of the raw date.
""",
"eda_table": r"""
**Table 5.** EDA findings and the preparation decisions they lead to.

| Finding | Evidence | Decision |
|---|---|---|
| Invalid prices and stays | 11 listings at $0; 14 with minimum stay > 365 nights | Remove (Section 5) |
| Structural missingness | `last_review`/`reviews_per_month` missing only when reviews = 0 | Rule-based fill, not statistical imputation (Section 7) |
| Heavy-tailed target | skewness 19.1 → 0.55 after log | Model `log(1 + price)` |
| Extreme prices within room types | $10,000 private room; $9,999 listings | Multivariate anomaly vote (Section 6) |
| Strong spatial gradient | ρ(longitude, log price) = −0.44; Figure 4 | Distance features and spatial clusters (Sections 8–9) |
| Room type dominates | entire home ≈ 2× private room in every borough | Keep as a categorical feature |
| High-cardinality neighbourhood | 221 levels | Frequency and out-of-fold target encoding |
| Monthly-minimum and zero-availability spikes | 3,961 at 30–31 nights; 35.9% zero availability | Binary indicator features |
| PII column | `host_name` | Drop |
""",
"cleaning": r"""
**Observations.** Cleaning removed 25 rows (Table 6): 11 with zero price and 14 with minimum stays above one year. Titles were stripped, `host_name` was dropped, the review date was parsed, and the categorical columns were converted to the `category` dtype. The assertion in the cell confirms that every missing review date belongs to a listing without reviews. A `has_reviews` indicator records this explicitly.
""",
"anomaly": r"""
**Observations.** The three detectors flag different listings (Table 7). The IQR rule flags 241 listings, while Isolation Forest and LOF each flag 489 by construction (1% contamination). Their pairwise overlaps are small (28–71 listings), which confirms that each captures a different notion of abnormality. Only 133 listings receive two or more votes (117 with two, 16 with all three), and these are removed. The removed listings are clearly atypical (Table 8): their median price is $700 against $105 for the retained listings, they have a median of one review, and they are available 260 days a year. The list includes a $10,000 private room in Astoria and two $9,999 listings that look like placeholder prices. Requiring agreement keeps the removal conservative: 0.27% of the data is dropped, and legitimate luxury listings flagged by a single detector are retained.
""",
"impute_bench": r"""
**Observations.** On values hidden at random, KNN imputation (k = 10, distance-weighted) is the most accurate: MAE 0.225 on the log scale, half the median imputer's 0.474 and below the iterative imputer's 0.299 (Table 9). This benchmark shows what each imputer achieves when values are *missing at random*. The real missing values in this dataset are not of that kind: a listing with no reviews has a true review rate of zero. Imputing a positive rate with KNN would invent activity that never happened, so the final step uses the exact rule below. KNN would be the choice for any column with genuinely random gaps.
""",
"clusters": r"""
**Observations.** For the spatial clustering, the silhouette score stays between 0.39 and 0.43 for every k from 4 to 20 (Figure 9a), so the score does not identify a single best k. We use k = 12 (silhouette 0.429), which separates Lower Manhattan (cluster 5, median $175), Midtown (cluster 3, $170) and Upper Manhattan/Harlem (cluster 0, $97) instead of treating Manhattan as one unit (Table 10, Figure 10b). The cheapest districts are in the Bronx, eastern Brooklyn and Queens ($67–$70).

For the behavioural clustering, the silhouette peaks at k = 3 (0.395, Figure 9b). The three segments have a clear interpretation (Table 11):
* **Segment 0 – active short-stay listings** (21,032): median 28 reviews, 1.89 reviews per month, last review 16 days before the snapshot.
* **Segment 1 – dormant listings** (22,598): median one review, zero availability, last review almost three years earlier.
* **Segment 2 – commercial long-stay listings** (5,107): 30-night minimum, hosts with a median of 10 listings, 297 available days, and the highest median price ($135).

The segments separate along the first principal component, which explains 47% of the variance (Figure 10a).
""",
"selection": r"""
**Observations.** Two rare keyword flags (`kw_penthouse`, `kw_shared`, prevalence < 1%) were removed, along with six features that duplicated a stronger partner (|ρ| > 0.90), for example `number_of_reviews` versus its log and `availability_365` versus `avail_frac`. In the mutual-information ranking (Figure 11), `room_type` is far ahead (0.56 nats), followed by the location features: neighbourhood frequency and out-of-fold median price, the spatial cluster, distance to Times Square, and longitude. The behavioural segment adds information that no single host variable provides. Most title keywords carry little information individually. Twenty-nine features pass the 0.005-nat threshold and go to modelling.
""",
"results": r"""
**Observations.** All learned models clear the mean baseline by a wide margin (Table 12). The best score comes from the default **HistGradientBoosting** model (RMSE 0.405 on the log scale, R² = 0.650, median absolute error $23). The AutoViML XGBoost model is close behind (RMSE 0.42, R² = 0.61, median error $24), followed by ridge regression (R² = 0.60) and the AutoViML random forest (R² = 0.57). AutoViML's own five-fold cross-validation agrees with this ordering (RMSE 0.428 for XGBoost, 0.446 for the random forest).

AutoViML did not beat a well-configured baseline here. Its randomized search selected a strongly regularised XGBoost model (γ = 8), and its recursive feature selection reduced the input to 16 features. Several location features dropped in that step (`dist_times_sq_km`, `neigh_freq`) rank highly in Figure 11. The XGBoost run also took 32 minutes on two CPU cores, against under a second for the baseline. AutoViML's contribution is the automated pipeline itself: encoding, SULOV feature reduction, model search and the ensemble are produced from a single call, and it confirms which features matter. In the importance plot (Figure 13), `room_type` dominates (73% of the gain), followed by out-of-fold neighbourhood price, spatial cluster, and the `studio` and `luxury` keywords.

The errors are not uniform (Figure 12b). The median absolute error is about $38 for entire homes against about $15 for private rooms and $11 for shared rooms, and the scatter in Figure 12a shows that the most expensive listings are systematically under-predicted. The remaining variance likely comes from information the dataset lacks: size, number of bedrooms, amenities and photos.
""",
"summary": r"""
1. **Data quality.** 25 invalid rows (zero price, stays longer than a year) were removed by rule, and 133 multivariate anomalies by majority vote of three detectors. In total 0.32% of the data was dropped.
2. **Missing data.** The 20.6% missing review fields are structural (no reviews ⇒ no date or rate). They were filled by rule rather than by a statistical imputer, even though KNN was the most accurate imputer in a missing-at-random benchmark.
3. **Clustering.** Spatial K-Means (k = 12) yielded districts that split Manhattan into three price tiers. Behavioural K-Means (k = 3) separated active, dormant and commercial long-stay listings, and both labels were used as features.
4. **Features.** Room type and location explain most of the price signal; text keywords add a small amount.
5. **Models.** The best hold-out result is R² = 0.65 on log price (median error $23). AutoViML's XGBoost model reaches R² = 0.61 automatically but does not outperform a default gradient-boosting baseline on this feature set.
""",
}
