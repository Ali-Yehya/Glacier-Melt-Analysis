# GlacioWatch — Implementation Walkthrough
### A Step-by-Step Explanation of Every Design Decision

---

## Table of Contents

1. [Problem Framing](#1-problem-framing)
2. [Dataset Selection & Why This CSV](#2-dataset-selection--why-this-csv)
3. [Library Choices](#3-library-choices)
4. [Exploratory Data Analysis](#4-exploratory-data-analysis)
5. [Data Preprocessing](#5-data-preprocessing)
6. [Feature Engineering](#6-feature-engineering)
7. [Train/Test Split & Scaling](#7-traintest-split--scaling)
8. [Regression Models](#8-regression-models)
9. [Classification Models](#9-classification-models)
10. [Hyperparameter Tuning Strategy](#10-hyperparameter-tuning-strategy)
11. [Evaluation Metrics](#11-evaluation-metrics)
12. [Comparative Analysis](#12-comparative-analysis)
13. [Conclusion & Limitations](#13-conclusion--limitations)

---

## 1. Problem Framing

### What we are trying to solve

The raw data tells us how fast each glacier is losing elevation (`dhdt`, measured in metres per year). A negative value means the glacier is shrinking — ice is melting faster than it accumulates. The two concrete questions we ask are:

**Regression:** Given observable properties of a glacier measurement (size, how long it was observed, how many satellite passes covered it), can we predict the exact elevation change rate (`dhdt`)?

**Classification:** Can we label each measurement as one of three severity classes — *Stable/Gaining*, *Moderate Loss*, *Severe Loss* — to support early warning systems that do not need exact numbers?

### Why two tasks instead of one

Regression and classification are complementary. Regression gives a continuous prediction useful for scientific analysis and projections. Classification is more actionable — a monitoring dashboard showing "this glacier is in the Severe Loss category" is immediately interpretable by policymakers who are not scientists. By solving both, the project covers the full requirements (4+ models for regression, 4+ for classification) and produces richer comparative analysis.

### Why glacier melt is a good DS problem

The signal is real, measurable, and the dataset comes from a peer-reviewed Nature paper (Hugonnet et al. 2021). The target variable (`dhdt`) is continuous and has natural class boundaries. The dataset is large enough (100K+ usable rows) to train ensemble models meaningfully but small enough to run on a laptop.

---

## 2. Dataset Selection & Why This CSV

### Files available

| File | Size | Status |
|------|------|--------|
| `dh_10_rgi60_pergla_rates.csv` | 26 MB | Already extracted |
| `dh_10_rgi60_pergla_cumul.csv.zip` | 26 MB | Zipped |
| `dh_10_rgi60_pergla_rates.csv.zip` | 7 MB | Zipped duplicate |
| `time_series_10.tar` | 33 MB | Tar archive (unknown extracted size) |

### Why `dh_10_rgi60_pergla_rates.csv` was chosen

**1. Already extracted.** No preprocessing step needed to unzip. Reduces failure points before even loading the data.

**2. Rates are the natural ML target.** The rates file stores *change rate per measurement period* — e.g., how fast glacier X was melting between 2005 and 2010. This is a per-observation row where each row has an independent set of features and a target value. This is the classic supervised learning format.

The cumulative file stores running totals. These are mathematically derived from the rates (cumsum), so they carry no additional information. Using cumulative values as a target would also introduce autocorrelation between rows of the same glacier, making the train/test split less reliable.

**3. 216K rows at 26 MB is ideal for a laptop.** The time series tar could be gigabytes when extracted (pixel-level satellite data). The rates CSV is large enough to train ensemble models but small enough to run RandomizedSearchCV without a GPU.

**4. Region 10 (North Asia) is meaningful.** The Tibetan Plateau and surrounding mountain ranges hold some of the world's most vulnerable glaciers. The data covers 5,151 glaciers over 2000–2020, giving 20 years of satellite-derived measurements.

### Understanding the column `dhdt` being missing for some rows

When you load the file, roughly half the rows have `dhdt = NaN`. This is not a data quality problem — it is intentional. Glaciers in the early RGI60-10 range (IDs 00001–02381) have `perc_area_res = 1.0`, meaning 100% of their area had to be resampled or gap-filled rather than directly measured. The Hugonnet et al. methodology only reports `dhdt` when there is sufficient observational data to compute a reliable estimate. For glaciers with only interpolated data, only the uncertainty (`err_dhdt`) is reported.

This means: rows without `dhdt` are informative about data quality but cannot be used as supervised learning targets. We drop them during preprocessing and document this as a known limitation.

---

## 3. Library Choices

### pandas and numpy

Standard. pandas handles tabular data loading, filtering, groupby operations, and the `pd.cut()` used to create classification bins. numpy handles array operations (log transforms, random index sampling for SVR subsampling, linspace for threshold computation).

### matplotlib and seaborn

Both are used together because they complement each other:
- **seaborn** for statistical plots: `heatmap`, `set_theme()` for consistent styling, `color_palette()`.
- **matplotlib** for fine-grained control: subplots, scatter with colorbars, filling between lines for confidence bands, bar charts with value annotations.

`sns.set_theme(style='darkgrid')` is called once at the top and affects all subsequent matplotlib figures, giving a consistent look without repeating style arguments.

### scikit-learn

The single best choice for a project like this. It provides:
- `train_test_split` with `stratify` — keeps class proportions balanced in both splits
- `StandardScaler` — zero-mean, unit-variance scaling for linear/SVM models
- `RandomizedSearchCV` — efficient hyperparameter search
- All five regression and four classification models used
- All evaluation metrics

### Why not PyTorch or TensorFlow?

Neural networks are overkill here. The dataset is tabular with engineered features. Tree ensembles typically outperform neural networks on tabular data with fewer observations and less hyperparameter sensitivity. The goal is also comparative analysis across classical ML methods, which is what the course requires.

### Why not XGBoost explicitly?

scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier` implement the same algorithm (gradient-boosted decision trees) as XGBoost's core but with no external dependency. XGBoost would be faster with `tree_method='hist'` but adds an `pip install xgboost` requirement that could fail on some machines. scikit-learn's implementation is sufficient to demonstrate the technique.

---

## 4. Exploratory Data Analysis

EDA serves two purposes: understanding the data well enough to make preprocessing decisions, and producing visualisations that go into the research paper.

### 4.1 Missing Value Analysis

```python
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
```

We compute both absolute count and percentage. Percentage is more meaningful because columns with 50% missing behave very differently from columns with 5% missing. A bar chart is produced so the reader immediately sees which columns are affected.

**What we found:** `dhdt`, `dvoldt`, `dmdt`, `dmdtda` and their error columns are all missing for the same rows — the sparse-coverage glaciers discussed in Section 2. This confirms they are the same rows and we can safely drop on `dhdt` without losing additional information.

### 4.2 Extracting Temporal Features Early

```python
df['start_year'] = df['period'].str[:4].astype(int)
df['end_year']   = df['period'].str[11:15].astype(int)
df['duration_years'] = df['end_year'] - df['start_year']
```

The `period` column is a string like `"2005-01-01_2010-01-01"`. We extract the start and end years using string slicing (positions 0–3 for start, 11–14 for end) and compute duration. These are done in EDA rather than preprocessing because we need `start_year` for the temporal trend plot.

String slicing is more robust than `datetime` parsing here because all rows follow the exact same format and no timezone or locale handling is needed.

### 4.3 Distribution of dhdt

```python
dhdt_valid = df['dhdt'].dropna()
axes[0].hist(dhdt_valid.clip(-6, 3), bins=90, ...)
```

We clip the histogram to [-6, 3] to prevent extreme outliers from dominating the x-axis. The clipping is only for the visualisation — the raw values are preserved in the dataframe.

Key observation: the distribution is approximately normal and centred below zero (around -0.5 to -1.0 m/yr), confirming systematic glacier loss. The few positive values represent glaciers that are advancing or in surge phases. This confirms that a regression model is appropriate (continuous, roughly normally distributed target) and that a balanced three-class split using quantiles will work.

### 4.4 Temporal Trend Analysis

```python
annual = df.groupby('start_year')['dhdt'].agg(['mean', 'std', 'count']).reset_index()
annual_f = annual[annual['count'] > 100]
```

We group by `start_year` and compute mean and standard deviation of dhdt. The `count > 100` filter removes years with very few observations (early single-year periods with sparse coverage) that would produce noisy points. The `fill_between` band shows ±1 standard deviation to convey variability.

**Why this plot matters:** It shows whether dhdt is trending more negative over time (accelerating melt). This is the core climate science question and makes the project relevant to the Climate Change bonus.

### 4.5 Area vs dhdt Scatter

```python
samp = df.dropna(subset=['dhdt']).sample(n=8000, random_state=RANDOM_STATE)
axes[0].scatter(samp['area'] / 1e6, samp['dhdt'].clip(-6, 3),
                c=samp['start_year'], cmap='plasma', ...)
axes[0].set_xscale('log')
```

We sample 8,000 rows to avoid overplotting. The x-axis is log-scaled because glacier areas span many orders of magnitude (from 0.01 km² to 3,000+ km²). Colouring by `start_year` adds a third dimension — you can see whether larger or smaller glaciers melt faster, and whether this changed over time.

**Why 8,000 rows?** Plotting all 100K points takes time and produces a blob. 8,000 points provide enough density to see the pattern without overplotting.

### 4.6 Correlation Heatmap

```python
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', mask=mask, ...)
```

The upper triangle is masked because the matrix is symmetric — showing both triangles doubles the visual noise without adding information. `RdYlGn` (red-yellow-green) is used so negative correlations are red, near-zero are yellow, and positive are green, which is intuitive.

**What to look for:** Features that correlate strongly with `dhdt` are good predictors. Features that correlate strongly with each other suggest multicollinearity (less of a problem for trees, more of a problem for linear models).

---

## 5. Data Preprocessing

### 5.1 Dropping NaN Targets

```python
model_df = df.dropna(subset=[TARGET] + FEATURES).copy().reset_index(drop=True)
```

We drop any row where `dhdt` (the regression target) is NaN, since we cannot train on observations with no known output. We also require all features to be non-null — this is a conservative choice that prevents any imputed feature from corrupting the model.

`.copy()` is called to avoid pandas `SettingWithCopyWarning` on subsequent assignments. `.reset_index(drop=True)` is called so that integer indexing with `svm_idx` and `tune_idx` works correctly later (a common source of bugs when numpy integer arrays are used to index pandas Series with non-contiguous indices).

### 5.2 Residual NaN Fill

```python
for col in FEATURES:
    if model_df[col].isnull().any():
        model_df[col].fillna(model_df[col].median(), inplace=True)
```

After dropping rows where `dhdt` is NaN, some engineered features might still have NaN (e.g., if `area` was zero causing a log issue). Median imputation is used rather than mean because it is robust to outliers. This loop is a safety net — in practice, the filter above handles most cases.

### 5.3 Creating the Classification Target

```python
q33 = model_df[TARGET].quantile(0.33)
q66 = model_df[TARGET].quantile(0.66)

model_df['melt_label'] = pd.cut(
    model_df[TARGET],
    bins=[-np.inf, q33, q66, np.inf],
    labels=[2, 1, 0]
).astype(int)
```

**Why quantile-based bins?** Fixed thresholds (e.g., "severe if dhdt < -1.0") would produce unbalanced classes because the distribution of dhdt varies by region, sensor, and era. Using the 33rd and 66th percentiles guarantees approximately equal class sizes regardless of the distribution shape. Balanced classes are important because:
1. Classifiers trained on imbalanced data learn to predict the majority class and ignore minorities.
2. Weighted metrics like F1-score assume balanced classes for fair comparison.

**Why labels [2, 1, 0] and not [0, 1, 2]?**
`pd.cut` assigns labels left-to-right from the lowest bin. The lowest bin is the most negative `dhdt` — the most severe loss. We assign it label `2` (Severe Loss) so the label ordering is: 0 = best (stable/gaining), 2 = worst (severe loss). This is intuitive for display but is arbitrary for the ML models — they treat labels as categories regardless.

---

## 6. Feature Engineering

Ten features are used. Here is the reasoning behind each:

| Feature | Derivation | Why it is informative |
|---------|-----------|----------------------|
| `log_area_km2` | `log(1 + area/1e6)` | Raw area spans 5 orders of magnitude. Log transform compresses this into a range ML models can handle without dominating other features. `log1p` (log of 1+x) handles the edge case of zero area. |
| `start_year` | `period[:4]` as int | Year captures long-term climate trend — 2000 vs 2019 measurements have systematically different dhdt due to accelerating warming. |
| `end_year` | `period[11:15]` as int | End year tells us when the observation window closes. Useful independently because some short windows end in particularly warm years. |
| `duration_years` | `end_year - start_year` | Longer observation windows average out year-to-year noise, producing more reliable (lower uncertainty) dhdt estimates. Duration directly predicts measurement reliability. |
| `perc_area_meas` | Raw column | Fraction of glacier area with direct satellite measurements. Higher = more reliable dhdt. A direct quality signal for the model. |
| `perc_area_res` | Raw column | Fraction of area gap-filled by resampling. Correlated with `perc_area_meas` but not redundant — a glacier can have both high measured and high resampled fractions (large glacier, partially obscured). |
| `valid_obs` | Raw column | Total number of valid satellite observations. A count-based quality signal. Correlated with duration but not identical — some periods have more satellite passes. |
| `valid_obs_py` | Raw column | Observations per year (valid_obs / duration). Normalises for duration so we can compare a 1-year period with many observations to a 10-year period with few. |
| `meas_ratio` | `perc_area_meas / (perc_area_meas + perc_area_res)` | Ratio of directly measured area to total covered area. Values near 1.0 = mostly direct measurements. Near 0.0 = mostly gap-filled. A single normalised quality score. |
| `obs_quality` | `valid_obs_py × perc_area_meas` | A composite quality score: high when both observation frequency AND spatial coverage are good. This interaction term captures cases where one is high but the other is low (e.g., many observations but only of a small part of the glacier). |

### What is deliberately excluded

- `err_dhdt` — this is the direct uncertainty of the target variable, making it data leakage. If `err_dhdt` is low, `dhdt` is reliable; if it is high, `dhdt` itself might be missing. Including it would inflate model performance artificially.
- `rgiid` — a glacier identifier, not a feature. Including it would cause the model to memorise individual glaciers rather than learning general patterns.
- `dmdt`, `dvoldt`, `dmdtda` — these are transformations of `dhdt` (same signal, different units or area normalisation). Including them would be data leakage.

---

## 7. Train/Test Split & Scaling

### Split Strategy

```python
X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
)
```

**80/20 split:** Standard for datasets of this size. With ~100K rows, 80K training and 20K test rows give reliable estimates of both training quality and generalisation. A smaller test set (e.g., 90/10) would reduce variance in metrics but increase risk of overfitting going undetected.

**`stratify=y_clf`:** Without stratification, there is a small chance the random split creates a test set with a different class distribution than the training set. Stratification forces both splits to have the same proportion of class 0, 1, and 2. This is especially important for the classification task.

**Single split (not k-fold):** The dataset is large enough that a single held-out test set provides stable metric estimates. k-fold CV is used inside `RandomizedSearchCV` for hyperparameter tuning, which is the appropriate place for it.

**`reset_index(drop=True)`:** After the split, we reset indices so that both train and test sets have indices 0, 1, 2, ..., N-1. This is critical because we later create numpy arrays like `svm_idx = [45, 1023, 7734, ...]` and use them to index into `X_train_sc[svm_idx]` (numpy array indexing) and `y_train_reg.iloc[svm_idx]` (pandas iloc). If indices were non-contiguous (e.g., 0, 2, 5, 9, ...) numpy and pandas indexing would produce different results.

### StandardScaler

```python
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
```

**Why scale?** Features like `valid_obs` can reach values in the thousands while `meas_ratio` is between 0 and 1. Without scaling, distance-based models (SVR, SVM) and gradient-based models (Logistic Regression, Linear Regression) are dominated by the large-magnitude features. A model trying to minimise a loss function with both `valid_obs = 3000` and `meas_ratio = 0.97` in the same feature vector will effectively ignore `meas_ratio`.

**Why fit only on training data?** `scaler.fit_transform(X_train)` learns the mean and standard deviation from the training set, then applies them to both train and test. If we fit on all data first, the test set statistics leak into the scaler — a subtle form of data leakage that inflates test performance.

**Tree models do not need scaling.** Decision trees split on thresholds (`feature > X`), so they are invariant to monotonic transformations like scaling. We use raw (unscaled) `X_train` and `X_test` for Random Forest and Gradient Boosting, and scaled `X_train_sc` / `X_test_sc` for Linear Regression, Ridge, Logistic Regression, SVR, and SVM.

### Subsampling for SVR/SVM

```python
SVM_SIZE = 15000
svm_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train_sc), SVM_SIZE, replace=False)
```

SVR and SVM with an RBF kernel have O(n²) time and O(n²) memory complexity in the training set size. On 80K rows, this would require ~50 GB of memory and hours of compute. 15,000 rows is chosen as a balance:
- Large enough to learn the general pattern (15K diverse examples across 5,151 glaciers and 42 periods)
- Small enough to train in under a minute on a standard laptop
- Without replacement ensures no duplicate training points

We use `np.random.RandomState(RANDOM_STATE)` (not `np.random.seed`) because `RandomState` objects are local and do not affect global random state used elsewhere in the notebook.

### Subsampling for Gradient Boosting tuning

```python
TUNE_SIZE = 25000
tune_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), TUNE_SIZE, replace=False)
```

Gradient Boosting is sequential (each tree depends on the previous one) and cannot parallelise across trees. With `n_iter=10` and `cv=3`, RandomizedSearchCV fits 30 models. At ~200 trees per model on 80K rows, this would take 20–40 minutes. Training on 25K rows brings this to 2–5 minutes.

After finding the best hyperparameters, the final model is refitted on the full training set:

```python
gb_reg_best = GradientBoostingRegressor(**gb_search.best_params_, random_state=RANDOM_STATE)
gb_reg_best.fit(X_train, y_train_reg)   # full data
```

This two-step approach — tune on subsample, refit on full — gives us fast hyperparameter search AND a final model trained on maximum data.

---

## 8. Regression Models

### Model 1: Linear Regression (Baseline)

```python
lr = LinearRegression()
lr.fit(X_train_sc, y_train_reg)
```

**Purpose:** Establish a baseline. If all other models cannot beat Linear Regression significantly, it means either the features are not informative or the relationship is genuinely linear. In this dataset, we expect Linear Regression to perform adequately but be surpassed by ensemble models because glacier melt involves non-linear interactions (e.g., the effect of observation density is different for large vs small glaciers).

**No hyperparameters.** Ordinary Least Squares has a closed-form solution. Nothing to tune. Training is near-instantaneous even on 80K rows.

### Model 2: Ridge Regression

```python
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_sc, y_train_reg)
```

**Why Ridge over plain Linear Regression?** Ridge adds L2 regularisation — it penalises large coefficients. This is useful when features are correlated (e.g., `valid_obs` and `valid_obs_py` are related; `perc_area_meas` and `meas_ratio` overlap). Correlated features can cause Linear Regression to produce unstable, large coefficients. Ridge shrinks them toward zero, trading a tiny bit of bias for lower variance (more stable generalisation).

`alpha=1.0` is a standard starting point. Hyperparameter tuning (e.g., with `RidgeCV`) could optimise this, but given that Ridge is being used as a secondary baseline, fixed alpha is acceptable.

### Model 3: Random Forest Regressor

```python
rf_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    rf_param_grid, n_iter=10, cv=3, scoring='r2', ...
)
rf_search.fit(X_train, y_train_reg)
```

**Why Random Forest?** It is one of the most reliable algorithms on tabular data. Key properties:
- **Bagging (Bootstrap Aggregating):** Each tree is trained on a random sample of rows with replacement. This reduces variance — the ensemble prediction is smoother than any single tree.
- **Feature randomisation:** At each split, only a random subset of features is considered. This decorrelates the trees, ensuring they learn different patterns.
- **Handles non-linearity automatically:** No need to manually specify interaction terms.
- **Robust to outliers:** Splits are threshold-based, so extreme dhdt values do not distort the model.
- **Feature importance:** By counting how much each feature reduces impurity across all trees, we get a free feature importance ranking.

`n_jobs=-1` uses all CPU cores, which is why Random Forest can run on the full 80K training set without subsampling.

**Hyperparameter grid:**
- `n_estimators`: More trees = more stable but diminishing returns above ~300.
- `max_depth`: Controls overfitting. `None` = fully grown trees (may overfit). `10` or `20` = regularised.
- `min_samples_split`: Minimum observations to split a node. Higher values prevent learning noise.
- `max_features`: `'sqrt'` is the standard recommendation for regression.

### Model 4: Gradient Boosting Regressor

```python
gb_search = RandomizedSearchCV(
    GradientBoostingRegressor(random_state=RANDOM_STATE),
    gb_param_grid, n_iter=10, cv=3, scoring='r2', ...
)
gb_search.fit(X_train.iloc[tune_idx], y_train_reg.iloc[tune_idx])
```

**Why Gradient Boosting?** While Random Forest builds trees in parallel (independently), Gradient Boosting builds them sequentially: each new tree corrects the residual errors of all previous trees. This makes it more powerful than Random Forest when tuned well, at the cost of longer training time and more sensitivity to hyperparameters.

The core idea: if the current ensemble predicts `dhdt = -0.5` but the true value is `-1.2`, the next tree specifically learns to predict the residual `-0.7`. After many rounds, the model becomes very accurate on the training data. Regularisation (controlled by `learning_rate`, `subsample`, `max_depth`) prevents overfitting.

**Key hyperparameters:**
- `learning_rate`: How much each new tree contributes. Lower = more trees needed but better generalisation.
- `n_estimators`: Number of boosting rounds.
- `max_depth`: Shallow trees (3–5) are preferred for GB because the ensemble learns complexity gradually.
- `subsample`: < 1.0 introduces stochastic gradient boosting — each tree sees only a fraction of rows, which reduces overfitting and speeds up training.

### Model 5: SVR (Support Vector Regressor)

```python
svr = SVR(kernel='rbf', C=10.0, epsilon=0.1, gamma='scale')
svr.fit(X_train_sc[svm_idx], y_train_reg.iloc[svm_idx])
```

**Why SVR?** It provides a fundamentally different approach from tree-based methods. SVR finds a hyperplane in a high-dimensional space (defined by the kernel) that fits as many training points as possible within an `epsilon`-tube. Points outside the tube are penalised. This makes SVR robust to outliers (extreme dhdt values have bounded influence) and capable of learning complex non-linear boundaries via the RBF kernel.

**RBF kernel:** The Radial Basis Function kernel computes similarity between samples as a Gaussian function of their distance in feature space. This allows SVR to learn arbitrary non-linear decision surfaces without explicitly specifying polynomial terms.

**`C=10.0`:** The regularisation parameter. Larger C means less regularisation — the model tries harder to fit every training point. C=10 is a reasonable default for normalised data.

**`epsilon=0.1`:** Points within 0.1 m/yr of the prediction are not penalised. This sets the "tube" width. 0.1 m/yr is reasonable given that `dhdt` measurements typically have uncertainties in the same range.

**`gamma='scale'`:** gamma = 1 / (n_features × variance). This automatically scales the kernel bandwidth to the data spread, avoiding the need to manually tune gamma.

---

## 9. Classification Models

### Creating the Target

Classification uses the same training/test data as regression. The `melt_label` column (0, 1, 2) derived from quantile-binning `dhdt` is used as `y_train_clf` / `y_test_clf`. We train and evaluate on the exact same train/test indices as regression so the comparison is fair.

### Model 1: Logistic Regression

```python
log_reg = LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE, n_jobs=-1)
log_reg.fit(X_train_sc, y_train_clf)
```

**Why Logistic Regression first?** Same reason as Linear Regression for the regression task: it is the simplest possible approach and establishes a baseline. Logistic Regression models the log-odds of class membership as a linear combination of features. Because our classification target is derived directly from `dhdt` (which has a roughly linear relationship with some features), Logistic Regression may perform surprisingly well.

`max_iter=1000` is increased from the default 100 because with 10 features and 80K rows, the L-BFGS solver sometimes needs more iterations to converge. Without this, scikit-learn would print a convergence warning.

### Model 2: Random Forest Classifier

```python
rf_clf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    rf_clf_grid, n_iter=10, cv=3, scoring='f1_weighted', ...
)
```

**Same architecture as the regressor but now with classification outputs.** Each tree votes for a class label instead of producing a numerical prediction. The ensemble vote is the final prediction. All the benefits of bagging and feature randomisation apply equally.

**`scoring='f1_weighted'`:** For hyperparameter tuning, we optimise F1-weighted rather than accuracy. Why? Accuracy treats all classes equally. F1-weighted accounts for class imbalance — even with our quantile-based balancing, the three classes may not be perfectly equal, and F1-weighted better reflects real-world performance.

### Model 3: Gradient Boosting Classifier

```python
gb_clf_best = GradientBoostingClassifier(**gb_clf_search.best_params_, random_state=RANDOM_STATE)
gb_clf_best.fit(X_train, y_train_clf)
```

**Same two-step approach as regression:** tune on 25K subsample, refit on full data. The rationale is identical — sequential nature of GB makes full-data tuning slow, but we want the final model to have seen as many examples as possible.

For classification, GB minimises the log-loss (cross-entropy) instead of mean squared error. Each boosting round fits a tree to the negative gradient of the log-loss with respect to current predictions — mathematically equivalent to gradient descent in function space.

### Model 4: SVM Classifier

```python
svc = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=RANDOM_STATE)
svc.fit(X_train_sc[svm_idx], y_train_clf.iloc[svm_idx])
```

**SVM for classification:** Instead of finding a regression hyperplane, SVM finds the maximum-margin decision boundary between classes. For multi-class problems (3 classes), scikit-learn's SVC uses the one-vs-one strategy by default: it trains one binary classifier for each pair of classes (3 classifiers for 3 classes) and takes a majority vote.

**Same subsample and hyperparameters as SVR** to maintain consistency and keep training time manageable.

---

## 10. Hyperparameter Tuning Strategy

### Why RandomizedSearchCV over GridSearchCV

GridSearchCV tries every possible combination. With our RF grid:
- `n_estimators`: 3 values
- `max_depth`: 4 values
- `min_samples_split`: 3 values
- `max_features`: 3 values

That is 3 × 4 × 3 × 3 = 108 combinations × 3 folds = 324 fits. At even 5 seconds per fit, that is 27 minutes just for RF regression.

RandomizedSearchCV samples `n_iter=10` random combinations = 30 fits = 2.5 minutes. Research (Bergstra & Bengio 2012) shows that random search finds equally good hyperparameters as grid search in a fraction of the time, especially when not all hyperparameters matter equally.

### Cross-validation within training data

`cv=3` inside RandomizedSearchCV means: for each hyperparameter combination, split the training data into 3 folds, train on 2, evaluate on 1, repeat, average the score. The best combination is then used to fit the final model on the full training data.

**Why cv=3 and not 5?** 5-fold CV is slightly more reliable but takes 5/3 × longer. With `n_iter=10` this is the difference between 30 and 50 fits. For a laptop, 3-fold is a practical compromise that still gives a reliable estimate.

### `random_state=RANDOM_STATE` everywhere

Setting the same integer seed in `RandomizedSearchCV`, `RandomForestRegressor`, `GradientBoostingRegressor`, `train_test_split`, and all subsampling operations means the entire experiment is reproducible. Running the notebook twice will produce identical results.

---

## 11. Evaluation Metrics

### Regression Metrics

**RMSE (Root Mean Squared Error):**
$$RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

Penalises large errors quadratically. A prediction of -1.5 when the true value is -0.3 (error of 1.2 m/yr) contributes 1.44 to the sum, while a prediction that is 0.3 m/yr off contributes only 0.09. Use RMSE when large errors are especially undesirable — which is true here because predicting a stable glacier as rapidly melting would be a serious misclassification.

**MAE (Mean Absolute Error):**
$$MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

Treats all errors equally. More interpretable than RMSE — an MAE of 0.5 means predictions are off by 0.5 m/yr on average. Less sensitive to outliers than RMSE.

**R² (Coefficient of Determination):**
$$R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

Measures what fraction of the variance in dhdt the model explains. R² = 1.0 is perfect. R² = 0.0 means the model is no better than predicting the mean for every sample. R² can be negative for very bad models. R² is scale-independent, making it the best single metric for comparing models with different error scales.

### Classification Metrics

**Accuracy:**
$$Accuracy = \frac{TP + TN}{Total}$$

Fraction of all predictions that are correct. Intuitive but can be misleading for imbalanced classes. Reported for completeness.

**Precision (weighted):**
$$Precision = \frac{TP}{TP + FP}$$

Of all samples predicted as class X, what fraction actually are class X? High precision = few false alarms. Important if acting on a "Severe Loss" prediction is costly.

**Recall (weighted):**
$$Recall = \frac{TP}{TP + FN}$$

Of all actual class X samples, what fraction were correctly identified? High recall = few missed cases. Important if failing to detect a severely melting glacier has serious consequences.

**F1-Score (weighted):**
$$F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$

Harmonic mean of precision and recall. The harmonic mean is lower than the arithmetic mean, which penalises models that are strong on one but weak on the other. Weighted F1 accounts for class support — larger classes contribute more to the overall score. This is our primary ranking metric.

**Why report all four?** For a monitoring system, both precision and recall matter: false alarms waste resources (low precision) and missed detections leave vulnerable glaciers unmonitored (low recall). The combination tells a more complete story than any single metric.

### Confusion Matrix

Shows the exact distribution of correct and incorrect predictions per class. Particularly useful for identifying which classes are confused with each other — e.g., does the model mistake "Severe Loss" for "Moderate Loss" or for "Stable"? The former is more acceptable than the latter.

---

## 12. Comparative Analysis

### Actual vs Predicted Plots (Regression)

```python
ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='Perfect fit')
```

The diagonal red dashed line represents perfect predictions (actual = predicted). Points above the diagonal = model under-predicted (predicted less loss than occurred). Points below = model over-predicted. The spread around the diagonal is proportional to the model's error. These plots are more informative than a single RMSE number — they reveal systematic biases (e.g., the model consistently under-predicts for highly negative dhdt values).

### Feature Importance

```python
rf_reg_imp = pd.Series(rf_reg_best.feature_importances_, index=FEATURES).sort_values()
```

Random Forest's `feature_importances_` is the mean decrease in impurity (Gini or MSE) attributed to each feature across all trees. Features that are used in more splits and reduce impurity more are ranked higher.

**Why this matters for the research paper:** Feature importance tells the reader which measurable glacier properties best predict melt rate. If `valid_obs_py` dominates, it means data quality drives predictions more than physical properties — a finding worth discussing.

### Side-by-Side R² and F1 Summary

The final comparison chart shows all models ranked by their primary metric (R² for regression, F1 for classification) with `RdYlGn` colour scale (red = worst, green = best). This gives an immediate visual ranking without needing to parse a table.

---

## 13. Conclusion & Limitations

### Design principles applied throughout

1. **No data leakage:** Scaler fit only on training data. Error columns (`err_dhdt`) excluded from features. Classification target derived only from `dhdt`, not from other output columns.
2. **Reproducibility:** Every random operation uses `RANDOM_STATE = 42`.
3. **Computational respect:** SVR/SVM use 15K subsamples. GB tuning uses 25K subsample. RF uses `n_jobs=-1` to maximise parallelism.
4. **Visual completeness:** Every major analysis step has a corresponding visualisation (distributions, trends, correlations, model comparison, confusion matrix, feature importance).

### Known limitations

- **~50% data drop:** Rows without `dhdt` are excluded. This is not random — low-coverage glaciers (which may behave differently) are systematically excluded. This introduces selection bias.
- **Single region:** RGI Region 10 (North Asia) only. Models trained here may not generalise to, e.g., the Alps or Patagonia.
- **SVR/SVM subsampling:** The 15K subsample means these models see only ~18% of the training data. Their true performance on full data might be better.
- **No temporal cross-validation:** A glacier's dhdt in 2005–2010 and 2010–2015 are not independent (they share the same glacier). Ideally, we would split by glacier ID or by time period to avoid inflated R².
- **Classification bins are relative:** The three classes are defined by the distribution within Region 10. A "Severe Loss" glacier here might be average in a different region.

### How to extend this project

1. **Include `err_dhdt` as a sample weight** in regression: rows with lower uncertainty should carry more weight during training.
2. **Try LightGBM or XGBoost** which use histogram-based splitting and are 10–100× faster than scikit-learn's GB, enabling full-data tuning without subsampling.
3. **Add climate forcing features** by joining with ERA5 reanalysis temperature and precipitation data by region and year.
4. **Time-aware cross-validation** (e.g., `TimeSeriesSplit`) to test whether models trained on 2000–2015 data can predict 2015–2020 melt rates.
5. **All-region analysis** by loading all 19 RGI region files and adding `reg` (region number) as a feature.
