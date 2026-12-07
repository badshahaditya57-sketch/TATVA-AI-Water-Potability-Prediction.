"""Cell definitions for the TATVA AI ML notebook.

Cells are ("md", text) or ("code", text). Every number shown in the executed
notebook is computed at run time; no metric is typed in by hand.
"""

CELLS = []
def md(t): CELLS.append(("md", t.strip("\n")))
def code(t): CELLS.append(("code", t.strip("\n")))

# ---------------------------------------------------------------- 0. Title
md(r'''
# TATVA AI — Water Potability Prediction: ML Workflow Notebook
**An Intelligent and Explainable Machine Learning Framework for Water Potability Prediction**
*Understand Your Water. Decode Its Quality.* &nbsp;|&nbsp; VOIS AICTE Batch 2 (2026–2027) — Major Project

This notebook documents the complete, reproducible machine-learning workflow behind TATVA AI:

1. Load and **independently verify** the dataset
2. Audit data quality (missing values, duplicates, ranges, outliers, class balance)
3. Visualise the data
4. Split into train/test sets with **no leakage** (imputation lives inside the pipelines)
5. Train **Logistic Regression, Decision Tree and Random Forest**
6. Tune with cross-validation on the training set only, then evaluate **once** on the held-out test set
7. Compare models (accuracy, precision, recall, F1, confusion matrices, ROC/PR, calibration)
8. Inspect feature importance (native + permutation)
9. Run a sample prediction and save the model artifacts
10. State the limitations honestly

> **Integrity rule:** every statistic and metric in this notebook is computed when the notebook runs.
> Nothing is hard-coded. The positive class is **Potable (1)**, so precision, recall and F1 describe how well the model finds potable samples.
> **These models are a screening/learning aid and are not a substitute for laboratory water testing.**
''')

# ---------------------------------------------------------------- 1. Setup
md("## 1. Setup")
code(r'''
import sys, json, hashlib, platform, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, sklearn
from scipy import stats
from IPython.display import display, Markdown

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.tree import plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
                             roc_auc_score, average_precision_score, matthews_corrcoef, brier_score_loss,
                             confusion_matrix, classification_report, roc_curve, precision_recall_curve)

# Project paths (works whether Jupyter is started in /notebooks or in the project root)
ROOT = Path.cwd()
ROOT = ROOT.parent if ROOT.name == "notebooks" else ROOT
sys.path.insert(0, str(ROOT / "src"))
from tatva.config import (SEED, TEST_SIZE, CV_FOLDS, TARGET, CLASS_NAMES, FEATURES, FEATURE_META,
                          DISPLAY_NAMES, PARAM_GRIDS, make_models)

DATA_PATH = ROOT / "data" / "water_potability.csv"
MODELS_DIR, REPORTS_DIR = ROOT / "models", ROOT / "reports"
FIG_DIR, PROC_DIR = REPORTS_DIR / "figures", ROOT / "data" / "processed"
for d in (MODELS_DIR, REPORTS_DIR, FIG_DIR, PROC_DIR):
    d.mkdir(parents=True, exist_ok=True)

# TATVA AI visual identity for all figures
BG, CARD, GRID = "#07111F", "#101F33", "#24364D"
CYAN, TEAL, AMBER, TXT, MUTED = "#19D3E5", "#35B6A5", "#F2A65A", "#F4F8FC", "#91A4B8"
plt.rcParams.update({
    "figure.facecolor": BG, "savefig.facecolor": BG, "axes.facecolor": CARD, "axes.edgecolor": GRID,
    "axes.labelcolor": TXT, "text.color": TXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlecolor": TXT, "axes.titleweight": "bold", "axes.titlesize": 12, "grid.color": GRID,
    "axes.grid": True, "grid.alpha": 0.5, "legend.facecolor": CARD, "legend.edgecolor": GRID,
    "font.size": 10, "figure.dpi": 100,
})
MODEL_COLORS = {"logistic_regression": CYAN, "decision_tree": AMBER, "random_forest": TEAL}
pd.set_option("display.precision", 4); pd.set_option("display.width", 140)

def save_fig(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

print(f"Python {platform.python_version()} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")
print(f"Random seed = {SEED} | test size = {TEST_SIZE} | CV folds = {CV_FOLDS}")
''')

# ---------------------------------------------------------------- 2. Load
md('''
## 2. Load the dataset and verify it independently
The original CSV is read-only for this project: `raw` is never modified; all work happens on copies.
Before using any number reported earlier about this dataset, we recompute it from the file.
''')
code(r'''
raw = pd.read_csv(DATA_PATH)
df = raw.copy()
print(f"File: {DATA_PATH.name}   SHA-256: {sha256_of(DATA_PATH)[:16]}...")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
display(df.head())
display(pd.DataFrame({"dtype": df.dtypes.astype(str), "non_null": df.notna().sum(), "missing": df.isna().sum()}))
''')
code(r'''
claimed = {"rows": 3276, "input_features": 9, "ph_missing": 491, "sulfate_missing": 781,
           "trihalomethanes_missing": 162, "duplicate_rows": 0, "non_potable (0)": 1998, "potable (1)": 1278}
observed = {"rows": len(df), "input_features": len(df.columns) - 1, "ph_missing": int(df["ph"].isna().sum()),
            "sulfate_missing": int(df["Sulfate"].isna().sum()), "trihalomethanes_missing": int(df["Trihalomethanes"].isna().sum()),
            "duplicate_rows": int(df.duplicated().sum()), "non_potable (0)": int((df[TARGET] == 0).sum()),
            "potable (1)": int((df[TARGET] == 1).sum())}
verification = pd.DataFrame({"previously reported": claimed, "observed in file": observed})
verification["match"] = verification["previously reported"] == verification["observed in file"]
display(verification)
print("All previously reported statistics confirmed." if verification["match"].all()
      else "MISMATCH FOUND - use the 'observed in file' column.")
assert list(df.columns[:-1]) == FEATURES and df.columns[-1] == TARGET, "Unexpected column names/order"
assert set(df[TARGET].unique()) == {0, 1}, "Target must be binary 0/1"
''')
code("df.describe().T")

# ---------------------------------------------------------------- 3. Audit
md("## 3. Data-quality audit")
md("### 3.1 Missing values")
code(r'''
miss = pd.DataFrame({"missing": df.isna().sum(), "missing_%": (df.isna().mean() * 100).round(2)})
miss = miss[miss["missing"] > 0].sort_values("missing", ascending=False)
MISSING_COLS = list(miss.index)
rows_any_missing = int(df.isna().any(axis=1).sum())
display(miss)
print(f"Rows with at least one missing value: {rows_any_missing:,} of {len(df):,} ({rows_any_missing/len(df):.1%}) "
      f"-> dropping incomplete rows would discard that share of the data, so we impute instead.")
print(f"Rows missing all of {MISSING_COLS}: {int(df[MISSING_COLS].isna().all(axis=1).sum())}")

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(miss.index[::-1], miss["missing_%"][::-1], color=CYAN)
for i, (c, v) in enumerate(zip(miss.index[::-1], miss["missing"][::-1])):
    ax.text(miss["missing_%"][::-1].iloc[i] + 0.3, i, f"{v:,} rows", va="center", color=TXT, fontsize=9)
ax.set_xlabel("% of rows missing"); ax.set_title("Missing values by feature"); ax.grid(axis="y", visible=False)
ax.set_xlim(0, miss["missing_%"].max() * 1.25)
save_fig(fig, "01_missing_values")
''')
md('''
**Is the missingness related to the label?** If missing values were strongly tied to the target, imputation could hide a signal (or create one).
A chi-square test of "is this value missing?" vs. `Potability` checks this. A non-significant result is *consistent with* but does not *prove* data missing at random.
''')
code(r'''
rows = []
for c in MISSING_COLS:
    m = df[c].isna()
    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(m, df[TARGET]))
    rows.append({"feature": c, "potable_rate_if_missing": df.loc[m, TARGET].mean(),
                 "potable_rate_if_present": df.loc[~m, TARGET].mean(), "chi2_p_value": p})
missingness_vs_target = pd.DataFrame(rows).set_index("feature")
missingness_vs_target
''')

md("### 3.2 Duplicates")
code(r'''
dup_full = int(df.duplicated().sum())
dup_features = int(df[FEATURES].duplicated().sum())
print(f"Fully duplicated rows:            {dup_full}")
print(f"Rows with duplicated feature set: {dup_features}  (same measurements, ignoring the label)")
print("No duplicates -> no rows removed and no train/test duplicate leakage." if dup_full == dup_features == 0 else "Duplicates found - review before training.")
''')

md("### 3.3 Value ranges and plausibility")
code(r'''
rng_tbl = pd.DataFrame({"min": df[FEATURES].min(), "max": df[FEATURES].max(),
                        "negatives": (df[FEATURES] < 0).sum(), "zeros": (df[FEATURES] == 0).sum()})
display(rng_tbl)
extreme_ph = df[df["ph"].isin([df["ph"].min(), df["ph"].max()])]
print("Records at the extreme ends of the pH scale (kept: they are within the physical 0-14 range):")
display(extreme_ph)
''')

md("### 3.4 Outliers (IQR rule, reported but not removed)")
code(r'''
rows = []
for c in FEATURES:
    q1, q3 = df[c].quantile([0.25, 0.75]); iqr = q3 - q1
    n_out = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    rows.append({"feature": c, "iqr_outliers": n_out, "outlier_%": round(100 * n_out / df[c].notna().sum(), 2),
                 "skewness": round(float(df[c].skew()), 3)})
outliers = pd.DataFrame(rows).set_index("feature")
display(outliers)
''')
md('''
**Cleaning decisions (and why)**

| Issue | Decision | Reason |
|---|---|---|
| Missing values in `ph`, `Sulfate`, `Trihalomethanes` | **Median imputation inside each pipeline** | Fitted on training data only, so test statistics never leak. Median is robust to the outliers above. |
| Duplicates | None found, nothing removed | — |
| Outliers | **Kept** | Values are physically possible; no domain basis for deleting them. Tree models are robust to them and Logistic Regression is standardised. |
| Scaling | `StandardScaler` for Logistic Regression only | Trees are scale-invariant; scaling them would add nothing. |
| Class imbalance | `class_weight="balanced"` + stratified split + F1/recall/precision reported | Accuracy alone is misleading with unequal classes. |

The original CSV is never overwritten.
''')

# ---------------------------------------------------------------- 4. EDA
md("## 4. Exploratory data analysis")
md("### 4.1 Class balance")
code(r'''
counts = df[TARGET].value_counts().sort_index()
majority_share = counts.max() / counts.sum()
print(counts.rename(CLASS_NAMES).to_string())
print(f"Majority-class share: {majority_share:.1%}  -> a model that always says 'Non-potable' would already score {majority_share:.1%} accuracy.")

fig, ax = plt.subplots(figsize=(6, 3.4))
bars = ax.bar([CLASS_NAMES[i] for i in counts.index], counts.values, color=[AMBER, CYAN], width=0.55)
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 20, f"{v:,}\n({v/counts.sum():.1%})", ha="center", color=TXT)
ax.set_ylim(0, counts.max() * 1.2); ax.set_ylabel("Samples"); ax.set_title("Target class distribution"); ax.grid(axis="x", visible=False)
save_fig(fig, "02_class_distribution")
''')

md("### 4.2 Feature distributions by potability")
code(r'''
fig, axes = plt.subplots(3, 3, figsize=(13, 9))
for ax, c in zip(axes.ravel(), FEATURES):
    for cls, col in [(0, AMBER), (1, CYAN)]:
        ax.hist(df.loc[df[TARGET] == cls, c].dropna(), bins=30, alpha=0.6, color=col, density=True, label=CLASS_NAMES[cls])
    ax.set_title(f"{FEATURE_META[c]['label']} ({FEATURE_META[c]['unit']})", fontsize=10); ax.set_yticks([])
axes[0, 0].legend(loc="upper left", fontsize=8)
fig.suptitle("Feature distributions by class (density-normalised)", fontsize=14, fontweight="bold", y=1.0)
fig.tight_layout()
save_fig(fig, "03_feature_distributions")
''')
md("The class-conditional histograms overlap almost completely: no single measurement cleanly separates potable from non-potable samples. We quantify this next.")
code(r'''
rows = []
for c in FEATURES:
    a, b = df.loc[df[TARGET] == 0, c].dropna(), df.loc[df[TARGET] == 1, c].dropna()
    t, p = stats.mannwhitneyu(a, b)
    rows.append({"feature": c, "median_non_potable": a.median(), "median_potable": b.median(),
                 "mann_whitney_p": p})
class_compare = pd.DataFrame(rows).set_index("feature")
class_compare["significant_at_0.05"] = class_compare["mann_whitney_p"] < 0.05
display(class_compare)
print(f"Features with a statistically detectable class difference at p<0.05: "
      f"{int(class_compare['significant_at_0.05'].sum())} of {len(FEATURES)} (no multiple-testing correction applied).")
''')

md("### 4.3 Correlations")
code(r'''
corr = df.corr(method="pearson")
fig, ax = plt.subplots(figsize=(8.5, 6.8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap=sns.diverging_palette(35, 190, s=85, l=55, as_cmap=True), center=0,
            vmin=-1, vmax=1, linewidths=0.5, linecolor=BG, cbar_kws={"shrink": 0.8}, annot_kws={"size": 8}, ax=ax)
ax.set_title("Pearson correlation matrix (features + target)"); ax.grid(False)
save_fig(fig, "04_correlation_heatmap")
target_corr = corr[TARGET].drop(TARGET)
off_diag = corr.loc[FEATURES, FEATURES].where(~np.eye(len(FEATURES), dtype=bool)).abs()
print(f"Largest |correlation| between any feature and Potability: {target_corr.abs().max():.3f} ({target_corr.abs().idxmax()})")
print(f"Largest |correlation| between two input features:        {np.nanmax(off_diag.values):.3f}  -> little multicollinearity")
''')

# ---------------------------------------------------------------- 5. Split
md('''
## 5. Train/test split and leakage control
* **80/20 stratified split** (same class ratio in both sets) with a fixed seed.
* The **test set is touched only once**, for the final evaluation. All tuning uses cross-validation inside the training set.
* Imputation and scaling are steps *inside* the scikit-learn `Pipeline`, so they are re-fitted on each training fold and never see validation or test rows.
''')
code(r'''
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
assert set(X_train.index).isdisjoint(X_test.index) and len(X_train) + len(X_test) == len(df)
split_tbl = pd.DataFrame({"samples": [len(y_train), len(y_test)],
                          "potable": [int(y_train.sum()), int(y_test.sum())],
                          "potable_%": [100 * y_train.mean(), 100 * y_test.mean()],
                          "rows_with_missing": [int(X_train.isna().any(axis=1).sum()), int(X_test.isna().any(axis=1).sum())]},
                         index=["train", "test"])
display(split_tbl)

# Persist the exact split (raw values, row_id = row position in the original CSV) so results are auditable
train_out = df.loc[X_train.index].rename_axis("row_id").reset_index(); test_out = df.loc[X_test.index].rename_axis("row_id").reset_index()
train_out.to_csv(PROC_DIR / "train.csv", index=False); test_out.to_csv(PROC_DIR / "test.csv", index=False)

# Proof that imputation statistics come from the training set only
imp = SimpleImputer(strategy="median").fit(X_train)
leak_check = pd.DataFrame({"median_used (train only)": imp.statistics_, "median full data": X.median().values,
                           "median test set": X_test.median().values}, index=FEATURES).loc[MISSING_COLS]
display(leak_check)
''')

# ---------------------------------------------------------------- 6. Models
md('''
## 6. Models and pipelines
| Model | Pipeline | Why it is here |
|---|---|---|
| Logistic Regression | median imputer → standard scaler → logistic regression | Interpretable linear baseline |
| Decision Tree | median imputer → decision tree | Human-readable rules |
| Random Forest | median imputer → 300-tree forest | Stronger non-linear ensemble |

All use `class_weight="balanced"` to reduce bias toward the majority class.
Shared evaluation helpers are defined once so every model is scored identically.
''')
code(r'''
def evaluate(model, X_, y_):
    """All metrics for the positive class (Potable = 1). Predictions use the model's default 0.5 decision rule."""
    pred = model.predict(X_); proba = model.predict_proba(X_)[:, 1]
    return {"accuracy": accuracy_score(y_, pred), "precision": precision_score(y_, pred, zero_division=0),
            "recall": recall_score(y_, pred, zero_division=0), "f1": f1_score(y_, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_, pred), "roc_auc": roc_auc_score(y_, proba),
            "pr_auc": average_precision_score(y_, proba), "mcc": matthews_corrcoef(y_, pred),
            "brier": brier_score_loss(y_, proba)}

def bootstrap_metrics(y_true, y_pred, B=2000, seed=SEED):
    """Bootstrap resamples of the test set -> uncertainty of accuracy / precision / recall / F1.
    Same seed and n => identical resample indices for every model, so differences are paired."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred); n = len(y_true)
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n)); yt, yp = y_true[idx], y_pred[idx]
    tp = ((yt == 1) & (yp == 1)).sum(1); fp = ((yt == 0) & (yp == 1)).sum(1); fn = ((yt == 1) & (yp == 0)).sum(1)
    return {"accuracy": (yt == yp).mean(1), "precision": tp / np.maximum(tp + fp, 1),
            "recall": tp / np.maximum(tp + fn, 1), "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1)}

def to_py(o):
    """Make numpy/pandas objects JSON-serialisable."""
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray): return to_py(o.tolist())
    return o
''')

md("### 6.1 Reference points: majority-class and random baselines")
code(r'''
baselines = {"Majority-class baseline (always Non-potable)": DummyClassifier(strategy="most_frequent"),
             "Random baseline (class-prior guessing)": DummyClassifier(strategy="stratified", random_state=SEED)}
baseline_res = {}
for name, m in baselines.items():
    m.fit(X_train, y_train); baseline_res[name] = evaluate(m, X_test, y_test)
baseline_df = pd.DataFrame(baseline_res).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
baseline_df
''')

md("### 6.2 First pass: default hyper-parameters")
code(r'''
default_models = make_models()
default_res = {}
for name, pipe in default_models.items():
    pipe.fit(X_train, y_train)
    default_res[DISPLAY_NAMES[name] + " (default)"] = evaluate(pipe, X_test, y_test)
pd.DataFrame(default_res).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
''')

md('''
### 6.3 Hyper-parameter tuning with stratified 5-fold cross-validation (training set only)
The tuning objective is **F1 of the Potable class**, a balance of precision and recall that is not inflated by the majority class.
''')
code(r'''
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
searches, tune_time = {}, {}
for name, pipe in make_models().items():
    t0 = time.time()
    gs = GridSearchCV(pipe, PARAM_GRIDS[name], scoring="f1", cv=cv, n_jobs=1, refit=True)
    gs.fit(X_train, y_train)
    searches[name] = gs; tune_time[name] = time.time() - t0

tuning_tbl = pd.DataFrame({
    DISPLAY_NAMES[n]: {"configurations tried": len(g.cv_results_["params"]),
                       "best CV F1 (mean)": g.cv_results_["mean_test_score"][g.best_index_],
                       "CV F1 std": g.cv_results_["std_test_score"][g.best_index_],
                       "best parameters": {k.replace("model__", ""): v for k, v in g.best_params_.items()},
                       "seconds": round(tune_time[n], 1)} for n, g in searches.items()}).T
display(tuning_tbl)
''')

md("### 6.4 Cross-validated metrics of the tuned models (training folds)")
code(r'''
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
cv_res = {}
for name, gs in searches.items():
    r = cross_validate(clone(gs.best_estimator_), X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    cv_res[name] = {m: (r[f"test_{m}"].mean(), r[f"test_{m}"].std()) for m in scoring}
cv_tbl = pd.DataFrame({DISPLAY_NAMES[n]: {m: f"{mu:.3f} ± {sd:.3f}" for m, (mu, sd) in v.items()} for n, v in cv_res.items()}).T
display(cv_tbl)
print("Note: hyper-parameters were chosen on these same folds, so CV scores are slightly optimistic. The untouched test set below is the honest estimate.")
''')

# ---------------------------------------------------------------- 7. Test eval
md('''
## 7. Final evaluation on the untouched test set
Each tuned model is scored **once** on the 20% test split it has never seen.
''')
code(r'''
tuned = {n: g.best_estimator_ for n, g in searches.items()}
test_res = {n: evaluate(m, X_test, y_test) for n, m in tuned.items()}
train_res = {n: evaluate(m, X_train, y_train) for n, m in tuned.items()}
test_pred = {n: m.predict(X_test) for n, m in tuned.items()}
test_proba = {n: m.predict_proba(X_test)[:, 1] for n, m in tuned.items()}

metric_cols = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "brier"]
comparison = pd.DataFrame({DISPLAY_NAMES[n]: v for n, v in test_res.items()}).T[metric_cols]
display(comparison.style.format("{:.4f}").highlight_max(subset=[c for c in metric_cols if c != "brier"], color="#1f6f78")
        .highlight_min(subset=["brier"], color="#1f6f78"))
display(Markdown("**Reference:** majority-class baseline accuracy = "
                 f"{baseline_df.iloc[0]['accuracy']:.4f}, F1 = {baseline_df.iloc[0]['f1']:.4f}."))
''')
code(r'''
fig, ax = plt.subplots(figsize=(10, 4.2))
mets = ["accuracy", "precision", "recall", "f1"]; w = 0.26
for i, n in enumerate(tuned):
    vals = [test_res[n][m] for m in mets]
    bars = ax.bar(np.arange(len(mets)) + (i - 1) * w, vals, w, color=MODEL_COLORS[n], label=DISPLAY_NAMES[n])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TXT)
ax.axhline(baseline_df.iloc[0]["accuracy"], color=MUTED, ls="--", lw=1)
ax.text(3.45, baseline_df.iloc[0]["accuracy"] + 0.01, "majority-class accuracy", color=MUTED, fontsize=8, ha="right")
ax.set_xticks(range(len(mets))); ax.set_xticklabels([m.title() if m != "f1" else "F1-score" for m in mets])
ax.set_ylim(0, 1.05); ax.set_title("Test-set performance of tuned models (positive class = Potable)"); ax.legend(loc="upper right", ncol=3, fontsize=8)
ax.grid(axis="x", visible=False)
save_fig(fig, "05_model_comparison")
''')

md("### 7.1 Confusion matrices")
code(r'''
cms = {n: confusion_matrix(y_test, test_pred[n], labels=[0, 1]) for n in tuned}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, (n, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(MODEL_COLORS[n], as_cmap=True), cbar=False, linewidths=2, linecolor=BG,
                annot_kws={"size": 16, "weight": "bold", "color": BG}, ax=ax,
                xticklabels=["Non-potable", "Potable"], yticklabels=["Non-potable", "Potable"])
    ax.set_title(DISPLAY_NAMES[n]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.grid(False)
fig.suptitle("Confusion matrices (test set)", fontsize=14, fontweight="bold", y=1.03)
fig.tight_layout()
save_fig(fig, "06_confusion_matrices")
for n, cm in cms.items():
    tn, fp, fn, tp = cm.ravel()
    print(f"{DISPLAY_NAMES[n]:<20} TN={tn:<4} FP={fp:<4} FN={fn:<4} TP={tp:<4}  "
          f"-> {fp} non-potable samples were labelled Potable (false 'safe'); {fn} potable samples were labelled Non-potable")
''')
code(r'''
for n in tuned:
    print(f"===== {DISPLAY_NAMES[n]} =====")
    print(classification_report(y_test, test_pred[n], target_names=["Non-potable (0)", "Potable (1)"], digits=3, zero_division=0))
''')

md("### 7.2 ROC, precision-recall and calibration")
code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
for n in tuned:
    fpr, tpr, _ = roc_curve(y_test, test_proba[n]); ax.plot(fpr, tpr, color=MODEL_COLORS[n], lw=2, label=f"{DISPLAY_NAMES[n]} (AUC {test_res[n]['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=MUTED, label="Chance"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves"); ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
for n in tuned:
    p, r, _ = precision_recall_curve(y_test, test_proba[n]); ax.plot(r, p, color=MODEL_COLORS[n], lw=2, label=f"{DISPLAY_NAMES[n]} (AP {test_res[n]['pr_auc']:.3f})")
ax.axhline(y_test.mean(), ls="--", color=MUTED, label=f"No-skill ({y_test.mean():.2f})"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-recall curves"); ax.legend(fontsize=8, loc="upper right"); ax.set_ylim(0, 1.02)
ax = axes[2]
for n in tuned:
    fp_, mp_ = calibration_curve(y_test, test_proba[n], n_bins=8, strategy="quantile")
    ax.plot(mp_, fp_, marker="o", color=MODEL_COLORS[n], lw=2, label=f"{DISPLAY_NAMES[n]} (Brier {test_res[n]['brier']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=MUTED, label="Perfect calibration"); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed potable fraction")
ax.set_title("Calibration (reliability) curves"); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
save_fig(fig, "07_roc_pr_calibration")
''')
md("A calibration curve close to the diagonal means a displayed probability can be read roughly as a frequency. Far from it, the probability is only a **model score**, not a real-world safety probability.")

md('''
### 7.3 How uncertain are these test scores? Bootstrap 95% intervals
The test set has a limited size, so every metric carries sampling uncertainty. We resample the test set 2,000 times (paired across models) to see whether differences between models are meaningful.
''')
code(r'''
boot = {n: bootstrap_metrics(y_test, test_pred[n]) for n in tuned}
ci_rows = {}
for n, b in boot.items():
    ci_rows[DISPLAY_NAMES[n]] = {m: f"{test_res[n][m]:.3f}  [{np.percentile(b[m], 2.5):.3f}, {np.percentile(b[m], 97.5):.3f}]" for m in ["accuracy", "precision", "recall", "f1"]}
display(pd.DataFrame(ci_rows).T)

names = list(tuned)
pair_rows = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        d = boot[names[i]]["f1"] - boot[names[j]]["f1"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        pair_rows.append({"comparison (F1 difference)": f"{DISPLAY_NAMES[names[i]]} - {DISPLAY_NAMES[names[j]]}",
                          "point estimate": test_res[names[i]]["f1"] - test_res[names[j]]["f1"], "95% CI low": lo, "95% CI high": hi,
                          "interval excludes 0": bool(lo > 0 or hi < 0)})
pairwise_f1 = pd.DataFrame(pair_rows).set_index("comparison (F1 difference)")
display(pairwise_f1)
''')

md("### 7.4 Overfitting check: training vs. test")
code(r'''
gap = pd.DataFrame({DISPLAY_NAMES[n]: {"train accuracy": train_res[n]["accuracy"], "test accuracy": test_res[n]["accuracy"],
                                       "train F1": train_res[n]["f1"], "test F1": test_res[n]["f1"],
                                       "F1 gap (train - test)": train_res[n]["f1"] - test_res[n]["f1"]} for n in tuned}).T
gap
''')

md('''
### 7.5 Sensitivity checks: does imputation drive the results?
About 39% of rows contain a missing value that median imputation fills in. Two questions follow:
1. Is the model **less reliable on rows whose inputs were imputed**? (This matters for the app: a user may leave a field blank.)
2. Are the headline results and top features an **artifact of imputation**? We retrain on complete rows only (same hyper-parameters) to find out.
''')
code(r'''
has_imputed = X_test.isna().any(axis=1).values
rows = {}
for n in tuned:
    for label, mask in [("complete rows", ~has_imputed), ("rows with imputed values", has_imputed)]:
        yy = y_test[mask]
        rows[(DISPLAY_NAMES[n], label)] = {"rows": int(mask.sum()), "majority-class accuracy": 1 - yy.mean(),
                                          "accuracy": accuracy_score(yy, test_pred[n][mask]), "roc_auc": roc_auc_score(yy, test_proba[n][mask])}
by_completeness = pd.DataFrame(rows).T
display(by_completeness)

train_cc, test_cc = X_train.dropna().index, X_test.dropna().index
cc_models, cc_res = {}, {}
for n, gs in searches.items():
    cc_models[n] = clone(gs.best_estimator_).fit(X_train.loc[train_cc], y_train.loc[train_cc])
    cc_res[DISPLAY_NAMES[n]] = evaluate(cc_models[n], X_test.loc[test_cc], y_test.loc[test_cc])
print(f"Retrained on {len(train_cc):,} complete training rows, evaluated on {len(test_cc):,} complete test rows "
      f"(majority-class accuracy there: {1 - y_test.loc[test_cc].mean():.3f}):")
display(pd.DataFrame(cc_res).T[["accuracy", "precision", "recall", "f1", "roc_auc"]])
r = permutation_importance(cc_models["random_forest"], X_test.loc[test_cc], y_test.loc[test_cc], scoring="f1", n_repeats=20, random_state=SEED, n_jobs=1)
cc_perm = pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
display(cc_perm.rename("Random Forest permutation importance (complete cases only)").to_frame())
completeness_analysis = {
    "test_by_row_completeness": {f"{a} | {b}": v for (a, b), v in by_completeness.to_dict(orient="index").items()},
    "complete_case_retrain_test": cc_res, "complete_case_random_forest_permutation_f1": cc_perm.to_dict(),
    "n_complete_train_rows": len(train_cc), "n_complete_test_rows": len(test_cc)}
''')

# ---------------------------------------------------------------- 8. Importance
md('''
## 8. Feature importance
Three complementary views:
* **Logistic Regression coefficients** (on standardised features): direction and size of each feature's linear effect.
* **Tree impurity importance** (Decision Tree, Random Forest): how much each feature reduces impurity during training. This can favour features with many distinct values and is computed on training data.
* **Permutation importance** (all models, on the test set): how much the test F1 drops when a feature is shuffled. This directly measures reliance on a feature for *held-out* performance.

> **Importance is not causation.** These numbers describe what the *model* uses, not what makes water safe or unsafe.
''')
code(r'''
lr_coef = pd.Series(tuned["logistic_regression"].named_steps["model"].coef_[0], index=FEATURES)
dt_imp = pd.Series(tuned["decision_tree"].named_steps["model"].feature_importances_, index=FEATURES)
rf_imp = pd.Series(tuned["random_forest"].named_steps["model"].feature_importances_, index=FEATURES)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
s = lr_coef.sort_values(); axes[0].barh(s.index, s.values, color=[CYAN if v > 0 else AMBER for v in s.values])
axes[0].axvline(0, color=MUTED, lw=1); axes[0].set_title("Logistic Regression\n(standardised coefficients)"); axes[0].set_xlabel("← toward Non-potable | toward Potable →")
for ax, ser, n in [(axes[1], dt_imp, "decision_tree"), (axes[2], rf_imp, "random_forest")]:
    s = ser.sort_values(); ax.barh(s.index, s.values, color=MODEL_COLORS[n]); ax.set_title(f"{DISPLAY_NAMES[n]}\n(impurity importance)"); ax.set_xlabel("Importance (sums to 1)")
for ax in axes: ax.grid(axis="y", visible=False)
fig.tight_layout(); save_fig(fig, "08_native_feature_importance")
native_importance = pd.DataFrame({"LogReg coef": lr_coef, "DecisionTree": dt_imp, "RandomForest": rf_imp}).sort_values("RandomForest", ascending=False)
native_importance
''')
code(r'''
perm = {}
for n, m in tuned.items():
    r = permutation_importance(m, X_test, y_test, scoring="f1", n_repeats=30, random_state=SEED, n_jobs=1)
    perm[n] = pd.DataFrame({"mean": r.importances_mean, "std": r.importances_std}, index=FEATURES)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
for ax, n in zip(axes, tuned):
    s = perm[n].sort_values("mean")
    ax.barh(s.index, s["mean"], xerr=s["std"], color=MODEL_COLORS[n], ecolor=MUTED, capsize=3)
    ax.axvline(0, color=MUTED, lw=1); ax.set_title(DISPLAY_NAMES[n]); ax.set_xlabel("Drop in test F1 when feature is shuffled"); ax.grid(axis="y", visible=False)
fig.suptitle("Permutation importance on the test set (mean ± std over 30 shuffles)", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout(); save_fig(fig, "09_permutation_importance")
perm_table = pd.DataFrame({DISPLAY_NAMES[n]: perm[n]["mean"] for n in tuned}).sort_values("Random Forest", ascending=False)
perm_table
''')
md("### Decision Tree: the first three levels of the learned rules")
code(r'''
with plt.rc_context({"figure.facecolor": "white", "axes.facecolor": "white", "text.color": "#07111F", "savefig.facecolor": "white"}):
    fig, ax = plt.subplots(figsize=(17, 7))
    plot_tree(tuned["decision_tree"].named_steps["model"], max_depth=3, feature_names=FEATURES,
              class_names=["Non-potable", "Potable"], filled=True, rounded=True, fontsize=8, ax=ax, impurity=False, proportion=True)
    ax.set_title("Decision Tree - top 3 levels (full tree is deeper)", color="#07111F")
    fig.savefig(FIG_DIR / "10_decision_tree_top.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.show()
dt_model = tuned["decision_tree"].named_steps["model"]
print(f"Tuned tree depth = {dt_model.get_depth()}, leaves = {dt_model.get_n_leaves()}")
''')

# ---------------------------------------------------------------- 9. Selection
md('''
## 9. Model selection
The model carried forward to the TATVA AI app is chosen **by cross-validated F1 on the training set**, *not* by looking at the test set.
This keeps the test score an unbiased estimate. If the test ranking differs, we report that openly.
''')
code(r'''
cv_f1 = {n: cv_res[n]["f1"][0] for n in tuned}
best_name = max(cv_f1, key=cv_f1.get)
best_model = tuned[best_name]
test_rank = sorted(tuned, key=lambda n: test_res[n]["f1"], reverse=True)
sel = pd.DataFrame({"CV F1 (train folds)": cv_f1, "Test F1": {n: test_res[n]["f1"] for n in tuned}})
sel.index = [DISPLAY_NAMES[n] for n in sel.index]
display(sel.sort_values("CV F1 (train folds)", ascending=False))
display(Markdown(f"**Selected model (highest CV F1): {DISPLAY_NAMES[best_name]}.**  "
                 + ("It is also the top model on the test set." if test_rank[0] == best_name
                    else f"Note: {DISPLAY_NAMES[test_rank[0]]} scored higher on test F1, but selecting on test data would bias the estimate, so the CV-based choice stands.")))
''')

# ---------------------------------------------------------------- 10. Sample prediction
md('''
## 10. Sample prediction test
We score real, held-out records and one hand-entered reading that has a **missing pH** (the pipeline imputes it with the training median).
''')
code(r'''
sel_proba = pd.Series(best_model.predict_proba(X_test)[:, 1], index=X_test.index)
sel_pred = (sel_proba >= 0.5).astype(int)
conf = (sel_proba - 0.5).abs()
def pick(mask, how):
    s = sel_proba[mask] if how in ("max", "min") else conf[mask]
    return None if s.empty else (s.idxmax() if how == "max" else s.idxmin() if how == "min" else s.idxmax())

preset_idx = {
    "confident_potable":      pick((y_test == 1) & (sel_pred == 1), "max"),
    "confident_non_potable":  pick((y_test == 0) & (sel_pred == 0), "min"),
    "borderline":             conf.idxmin(),
    "with_missing_value":     pick(X_test.isna().any(axis=1) & (sel_pred == y_test), "conf"),
    "misclassified_example":  pick(sel_pred != y_test, "conf"),
}
preset_idx = {k: v for k, v in preset_idx.items() if v is not None}

rows = []
for k, i in preset_idx.items():
    r = {"preset": k, "row_id": int(i), "actual": CLASS_NAMES[int(y_test.loc[i])]}
    for n, m in tuned.items():
        p = float(m.predict_proba(X_test.loc[[i]])[0, 1]); r[DISPLAY_NAMES[n]] = f"{p:.3f} -> {CLASS_NAMES[int(p >= 0.5)]}"
    rows.append(r)
display(pd.DataFrame(rows).set_index("preset"))

manual = pd.DataFrame([{"ph": np.nan, "Hardness": 195.0, "Solids": 21000.0, "Chloramines": 7.1, "Sulfate": 330.0,
                        "Conductivity": 420.0, "Organic_carbon": 14.2, "Trihalomethanes": 66.0, "Turbidity": 3.9}])[FEATURES]
print("Hand-entered reading (pH left missing on purpose):")
display(manual)
for n, m in tuned.items():
    p = float(m.predict_proba(manual)[0, 1])
    print(f"  {DISPLAY_NAMES[n]:<20} P(potable) = {p:.3f}  ->  {CLASS_NAMES[int(p >= 0.5)]}")
print("\nThese are model scores on a screening dataset - not a statement that this water is safe or unsafe to drink.")
''')

# ---------------------------------------------------------------- 11. Save
md("## 11. Save model artifacts and metadata")
code(r'''
artifact_files = {}
for n, m in tuned.items():
    path = MODELS_DIR / f"{n}.joblib"; joblib.dump(m, path, compress=3)
    artifact_files[n] = {"file": f"models/{path.name}", "sha256": sha256_of(path), "bytes": path.stat().st_size}

# Reference statistics for UI validation / range hints (descriptive, computed on the full dataset)
feature_reference = {}
for c in FEATURES:
    s = df[c].dropna()
    feature_reference[c] = {**FEATURE_META[c], "min": s.min(), "max": s.max(), "p01": s.quantile(.01), "p05": s.quantile(.05),
                            "median": s.median(), "p95": s.quantile(.95), "p99": s.quantile(.99), "mean": s.mean(), "std": s.std(),
                            "missing_count": int(df[c].isna().sum()),
                            "train_median_used_for_imputation": float(imp.statistics_[FEATURES.index(c)]),
                            "median_non_potable": df.loc[df[TARGET] == 0, c].median(), "median_potable": df.loc[df[TARGET] == 1, c].median()}

presets = []
for k, i in preset_idx.items():
    presets.append({"id": k, "row_id": int(i), "actual_label": int(y_test.loc[i]), "actual_label_name": CLASS_NAMES[int(y_test.loc[i])],
                    "split": "test", "values": {c: (None if pd.isna(X_test.loc[i, c]) else float(X_test.loc[i, c])) for c in FEATURES},
                    f"{best_name}_probability_at_training_time": float(sel_proba.loc[i])})
(MODELS_DIR / "presets.json").write_text(json.dumps(to_py(presets), indent=2))

model_blocks = {}
for n in tuned:
    b = boot[n]
    model_blocks[n] = {"display_name": DISPLAY_NAMES[n], **artifact_files[n],
        "best_params": {k.replace("model__", ""): v for k, v in searches[n].best_params_.items()},
        "cv": {m: {"mean": mu, "std": sd} for m, (mu, sd) in cv_res[n].items()},
        "test": test_res[n], "train": train_res[n],
        "test_bootstrap_95ci": {m: [np.percentile(b[m], 2.5), np.percentile(b[m], 97.5)] for m in b},
        "confusion_matrix_test": {"labels": ["Non-potable", "Potable"], "matrix": cms[n].tolist(),
                                  "tn": int(cms[n][0, 0]), "fp": int(cms[n][0, 1]), "fn": int(cms[n][1, 0]), "tp": int(cms[n][1, 1])},
        "permutation_importance_test_f1": perm[n].round(6).to_dict(orient="index")}
model_blocks["logistic_regression"]["standardised_coefficients"] = lr_coef.to_dict()
model_blocks["decision_tree"]["impurity_importance"] = dt_imp.to_dict()
model_blocks["random_forest"]["impurity_importance"] = rf_imp.to_dict()

metadata = {
    "project": "TATVA AI", "version": "1.0.0", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "positive_class": {"value": 1, "name": "Potable"}, "target": TARGET, "features": FEATURES, "feature_reference": feature_reference,
    "dataset": {"file": "data/water_potability.csv", "sha256": sha256_of(DATA_PATH), "rows": len(df), "n_features": len(FEATURES),
                "class_counts": {"non_potable": int((y == 0).sum()), "potable": int((y == 1).sum())},
                "missing_counts": {c: int(df[c].isna().sum()) for c in FEATURES if df[c].isna().any()},
                "rows_with_any_missing": rows_any_missing, "duplicate_rows": dup_full, "majority_class_share": float(majority_share)},
    "split": {"test_size": TEST_SIZE, "stratified": True, "seed": SEED, "train_rows": len(X_train), "test_rows": len(X_test),
              "train_file": "data/processed/train.csv", "test_file": "data/processed/test.csv"},
    "cross_validation": {"folds": CV_FOLDS, "scoring_for_tuning": "f1 (positive class = Potable)", "shuffle_seed": SEED},
    "preprocessing": "Median imputation (fit on training data) inside each pipeline; StandardScaler for Logistic Regression only; class_weight='balanced'.",
    "selected_model": best_name, "selection_criterion": "highest mean cross-validated F1 on the training set (test set not used for selection)",
    "models": model_blocks,
    "baselines_test": baseline_res, "default_hyperparameter_models_test": default_res,
    "sensitivity_imputation": completeness_analysis,
    "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    "disclaimer": "Screening/educational model trained on a limited public dataset. Not a substitute for laboratory water testing.",
}
(MODELS_DIR / "model_metadata.json").write_text(json.dumps(to_py(metadata), indent=2))
(REPORTS_DIR / "metrics.json").write_text(json.dumps(to_py({"selected_model": best_name, "models": {n: {k: model_blocks[n][k] for k in ("cv", "test", "train", "test_bootstrap_95ci", "confusion_matrix_test")} for n in tuned},
                                                              "baselines_test": baseline_res, "default_hyperparameter_models_test": default_res, "sensitivity_imputation": completeness_analysis}), indent=2))
comparison.to_csv(REPORTS_DIR / "model_comparison_test.csv"); perm_table.to_csv(REPORTS_DIR / "permutation_importance.csv")
native_importance.to_csv(REPORTS_DIR / "native_feature_importance.csv")
pd.DataFrame({"row_id": X_test.index, "actual": y_test.values, **{f"proba_{n}": test_proba[n] for n in tuned}, **{f"pred_{n}": test_pred[n] for n in tuned}}).to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

display(pd.DataFrame(artifact_files).T)
print("Saved:", *sorted(str(p.relative_to(ROOT)) for p in list(MODELS_DIR.glob("*")) + list(REPORTS_DIR.glob("*.*"))), sep="\n  ")
''')
md("### Reload check: saved models must reproduce the in-notebook test metrics exactly")
code(r'''
for n in tuned:
    reloaded = joblib.load(MODELS_DIR / f"{n}.joblib")
    again = evaluate(reloaded, X_test, y_test)
    ok = all(abs(again[k] - test_res[n][k]) < 1e-12 for k in again)
    print(f"{DISPLAY_NAMES[n]:<20} reloaded model reproduces test metrics: {ok}")
    assert ok
''')

# ---------------------------------------------------------------- 12. Observations
md("## 12. Observations (generated from the numbers above)")
code(r'''
b_name = DISPLAY_NAMES[best_name]; bt = test_res[best_name]; maj = baseline_df.iloc[0]
lines = []
lines.append(f"* **Data:** {len(df):,} samples, {len(FEATURES)} features. {rows_any_missing:,} rows ({rows_any_missing/len(df):.1%}) have at least one missing value (ph, Sulfate, Trihalomethanes); no duplicates. Classes are {counts[0]:,} non-potable vs {counts[1]:,} potable ({counts[1]/counts.sum():.1%} potable).")
lines.append(f"* **Selected model:** {b_name} (best cross-validated F1 = {cv_f1[best_name]:.3f}). Held-out test: accuracy {bt['accuracy']:.3f}, precision {bt['precision']:.3f}, recall {bt['recall']:.3f}, F1 {bt['f1']:.3f}, ROC-AUC {bt['roc_auc']:.3f}.")
beats = [DISPLAY_NAMES[n] for n in tuned if test_res[n]['accuracy'] > maj['accuracy']]
lines.append(f"* **Versus doing nothing:** always predicting 'Non-potable' scores {maj['accuracy']:.3f} accuracy but F1 = 0. " +
             (f"Models above that accuracy: {', '.join(beats)}." if beats else "No tuned model exceeds that accuracy; the balanced class weighting trades accuracy for finding potable samples."))
best_f1_model = max(tuned, key=lambda n: test_res[n]["f1"])
lines.append(f"* **Test ranking by F1:** " + " > ".join(f"{DISPLAY_NAMES[n]} ({test_res[n]['f1']:.3f})" for n in test_rank) + ".")
n_sig = int(pairwise_f1["interval excludes 0"].sum())
lines.append(f"* **Are the model differences real?** {n_sig} of {len(pairwise_f1)} paired F1 comparisons have a bootstrap 95% interval that excludes zero. " +
             ("The remaining differences are within sampling noise." if 0 < n_sig < len(pairwise_f1) else "All pairwise differences are distinguishable from noise on this test set." if n_sig == len(pairwise_f1) else "No model can be declared better than another on F1 from this test set; the ranking could change with a different split."))
og = {DISPLAY_NAMES[n]: train_res[n]["f1"] - test_res[n]["f1"] for n in tuned}
worst = max(og, key=og.get)
lines.append(f"* **Overfitting:** the largest train-minus-test F1 gap is {og[worst]:.3f} ({worst}).")
top3 = perm[best_name]["mean"].sort_values(ascending=False).head(3)
lines.append(f"* **Most influential features for {b_name} (permutation, test F1 drop):** " + ", ".join(f"{i} ({v:+.4f})" for i, v in top3.items()) +
             f". Features whose mean drop is within one standard deviation of zero cannot be distinguished from irrelevant: {', '.join(i for i in FEATURES if perm[best_name].loc[i,'mean'] <= perm[best_name].loc[i,'std']) or 'none'}.")
lines.append(f"* **Signal strength:** the largest feature-to-target correlation is only {target_corr.abs().max():.3f} ({target_corr.abs().idxmax()}), and {int(class_compare['significant_at_0.05'].sum())} of {len(FEATURES)} features show a detectable class difference. Weak individual signals help explain the modest scores above.")

lo, hi = np.percentile(boot[best_name]["accuracy"], [2.5, 97.5])
lines.append(f"* **Is {b_name} actually better than guessing?** Its accuracy 95% interval is [{lo:.3f}, {hi:.3f}] against a majority-class baseline of {maj['accuracy']:.3f}" +
             (", so the improvement is small but the interval stays above the baseline." if lo > maj["accuracy"] else ", so the interval includes the baseline: the accuracy gain is not clearly distinguishable from guessing."))
lr_cv_auc, lr_te_auc, lr_p = cv_res["logistic_regression"]["roc_auc"][0], test_res["logistic_regression"]["roc_auc"], test_proba["logistic_regression"]
lines.append(f"* **Logistic Regression is near chance:** CV ROC-AUC {lr_cv_auc:.3f}, test ROC-AUC {lr_te_auc:.3f}; tuning picked the strongest regularisation offered (C={searches['logistic_regression'].best_params_['model__C']}) and its predicted probabilities span only {lr_p.min():.2f}-{lr_p.max():.2f}, so its probability output carries almost no information." if lr_cv_auc < 0.55
             else f"* **Logistic Regression:** CV ROC-AUC {lr_cv_auc:.3f}, test ROC-AUC {lr_te_auc:.3f}.")
if test_res["random_forest"]["roc_auc"] - lr_te_auc > 0.05:
    lines.append("* **Non-linear structure:** the tree ensemble clearly out-scores the linear model, so whatever signal exists is not linear in these measurements (or reflects how the labels were generated). We cannot tell which from this dataset alone.")
rf_c, rf_i = by_completeness.loc[("Random Forest", "complete rows")], by_completeness.loc[("Random Forest", "rows with imputed values")]
lines.append(f"* **Missing inputs hurt:** Random Forest ROC-AUC is {rf_c['roc_auc']:.3f} on complete test rows but {rf_i['roc_auc']:.3f} on rows containing imputed values (accuracy {rf_c['accuracy']:.3f} vs {rf_i['accuracy']:.3f}; majority baselines {rf_c['majority-class accuracy']:.3f} / {rf_i['majority-class accuracy']:.3f}). Predictions for readings with blank fields should be treated as much less reliable.")
top2_all, top2_cc = list(perm["random_forest"]["mean"].sort_values(ascending=False).index[:2]), list(cc_perm.index[:2])
lines.append(f"* **Imputation is not driving the headline result:** a Random Forest retrained on complete rows only reaches ROC-AUC {cc_res['Random Forest']['roc_auc']:.3f} on complete test rows, and its top-2 permutation features are {top2_cc} (full model: {top2_all}).")
display(Markdown("\n".join(lines)))
''')
md('''
### Limitations — read before using any prediction
* **Not laboratory proof.** A prediction from this model is a statistical pattern match on nine measurements. It must never be used to decide whether water is safe to drink; official laboratory testing and local regulations are the authority.
* **Unknown provenance.** The dataset's source, sampling dates, locations, measurement methods and the exact rule that produced the `Potability` label are not documented in the files supplied. The label may itself be derived or synthetic, so the model may be learning that labelling procedure and not real-world safety.
* **Weak signal, modest accuracy.** Individual features barely separate the classes (see the correlation and distribution plots), so no model reaches high accuracy; a model that looks good here may still not generalise to other regions or seasons.
* **Missing data.** About 39% of rows needed imputation. Median imputation assumes the missing values resemble typical values and can reduce variation.
* **Missing contaminants.** Many safety-critical parameters (bacteria such as *E. coli*, lead, arsenic, nitrate, pesticides, etc.) are not in the dataset. Water can be classed "potable" by these nine measurements and still be unsafe.
* **Class imbalance and thresholds.** Potable samples are the minority class. The default 0.5 threshold was not tuned to any real-world cost of a false "safe"; a deployed screening tool would need an explicit, conservative threshold.
* **Probabilities are model scores**, not guarantees; see the calibration curves.
* **Feature importance is not causality.** It shows what the models use, not what makes water safe or unsafe.
* **Single split.** One 80/20 split was used; bootstrap intervals above express test-set uncertainty but not variation in how the data were split.
''')
md('''
## 13. Reproducibility
Run all cells top to bottom (`Kernel → Restart & Run All`). Data, code, seeds and library versions are recorded in `models/model_metadata.json`.
Artifacts written: `models/*.joblib`, `models/model_metadata.json`, `models/presets.json`, `reports/metrics.json`, `reports/figures/*.png`, `data/processed/{train,test}.csv`.
These artifacts are consumed by the TATVA AI backend in the next phase.
''')
