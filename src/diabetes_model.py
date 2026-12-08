"""Reusable data preparation, model pipelines and evaluation helpers for the diabetes risk model.

Every preprocessing step (imputation, scaling, splines) lives inside a scikit-learn Pipeline, so it is
re-fitted on the training folds only and nothing leaks from validation or test data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC

TARGET = "Outcome"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
# A value of 0 is physiologically impossible for these measurements: it marks a missing test result.
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
SPLINE_FEATURES = ["Glucose", "BMI", "Age"]   # allowed a curved (non-linear) effect in the spline model


def load_data(path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the Pima data and turn impossible zeros into NaN (missing)."""
    df = pd.read_csv(path)
    missing_cols = set(ZERO_MEANS_MISSING) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Columns not found: {sorted(missing_cols)}")
    df[ZERO_MEANS_MISSING] = df[ZERO_MEANS_MISSING].replace(0, np.nan)
    return df[FEATURES], df[TARGET]


def make_models(random_state: int = 0) -> dict[str, tuple[Pipeline, dict]]:
    """Candidate models as (pipeline, hyper-parameter grid). Grids are searched by inner cross-validation."""
    def imputer():
        # Median imputation plus a 0/1 "was missing" flag per column, so the model can learn from missingness
        return SimpleImputer(strategy="median", add_indicator=True)

    logistic = make_pipeline(imputer(), StandardScaler(), LogisticRegression(max_iter=5000))

    spline_cols = [FEATURES.index(c) for c in SPLINE_FEATURES]
    other_cols = [i for i in range(len(FEATURES)) if i not in spline_cols]
    spline_logistic = Pipeline([
        ("impute", IterativeImputer(max_iter=25, random_state=random_state)),   # MICE-style imputation
        ("features", ColumnTransformer([
            ("splines", SplineTransformer(n_knots=4, degree=3), spline_cols),
            ("linear", StandardScaler(), other_cols)])),
        ("model", LogisticRegression(max_iter=5000)),
    ])

    # SVMs output scores, not probabilities: Platt scaling on internal cross-validated scores converts them
    svm = make_pipeline(imputer(), StandardScaler(),
                        CalibratedClassifierCV(SVC(kernel="rbf", random_state=random_state), method="sigmoid", ensemble=False))
    forest = make_pipeline(imputer(), RandomForestClassifier(n_estimators=300, random_state=random_state))
    boosting = HistGradientBoostingClassifier(random_state=random_state)  # handles NaN natively

    return {
        "Logistic regression": (logistic, {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "Spline logistic (MICE)": (spline_logistic, {"model__C": [0.01, 0.1, 1, 10]}),
        "SVM (RBF kernel)": (svm, {"calibratedclassifiercv__estimator__C": [0.3, 1, 3],
                                       "calibratedclassifiercv__estimator__gamma": ["scale", 0.03]}),
        "Random forest": (forest, {"randomforestclassifier__max_depth": [4, 8, None],
                                   "randomforestclassifier__min_samples_leaf": [1, 5]}),
        "Gradient boosting": (boosting, {"learning_rate": [0.03, 0.1], "max_depth": [2, 3],
                                         "max_iter": [100, 300], "l2_regularization": [0, 1]}),
    }


def scores(y_true, p) -> dict[str, float]:
    """Discrimination (ROC-AUC, PR-AUC) and probability accuracy (Brier score)."""
    return {"roc_auc": roc_auc_score(y_true, p), "pr_auc": average_precision_score(y_true, p),
            "brier": brier_score_loss(y_true, p)}


def bootstrap_ci(y_true, p, metric=roc_auc_score, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile 95% bootstrap confidence interval of a metric."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() != y_true[idx].max():   # a resample needs both classes
            vals.append(metric(y_true[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return metric(y_true, p), lo, hi


def corrected_ttest(a, b, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test for two models scored on the same CV folds.

    Plain t-tests on CV folds are over-confident because the training sets overlap; the correction
    inflates the variance by (1/k + n_test/n_train). Returns (mean difference a - b, two-sided p-value).
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(var) if var > 0 else np.inf
    return d.mean(), 2 * stats.t.sf(abs(t), df=k - 1)


def net_benefit(y_true, p, thresholds) -> np.ndarray:
    """Decision-curve net benefit: true positives gained minus false positives weighted by the threshold odds."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    n = len(y_true)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y_true == 1))
        fp = np.sum(pred & (y_true == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def threshold_table(y_true, p, thresholds) -> pd.DataFrame:
    """Sensitivity, specificity, PPV and share flagged at each probability threshold."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    rows = []
    for t in thresholds:
        pred = p >= t
        tp, fn = np.sum(pred & (y_true == 1)), np.sum(~pred & (y_true == 1))
        tn, fp = np.sum(~pred & (y_true == 0)), np.sum(pred & (y_true == 0))
        rows.append({"threshold": t, "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                     "ppv": tp / (tp + fp) if tp + fp else np.nan, "flagged": pred.mean()})
    return pd.DataFrame(rows)
