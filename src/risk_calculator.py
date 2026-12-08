"""Model logic behind the Streamlit risk calculator (app.py), kept separate from the UI so it can be unit tested.

Two risk scales are offered:
- "pima": the final 8-feature logistic regression from notebooks/diabetes_risk_model.ipynb. Its risks reflect
  the Pima study population, where 35% of women had diabetes.
- "us": the 5-feature portable model from notebooks/external_validation_nhanes.ipynb, recalibrated on NHANES
  2005-2016 so that its risks reflect U.S. women with no diabetes diagnosis (about 4.5% undiagnosed diabetes).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from diabetes_model import FEATURES, load_data

PORTABLE = ["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"]
SEED = 42
FINAL_C = 0.1                                  # chosen by nested cross-validation in the main notebook
THRESHOLDS = {"pima": 0.20, "us": 0.03}        # screening thresholds from the two notebooks


def _pipeline() -> Pipeline:
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=FINAL_C, max_iter=5000))


@dataclass
class RiskModels:
    full: Pipeline            # 8 features, Pima risk scale
    portable: Pipeline        # 5 features, Pima scale before recalibration
    recal_intercept: float    # NHANES logistic recalibration of the portable model's log-odds
    recal_slope: float


def fit_models(root: Path) -> RiskModels:
    """Fit both models on the same Pima development set (80%) used in the notebooks."""
    X, y = load_data(root / "data" / "diabetes.csv")
    X_dev, _, y_dev, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    full = _pipeline().fit(X_dev, y_dev)
    portable = _pipeline().fit(X_dev[PORTABLE], y_dev)

    nh = pd.read_csv(root / "data" / "nhanes_ogtt_women.csv")
    p = portable.predict_proba(nh[PORTABLE])[:, 1]
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    recal = LogisticRegression(C=1e6).fit(logit, nh.Outcome)
    return RiskModels(full, portable, float(recal.intercept_[0]), float(recal.coef_[0, 0]))


def _row(values: dict, columns: list[str]) -> pd.DataFrame:
    """One-patient frame; None or a missing key means 'not measured' and is imputed like in training."""
    return pd.DataFrame([{c: (np.nan if values.get(c) is None else values[c]) for c in columns}], dtype=float)


def predict_risk(models: RiskModels, values: dict, scale: str = "pima") -> float:
    """Predicted probability of diabetes for one patient on the chosen risk scale."""
    if scale == "pima":
        return float(models.full.predict_proba(_row(values, FEATURES))[0, 1])
    if scale == "us":
        p = models.portable.predict_proba(_row(values, PORTABLE))[0, 1]
        z = models.recal_intercept + models.recal_slope * np.log(p / (1 - p))
        return float(1 / (1 + np.exp(-z)))
    raise ValueError(f"Unknown scale: {scale}")


def contributions(models: RiskModels, values: dict, scale: str = "pima") -> pd.Series:
    """How much each feature moves this patient's log-odds compared with an average patient.

    In a logistic regression on standardised inputs, coefficient x standardised value is exactly each
    feature's additive contribution to the log-odds. "Was missing" indicator columns are added to the
    feature they belong to. On the U.S. scale the contributions are multiplied by the recalibration slope.
    """
    pipe, cols = (models.full, FEATURES) if scale == "pima" else (models.portable, PORTABLE)
    z = pipe[:-1].transform(_row(values, cols))[0]
    coef = pipe[-1].coef_[0]
    names = pipe[:-1].get_feature_names_out()
    out = pd.Series(0.0, index=cols)
    for name, value in zip(names, coef * z):
        out[name.removeprefix("missingindicator_")] += value
    if scale == "us":
        out *= models.recal_slope
    return out
