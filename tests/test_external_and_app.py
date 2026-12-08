import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from risk_calculator import PORTABLE, contributions, fit_models, predict_risk  # noqa: E402

PATIENT = {"Pregnancies": 2, "Glucose": 150, "BloodPressure": 72, "SkinThickness": None, "Insulin": None,
           "BMI": 33, "DiabetesPedigreeFunction": 0.47, "Age": 40}


@pytest.fixture(scope="module")
def cohort():
    return pd.read_csv(ROOT / "data" / "nhanes_ogtt_women.csv")


@pytest.fixture(scope="module")
def models():
    return fit_models(ROOT)


def test_nhanes_cohort_matches_inclusion_rules(cohort):
    assert len(cohort) == 5294
    assert cohort.Age.min() >= 21
    assert cohort.Glucose.notna().all()                  # everyone completed the OGTT
    assert cohort.SEQN.is_unique                          # one row per participant
    assert set(cohort.Outcome.unique()) <= {0, 1}
    assert (cohort.weight > 0).all()


def test_primary_outcome_does_not_use_model_inputs(cohort):
    # The primary outcome is defined only by HbA1c and fasting glucose, never by the 2-hour glucose input
    expected = ((cohort.HbA1c >= 6.5) | (cohort.FastingGlucose >= 126)).astype(int)
    assert (cohort.Outcome == expected).all()
    # The ADA outcome adds the 2-hour criterion, so it can only add cases
    assert (cohort.Outcome_ADA >= cohort.Outcome).all()


def test_predictions_are_probabilities_and_monotone_in_glucose(models):
    for scale in ["pima", "us"]:
        risks = [predict_risk(models, {**PATIENT, "Glucose": g}, scale) for g in (90, 140, 200)]
        assert all(0 < r < 1 for r in risks)
        assert risks == sorted(risks)


def test_us_scale_is_lower_than_pima_scale(models):
    # NHANES prevalence is about 4.5% vs 35% in Pima, so recalibrated risks must be much lower
    assert predict_risk(models, PATIENT, "us") < predict_risk(models, PATIENT, "pima") / 3


def test_contributions_add_up_to_the_prediction(models):
    pipe = models.full
    c = contributions(models, PATIENT, "pima")
    logit = pipe[-1].intercept_[0] + c.sum()
    assert np.isclose(1 / (1 + np.exp(-logit)), predict_risk(models, PATIENT, "pima"))
    assert list(contributions(models, PATIENT, "us").index) == PORTABLE


def test_unmeasured_values_are_handled(models):
    risk = predict_risk(models, {"Glucose": 120, "BMI": 30, "Age": 35}, "pima")   # most inputs missing
    assert 0 < risk < 1
