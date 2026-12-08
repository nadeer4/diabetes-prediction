import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diabetes_model import (FEATURES, ZERO_MEANS_MISSING, bootstrap_ci, corrected_ttest, load_data,  # noqa: E402
                            make_models, net_benefit, threshold_table)

DATA = ROOT / "data" / "diabetes.csv"


@pytest.fixture(scope="module")
def data():
    return load_data(DATA)


def test_data_shape_and_balance(data):
    X, y = data
    assert X.shape == (768, 8)
    assert list(X.columns) == FEATURES
    assert y.value_counts().to_dict() == {0: 500, 1: 268}


def test_impossible_zeros_become_missing(data):
    X, _ = data
    assert (X[ZERO_MEANS_MISSING] == 0).sum().sum() == 0
    assert X["Insulin"].isna().sum() == 374
    assert (X["Pregnancies"] == 0).sum() > 0   # zero pregnancies is real and must be kept


@pytest.mark.parametrize("name", list(make_models().keys()))
def test_every_model_fits_with_missing_values_and_returns_probabilities(data, name):
    X, y = data
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    model, _ = make_models()[name]
    p = model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    assert p.shape == (len(X_te),)
    assert np.all((p >= 0) & (p <= 1))


def test_imputer_is_fitted_on_training_data_only(data):
    """The imputation medians must come from the rows the model is trained on, not the whole dataset."""
    X, y = data
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    model, _ = make_models()["Logistic regression"]
    model.fit(X_tr, y_tr)
    medians = model.named_steps["simpleimputer"].statistics_[:len(FEATURES)]
    assert np.allclose(medians, X_tr.median().values)


def test_perfect_and_useless_scores():
    y = np.array([0, 0, 1, 1] * 25)
    assert bootstrap_ci(y, y.astype(float), n_boot=200)[0] == 1.0
    tt = threshold_table(y, y.astype(float), [0.5])
    assert tt.loc[0, "sensitivity"] == 1.0 and tt.loc[0, "specificity"] == 1.0
    # Treat-all net benefit equals prevalence minus (1 - prevalence) * odds(threshold)
    nb = net_benefit(y, np.ones(len(y)), [0.2])[0]
    assert nb == pytest.approx(0.5 - 0.5 * 0.2 / 0.8)


def test_corrected_ttest_is_more_conservative_than_naive():
    rng = np.random.default_rng(0)
    a = 0.80 + rng.normal(0, 0.02, 25)
    b = a - 0.01 + rng.normal(0, 0.01, 25)
    _, p_corrected = corrected_ttest(a, b, n_train=480, n_test=120)
    d = a - b
    from scipy import stats
    p_naive = 2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), df=len(d) - 1)
    assert p_corrected > p_naive
