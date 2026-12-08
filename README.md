# Diabetes Risk Model: Nested Cross-Validation, External Validation and a Risk Calculator

[![Open the risk calculator](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://diabetes-prediction-dak5xlxx6qywwaxnalfn8e.streamlit.app/)

Can routine clinical measurements flag people at risk of type 2 diabetes well enough to be useful for **screening**?

**Data:**
- **Development:** Pima Indians Diabetes Database (NIDDK). 768 women aged 21 or older, 8 clinical features, and 268 diabetes cases (35%).
- **External validation:** 5,294 U.S. women from NHANES 2005–2016 (CDC), 236 of them with undiagnosed diabetes (4.5%).

---

## Headline results

- **A tuned logistic regression reaches a held-out test AUC of 0.815 (95% CI 0.742–0.876).** It is chosen by nested cross-validation (25 outer folds) over random forest, gradient boosting, SVM and a spline model.
- **No complex model significantly beats logistic regression.** Under the Nadeau–Bengio corrected t-test, a spline model that allows non-linear effects gains +0.014 AUC (p = 0.19). Random forest, SVM and gradient boosting all score slightly lower.
- **Glucose alone gets most of the way.** Its AUC is 0.798, and the full model is significantly better (p = 0.029).
- **The default 0.5 threshold is the wrong choice for screening.** At 0.5 the model misses **25 of 54** diabetic patients in the test set. A threshold of 0.20, chosen on development data for at least 90% sensitivity, catches **89%** and misses only 6.
- **The model adds clinical value.** In decision-curve analysis its net benefit beats both "test everyone" and "test no one" across the clinically reasonable threshold range.
- **Glucose dominates.** Each 1 SD (about 30 mg/dL) rise in glucose multiplies the odds by **3.35** (2.56–4.38). BMI (2.03), pregnancies (1.47) and family history (1.27) also matter. Age is not significant once these are accounted for.
- **The model generalises to a new population.** On 5,294 NHANES women it ranks undiagnosed diabetes with **AUC 0.930 (0.910–0.948)** and beats glucose alone. Its raw risks are about 6× too high for a low-prevalence population. A two-parameter recalibration, fitted on 2005–2010 and tested on 2011–2016, corrects them: at a 3% threshold it finds **90% of undiagnosed cases** while flagging 17% of women.
- **It ships as an interactive calculator.** A Streamlit app returns a patient's risk on either scale, compares it with the screening threshold, and breaks it down feature by feature.

## What changed from my first version

| | First version | This version |
|---|---|---|
| **Impossible zeros** (glucose = 0, BMI = 0, ...) | Treated as real values or dropped | Recoded as missing, imputed **inside** each CV fold, and tested for informative missingness |
| **Validation** | One train/test split | Locked 20% test set + **nested** repeated CV (5×5 outer, 5-fold inner tuning) |
| **Model comparison** | Compare two accuracy numbers | Corrected resampled t-test (Nadeau & Bengio 2003) |
| **Metrics** | Accuracy | AUC, PR-AUC, Brier score, bootstrap 95% CIs, calibration |
| **Decision threshold** | 0.5 by default | Chosen for screening sensitivity on development data only |
| **Clinical usefulness** | Not assessed | Decision-curve net benefit (Vickers & Elkin 2006) |
| **Interpretation** | None | Odds ratios with CIs + SHAP, subgroup checks by age, learning curve |
| **External validity** | Not assessed | Validated on 5,294 NHANES women, with temporal recalibration |
| **Engineering** | One notebook | Reusable modules, 16 unit tests, a Streamlit app, fixed random seeds |

## The models

Every model is a scikit-learn `Pipeline`, so imputation and scaling are fitted only on training folds and nothing leaks from validation data.

| Model | Preprocessing | Tuned | CV AUC |
|---|---|---|---|
| Spline logistic regression | Iterative (MICE-style) imputation, B-splines on glucose, BMI and age | C | **0.850** |
| **Logistic regression (final)** | Median imputation + missing indicators, scaling | C | 0.836 ± 0.035 |
| Random forest | Median imputation | depth, leaf size | 0.835 |
| SVM (RBF kernel) | Median imputation, scaling, sigmoid calibration | C, γ | 0.832 |
| Gradient boosting | Native missing-value handling | learning rate, depth, iterations, L2 | 0.828 |
| Glucose only (baseline) | — | — | 0.798 |

I chose plain logistic regression as the final model. The spline model's gain was not statistically significant (p = 0.19). Logistic regression is also the easiest to interpret, the best calibrated (Brier 0.159), and the easiest to deploy as a risk score.

![Model comparison](images/model_comparison.png)

## Test-set performance

The test set was locked away at the start and used once.

| Threshold | Sensitivity | Specificity | PPV | Patients flagged | Cases missed |
|---|---|---|---|---|---|
| 0.50 (default) | 54% | 81% | 60% | 31% | 25 / 54 |
| **0.20 (screening)** | **89%** | 58% | 53% | 58% | **6 / 54** |

AUC 0.815 (0.742–0.876), PR-AUC 0.683 (0.552–0.797), Brier 0.170.

![Test performance](images/test_performance.png)

![Decision curve](images/decision_curve.png)

## What drives risk

![Odds ratios](images/odds_ratios.png)

SHAP values from a gradient-boosting model agree on the ranking (glucose, BMI, age, insulin). They also show that the age effect is non-linear: risk jumps from the 20s to the 30s and then plateaus. This explains why age loses significance in the linear model.

![SHAP summary](images/shap_summary.png)

## Robustness checks

- **Missingness is not informative.** Whether a value is missing does not predict diabetes (all p > 0.15), so imputation is reasonable.
- **Subgroups by age:** AUC is 0.87 (21–30), 0.78 (31–45) and 0.74 (46+). Discrimination is weaker in older women, but calibration holds and screening sensitivity stays at 86–94% in every group.
- **Learning curve:** CV AUC rises from 0.80 with 73 training patients to about 0.84 by roughly 370 and then flattens, with training and validation curves close together. More patients like these would help only a little; a real gain would need new information such as HbA1c or waist circumference.

## External validation on NHANES

A held-out test set from the same dataset can't show whether a model works elsewhere. To test that, I built a second cohort from **NHANES 2005–2016**, the CDC's nationally representative health survey. In those years a random fasting subsample took the same 2-hour oral glucose tolerance test as the Pima study. The cohort includes non-pregnant women aged 21+ with no diabetes diagnosis who completed the test. The outcome is **undiagnosed diabetes** by HbA1c ≥ 6.5% or fasting glucose ≥ 126 mg/dL, two tests the model never sees.

Three Pima features have no NHANES equivalent: skin-fold (not measured after 2006), 2-hour insulin (NHANES measured fasting insulin) and the Pima-specific pedigree score. I refit the final model on the other 5 features. On Pima data this costs almost nothing (CV AUC 0.838 vs 0.835, p = 0.58).

| | Result |
|---|---|
| Discrimination | AUC **0.930** (0.910–0.948); survey-weighted 0.940 |
| Compared with glucose alone | +0.010 AUC (95% CI +0.003 to +0.018) |
| Raw calibration | Predicts 31% average risk vs 4.9% observed (2011–2016) |
| After recalibration on 2005–2010 | Predicts 3.7% vs 4.9% observed; accurate in the low-risk range, under-predicts in the top eighth |
| Screening at 3% (2011–2016) | 90% sensitivity, 86% specificity, 17% flagged, 1 in 4 flagged has diabetes |

The AUC is **higher** than on Pima data, but that is case mix, not a better model. NHANES includes many young, healthy women who are easy to rank, so I compare it with glucose alone in the same population. The model's ranking transports, but its baseline risk does not. Recalibration fixes that without touching the coefficients, which is the standard first step when moving a clinical model to a new population (Steyerberg 2019).

![External validation](images/external_validation.png)

![External decision curve](images/external_decision_curve.png)

## Interactive risk calculator

**[Try it live in your browser](https://diabetes-prediction-dak5xlxx6qywwaxnalfn8e.streamlit.app/)**, or run it locally:

```bash
streamlit run app.py
```

The app takes a patient's measurements and returns:

- **Their risk on either scale:** the Pima study population, or U.S. women without a diagnosis (the NHANES-recalibrated model).
- **Whether they are above the screening threshold** validated for that scale.
- **A breakdown of what drives the estimate.** In a logistic model, each feature's contribution to the log-odds is exact, so the breakdown needs no approximation.

Optional measurements can be left out; the model imputes them as in training. The model logic lives in `src/risk_calculator.py`, and unit tests confirm that the contributions add up exactly to the prediction.

## Project structure

```
├── app.py                                   # Streamlit risk calculator
├── data/
│   ├── diabetes.csv                         # Pima Indians Diabetes Database
│   └── nhanes_ogtt_women.csv                # NHANES validation cohort (built by src/nhanes.py)
├── src/
│   ├── diabetes_model.py                    # data loading, model pipelines, statistics helpers
│   ├── nhanes.py                            # downloads NHANES and builds the validation cohort
│   └── risk_calculator.py                   # model logic behind the app
├── tests/                                   # 16 unit tests (leakage, cohort rules, app predictions)
├── notebooks/
│   ├── diabetes_risk_model.ipynb            # development, model comparison, thresholds, interpretation
│   └── external_validation_nhanes.ipynb     # external validation and recalibration
├── images/                                  # figures used in this README
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
pytest                                   # 16 tests
jupyter notebook notebooks/diabetes_risk_model.ipynb
streamlit run app.py

# optional: rebuild the NHANES cohort from the CDC's public files (~60 MB download)
python src/nhanes.py
```

The full notebook (nested CV, bootstraps and SHAP) runs in a few minutes on a laptop. All random seeds are fixed.

## Limitations

- **Narrow development population.** The model was trained only on Pima women aged 21+. The NHANES validation shows it transports to U.S. women after recalibration, but it remains untested in men and younger patients.
- **The external outcome is different.** NHANES measures undiagnosed diabetes at one point in time by HbA1c or fasting glucose. The bootstrap intervals also ignore the survey's clustered design, so they are slightly too narrow.
- **No timing information.** It is unclear whether measurements came before diagnosis, so this is a diagnostic model rather than a forecast of future diabetes.
- **Small test set** (154 patients), which is why every test metric is reported with a confidence interval.
- **Heavy missingness** in insulin (49%) and skin thickness (30%).

## Data and references

- Smith, J. W. et al. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus.* Proc. Symposium on Computer Applications in Medical Care. Data originally from the National Institute of Diabetes and Digestive and Kidney Diseases.
- Nadeau, C. & Bengio, Y. (2003). *Inference for the generalization error.* Machine Learning, 52.
- Vickers, A. J. & Elkin, E. B. (2006). *Decision curve analysis.* Medical Decision Making, 26(6).
- Steyerberg, E. W. (2019). *Clinical Prediction Models*, 2nd ed. Springer.
- Centers for Disease Control and Prevention. National Health and Nutrition Examination Survey, 2005–2016.
- Diabetes Canada Clinical Practice Guidelines Expert Committee, Punthakee, Z. et al. (2018). *Definition, classification and diagnosis of diabetes.* Canadian Journal of Diabetes, 42.
