# Diabetes Risk Model: Nested Cross-Validation, Calibration and Clinical Utility

Can routine clinical measurements flag people at risk of type 2 diabetes well enough to be useful for **screening**?

I first built this as a simple notebook: drop rows, fit a classifier, report accuracy. Looking back, that approach had real problems. It treated impossible zeros as real values, judged models on one lucky split, and reported 74% accuracy while missing half of the diabetic patients. I rebuilt the project from scratch as a clinical prediction model with proper validation, statistical testing, calibration and decision analysis.

**Data:** Pima Indians Diabetes Database (NIDDK). 768 women aged 21 or older, 8 clinical features, and 268 diabetes cases (35%).

---

## Headline results

- **A tuned logistic regression reaches a held-out test AUC of 0.815 (95% CI 0.742–0.876).** It is chosen by nested cross-validation (25 outer folds) over random forest, gradient boosting, SVM and a spline model.
- **No complex model significantly beats logistic regression.** Under the Nadeau–Bengio corrected t-test, a spline model that allows non-linear effects gains +0.014 AUC (p = 0.19). Random forest, SVM and gradient boosting all score slightly lower.
- **Glucose alone gets most of the way.** Its AUC is 0.798, and the full model is significantly better (p = 0.029).
- **The default 0.5 threshold is the wrong choice for screening.** At 0.5 the model misses **25 of 54** diabetic patients in the test set. A threshold of 0.20, chosen on development data for at least 90% sensitivity, catches **89%** and misses only 6.
- **The model adds clinical value.** In decision-curve analysis its net benefit beats both "test everyone" and "test no one" across the clinically reasonable threshold range.
- **Glucose dominates.** Each 1 SD (about 30 mg/dL) rise in glucose multiplies the odds by **3.35** (2.56–4.38). BMI (2.03), pregnancies (1.47) and family history (1.27) also matter. Age is not significant once these are accounted for.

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
| **Engineering** | One notebook | Reusable module, unit tests, a requirements file, fixed random seeds |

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

## Project structure

```
├── data/diabetes.csv                  # Pima Indians Diabetes Database
├── src/diabetes_model.py              # data loading, model pipelines, statistics helpers
├── tests/test_diabetes_model.py       # unit tests (leakage, missing values, metrics, t-test)
├── notebooks/diabetes_risk_model.ipynb# full analysis with narrative and outputs
├── images/                            # figures used in this README
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
pytest                                   # 10 tests
jupyter notebook notebooks/diabetes_risk_model.ipynb
```

The full notebook (nested CV, bootstraps and SHAP) runs in a few minutes on a laptop. All random seeds are fixed.

## Limitations

- **Narrow population.** All participants are Pima women aged 21 or older, so the results may not transfer to men, other ethnic groups or younger patients without external validation.
- **No timing information.** It is unclear whether measurements came before diagnosis, so this is a diagnostic model rather than a forecast of future diabetes.
- **Small test set** (154 patients), which is why every test metric is reported with a confidence interval.
- **Heavy missingness** in insulin (49%) and skin thickness (30%).

## Data and references

- Smith, J. W. et al. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus.* Proc. Symposium on Computer Applications in Medical Care. Data originally from the National Institute of Diabetes and Digestive and Kidney Diseases.
- Nadeau, C. & Bengio, Y. (2003). *Inference for the generalization error.* Machine Learning, 52.
- Vickers, A. J. & Elkin, E. B. (2006). *Decision curve analysis.* Medical Decision Making, 26(6).
- Diabetes Canada Clinical Practice Guidelines Expert Committee, Punthakee, Z. et al. (2018). *Definition, classification and diagnosis of diabetes.* Canadian Journal of Diabetes, 42.
