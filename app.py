"""Interactive diabetes risk calculator.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from risk_calculator import THRESHOLDS, contributions, fit_models, predict_risk  # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#9a9893"
LABELS = {"Pregnancies": "Pregnancies", "Glucose": "2-hour glucose", "BloodPressure": "Diastolic BP",
          "SkinThickness": "Skin-fold thickness", "Insulin": "2-hour insulin", "BMI": "BMI",
          "DiabetesPedigreeFunction": "Family history score", "Age": "Age"}
SCALES = {
    "U.S. women without a diagnosis (recalibrated on NHANES)": "us",
    "Pima study population (35% had diabetes)": "pima",
}

st.set_page_config(page_title="Diabetes risk calculator", layout="wide")


@st.cache_resource
def models():
    return fit_models(ROOT)


def optional(label, lo, hi, default, step, help, measured=True, fmt=None):
    """A number input with a 'not measured' option; returns None when the value is unknown."""
    known = st.toggle(label, value=measured, key=f"has_{label}", help=help)
    if not known:
        st.caption("Not measured: the model fills in a typical value")
        return None
    return st.number_input(label, lo, hi, default, step, format=fmt, label_visibility="collapsed")


with st.sidebar:
    st.header("Patient")
    age = st.slider("Age (years)", 21, 85, 35)
    pregnancies = st.number_input("Number of pregnancies", 0, 17, 2)
    glucose = st.slider("2-hour glucose (mg/dL)", 40, 250, 120,
                        help="Plasma glucose 2 hours after a 75 g oral glucose tolerance test. "
                             "Under 140 is normal, 140-199 is impaired glucose tolerance, 200 or more indicates diabetes.")
    bmi = st.slider("BMI (kg/m²)", 15.0, 60.0, 30.0, 0.1)
    st.divider()
    st.caption("Optional measurements: switch on the ones you have")
    bp = optional("Diastolic blood pressure (mm Hg)", 30, 130, 72, 1, "Lower (second) number of a blood-pressure reading.")
    skin = optional("Triceps skin-fold (mm)", 5, 99, 29, 1, "Fat-fold thickness on the back of the upper arm.", measured=False)
    insulin = optional("2-hour insulin (µU/mL)", 10, 850, 125, 5, "Serum insulin 2 hours after the glucose drink.", measured=False)
    dpf = optional("Family history score", 0.05, 2.5, 0.37, 0.01,
                   "Diabetes pedigree function from the Pima study: higher means more relatives with diabetes, "
                   "weighted by how closely related they are. 0.37 is the median.", fmt="%.2f")

patient = {"Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp, "SkinThickness": skin,
           "Insulin": insulin, "BMI": bmi, "DiabetesPedigreeFunction": dpf, "Age": age}

st.title("Diabetes risk calculator")
st.write("A logistic-regression model trained on the Pima Indians Diabetes data and externally validated on "
         "5,294 women from the U.S. National Health and Nutrition Examination Survey (NHANES).")

scale_label = st.radio("Risk scale", list(SCALES), horizontal=True,
                       help="The model ranks patients well in both populations, but the baseline risk differs eightfold. "
                            "The U.S. scale uses the 5 features measured in NHANES and ignores skin-fold, insulin "
                            "and family history.")
scale = SCALES[scale_label]
m = models()
risk = predict_risk(m, patient, scale)
threshold = THRESHOLDS[scale]

left, right = st.columns([1, 1.4], gap="large")
with left:
    st.metric("Predicted risk of diabetes", f"{risk:.1%}")
    if risk >= threshold:
        st.error(f"**Above the {threshold:.0%} screening threshold.** In validation, this threshold caught about "
                 f"{'90% of undiagnosed cases in NHANES' if scale == 'us' else '89% of diabetic patients in the Pima test set'}. "
                 "A confirmatory test (HbA1c or fasting glucose) would be the next step.")
    else:
        st.success(f"**Below the {threshold:.0%} screening threshold.**")
    if glucose >= 200 and scale == "us":
        st.info("A 2-hour glucose of 200 mg/dL or more already meets the diagnostic threshold for diabetes on its own. "
                "The model's risk is for diabetes confirmed by HbA1c or fasting glucose, and it under-estimates risk "
                "for the highest-risk patients (see the external validation notebook).")

    fig, ax = plt.subplots(figsize=(5, 1.1))
    top = max(0.1 if scale == "us" else 1.0, risk * 1.15)
    ax.barh([0], [top], color="#eeede9", height=0.5)
    ax.barh([0], [risk], color=ORANGE if risk >= threshold else BLUE, height=0.5)
    ax.axvline(threshold, color="black", lw=1.5)
    ax.text(threshold, 0.42, f" screening threshold {threshold:.0%}", fontsize=8, va="bottom")
    ax.set(xlim=(0, top), yticks=[])
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    st.pyplot(fig, width="stretch")

with right:
    st.subheader("What drives this estimate")
    c = contributions(m, patient, scale)
    c.index = [LABELS[f] + (" (not measured)" if patient[f] is None else "") for f in c.index]
    c = c.reindex(c.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(c) + 0.8))
    ax.barh(c.index, c.values, color=[ORANGE if v > 0 else BLUE for v in c.values])
    ax.axvline(0, color="black", lw=1)
    lim = max(1.0, np.abs(c.values).max() * 1.15)
    ax.set(xlim=(-lim, lim), xlabel="Change in log-odds compared with an average patient")
    ax.text(lim, len(c) - 0.35, "raises risk →", ha="right", fontsize=8, color=ORANGE)
    ax.text(-lim, len(c) - 0.35, "← lowers risk", ha="left", fontsize=8, color=BLUE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    st.pyplot(fig, width="stretch")
    st.caption("Each bar is the feature's exact additive contribution in the logistic model. "
               "Measurements marked 'not measured' are filled in with the training median, plus a flag "
               "that the model learned from.")

with st.expander("About the model and its validation"):
    st.markdown("""
| | Pima scale | U.S. scale |
|---|---|---|
| Features | all 8 | pregnancies, glucose, blood pressure, BMI, age |
| Trained on | 614 Pima women | same, then recalibrated on 5,294 NHANES women |
| Discrimination (AUC) | 0.815 on the held-out Pima test set | 0.930 on NHANES (external) |
| Screening threshold | 20% → 89% sensitivity | 3% → 90% sensitivity |

Full analysis: `notebooks/diabetes_risk_model.ipynb` and `notebooks/external_validation_nhanes.ipynb`.

**This is a portfolio project, not a medical device.** It hasn't been validated for clinical use, and it shouldn't
be used to make decisions about anyone's health.
""")
