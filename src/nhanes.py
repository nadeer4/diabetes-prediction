"""Download NHANES 2005-2016 and build an external-validation cohort that mirrors the Pima data.

NHANES (National Health and Nutrition Examination Survey, CDC) gave an oral glucose tolerance test (OGTT)
to a random fasting subsample of adults in six survey cycles. The Pima "Glucose" feature is also a 2-hour
OGTT glucose, so these cycles allow the model to be tested on a different, nationally representative
population.

Cohort: non-pregnant women aged 21+ with no previous diabetes diagnosis who completed the OGTT.
Outcome: undiagnosed diabetes, defined by HbA1c >= 6.5% or fasting glucose >= 126 mg/dL. Neither test is a
model input. A second outcome also counts a 2-hour glucose >= 200 mg/dL, which completes the ADA definition
but overlaps with the Glucose input.

Run as a script to (re)build data/nhanes_ogtt_women.csv:  python src/nhanes.py
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CYCLES = {"D": 2005, "E": 2007, "F": 2009, "G": 2011, "H": 2013, "I": 2015}
FILES = ["DEMO", "BMX", "BPX", "OGTT", "GLU", "GHB", "RHQ", "DIQ", "INS"]
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{suffix}.xpt"
REFUSED = [77, 99, 777, 999]   # NHANES codes for "refused" and "don't know"


def download(raw_dir: Path) -> None:
    """Fetch the public NHANES files (about 60 MB in total) into raw_dir, skipping files already there."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for suffix, year in CYCLES.items():
        for name in FILES:
            if name == "INS" and year < 2013:
                continue   # before 2013, fasting insulin is in the GLU file
            out = raw_dir / f"{name}_{suffix}.xpt"
            if not out.exists():
                urllib.request.urlretrieve(URL.format(year=year, name=name, suffix=suffix), out)


def _cycle(raw_dir: Path, suffix: str) -> pd.DataFrame:
    read = lambda name: pd.read_sas(raw_dir / f"{name}_{suffix}.xpt", format="xport").set_index("SEQN")
    df = read("DEMO")[["RIAGENDR", "RIDAGEYR", "RIDEXPRG"]]
    for name, cols in [("OGTT", ["LBXGLT", "WTSOG2YR"]), ("GLU", ["LBXGLU"]), ("GHB", ["LBXGH"]),
                       ("BMX", ["BMXBMI"]), ("DIQ", ["DIQ010"]), ("RHQ", ["RHQ131", "RHQ160"]),
                       ("BPX", ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"])]:
        df = df.join(read(name)[cols], how="left")
    df["cycle"] = f"{CYCLES[suffix]}-{CYCLES[suffix] + 1}"
    return df


def build_cohort(raw_dir: Path) -> pd.DataFrame:
    """One row per eligible woman, with the Pima-equivalent features and both outcome definitions."""
    df = pd.concat([_cycle(raw_dir, s) for s in CYCLES])
    eligible = ((df.RIAGENDR == 2) & (df.RIDAGEYR >= 21) & (df.RIDEXPRG != 1)
                & (df.DIQ010 != 1) & df.LBXGLT.notna() & df.WTSOG2YR.gt(0))
    df = df[eligible]

    pregnancies = df.RHQ160.where(~df.RHQ160.isin(REFUSED))
    pregnancies = pregnancies.where(df.RHQ131 != 2, 0)          # "never pregnant" -> 0
    diastolic = df[["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]].where(lambda d: d >= 20).mean(axis=1)   # 0 = no reading

    out = pd.DataFrame({
        "Pregnancies": pregnancies,
        "Glucose": df.LBXGLT,                 # 2-hour OGTT glucose, mg/dL (same test as the Pima feature)
        "BloodPressure": diastolic,           # mean diastolic reading, mm Hg
        "BMI": df.BMXBMI,
        "Age": df.RIDAGEYR,
        "HbA1c": df.LBXGH,
        "FastingGlucose": df.LBXGLU,
        "cycle": df.cycle,
        "weight": df.WTSOG2YR / len(CYCLES),  # OGTT subsample weight, pooled over six cycles
    })
    out["Outcome"] = ((out.HbA1c >= 6.5) | (out.FastingGlucose >= 126)).astype(int)
    out["Outcome_ADA"] = (out.Outcome.astype(bool) | (out.Glucose >= 200)).astype(int)
    # The outcome needs at least one of its two tests
    out = out[out.HbA1c.notna() | out.FastingGlucose.notna()]
    return out.reset_index()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "nhanes_raw"
    download(raw)
    cohort = build_cohort(raw)
    cohort.to_csv(root / "data" / "nhanes_ogtt_women.csv", index=False)
    print(f"{len(cohort)} women, {cohort.Outcome.mean():.1%} undiagnosed diabetes")
