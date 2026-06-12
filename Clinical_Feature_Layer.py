import pandas as pd
import numpy as np

def add_clinical_features(data):
    out = data.copy()

    out["pulse_pressure"] = out["systolic_bp"] - out["diastolic_bp"]

    out["bp_stage"] = np.select(
        [
            (out["systolic_bp"] >= 140) | (out["diastolic_bp"] >= 90),
            (out["systolic_bp"] >= 130) | (out["diastolic_bp"] >= 80),
            (out["systolic_bp"] >= 120) & (out["diastolic_bp"] < 80),
        ],
        ["Stage 2", "Stage 1", "Elevated"],
        default="Normal",
    )

    out["bmi_band"] = pd.cut(
        out["bmi"],
        bins=[-np.inf, 18.5, 25, 30, np.inf],
        labels=["Underweight", "Healthy", "Overweight", "Obesity"],
        right=False,
    ).astype(str)

    out["glucose_band"] = np.select(
        [
            out["glucose_mg_dl"] < 70,
            out["glucose_mg_dl"] < 100,
            out["glucose_mg_dl"] < 126,
        ],
        ["Low", "Normal", "Prediabetes range"],
        default="Diabetes range",
    )

    out["age_band"] = pd.cut(
        out["age"],
        bins=[17, 35, 50, 65, np.inf],
        labels=["18-35", "36-50", "51-65", "66+"],
        right=True,
    ).astype(str)

    out["lifestyle_risk_index"] = (
        (out["smoking"] == "Yes").astype(int)
        + (out["alcohol_consumption"] == "Yes").astype(int)
        + (out["physical_activity"] == "Low").astype(int)
    )

    return out


df_fe = add_clinical_features(df)

engineered_cols = [
    "pulse_pressure",
    "bp_stage",
    "bmi_band",
    "glucose_band",
    "age_band",
    "lifestyle_risk_index",
]

print(df_fe[engineered_cols + ["disease"]].head())