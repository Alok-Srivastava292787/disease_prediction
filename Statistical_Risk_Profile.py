import pandas as pd
import numpy as np
from tabulate import tabulate

def wilson_interval(successes, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) / n) + z**2 / (4 * n**2)) / denom
    return max(0, center - margin), min(1, center + margin)

def categorical_risk_table(data, features, target="disease_flag"):
    baseline = data[target].mean()
    rows = []

    for feature in features:
        grouped = data.groupby(feature, observed=True)[target].agg(["mean", "sum", "count"])
        for level, row in grouped.iterrows():
            low, high = wilson_interval(row["sum"], row["count"])
            rows.append(
                {
                    "feature": feature,
                    "level": str(level),
                    "label": f"{feature}: {level}",
                    "risk_rate": row["mean"],
                    "ci_low": low,
                    "ci_high": high,
                    "events": int(row["sum"]),
                    "n": int(row["count"]),
                    "lift_vs_baseline": row["mean"] / baseline,
                }
            )

    return pd.DataFrame(rows).sort_values("risk_rate", ascending=False)

risk_features = [
    "gender",
    "smoking",
    "alcohol_consumption",
    "physical_activity",
    "family_history",
    "age_band",
    "glucose_band",
    "bp_stage",
    "bmi_band",
    "lifestyle_risk_index",
]

risk_profile = categorical_risk_table(df_fe, risk_features)
#print(tabulate(risk_profile.head(15), headers="keys", tablefmt="grid", floatfmt=".2%"))

print(   risk_profile[
        ["feature", "level", "n", "events", "risk_rate", "lift_vs_baseline", "ci_low", "ci_high"]
    ].head(15).style.format(
        {
            "risk_rate": "{:.1%}",
            "lift_vs_baseline": "{:.2f}x",
            "ci_low": "{:.1%}",
            "ci_high": "{:.1%}",
        }
    )
)