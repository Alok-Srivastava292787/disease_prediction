import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from setup import CLINICAL, clean_axis, pct_axis

def plot_risk_ladder(df_fe, risk_profile):
    baseline_risk = df_fe["disease_flag"].mean()
    plot_risk = (
        risk_profile[risk_profile["n"] >= 25]
        .sort_values("risk_rate", ascending=True)
        .tail(18)
        .copy()
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    y = np.arange(len(plot_risk))
    colors = np.where(plot_risk["risk_rate"] >= baseline_risk, CLINICAL["yes"], CLINICAL["no"])
	
    ax.barh(y, plot_risk["risk_rate"], color=colors, alpha=0.88, height=0.62)
    ax.errorbar(
		plot_risk["risk_rate"],
		y,
		xerr=[
			plot_risk["risk_rate"] - plot_risk["ci_low"],
			plot_risk["ci_high"] - plot_risk["risk_rate"],
		],
		fmt="none",
		ecolor=CLINICAL["ink"],
		elinewidth=1,
		capsize=2,
		alpha=0.75,
	)
	
    ax.axvline(baseline_risk, color=CLINICAL["ink"], linestyle="--", linewidth=1.2)
    ax.text(
		baseline_risk + 0.01,
		len(plot_risk) - 0.25,
		f"baseline {baseline_risk:.0%}",
		color=CLINICAL["ink"],
		fontsize=9,
	)
	
    labels = [f"{r.label}  (n={r.n})" for r in plot_risk.itertuples()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    pct_axis(ax, "x")
    clean_axis(
		ax,
		title="Observed disease rate by risk stratum",
		xlabel="Disease rate",
		ylabel="",
	)
    ax.set_xlim(0, 1)
    plt.tight_layout()
    plt.show()
