import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from Disease_prediction_visualization.setup import PALETTE, clean_axis


def plot_biomarker_distributions(df_fe):
	biomarkers = [
		"age",
		"glucose_mg_dl",
		"cholesterol_mg_dl",
		"systolic_bp",
		"bmi",
		"heart_rate",
	]
	fig, axes = plt.subplots(2, 3, figsize=(14, 7))
	axes = axes.ravel()
	
	for ax, feature in zip(axes, biomarkers):
		sns.histplot(
			data=df_fe,
			x=feature,
			hue="disease",
			hue_order=["No", "Yes"],
			palette=PALETTE,
			bins=24,
			stat="density",
			common_norm=False,
			element="step",
			fill=True,
			alpha=0.18,
			linewidth=1.2,
			ax=ax,
		)
	
		for label, color in PALETTE.items():
			median = df_fe.loc[df_fe["disease"] == label, feature].median()
			ax.axvline(median, color=color, linestyle="--", linewidth=1)
	
		clean_axis(ax, title=feature.replace("_", " "), xlabel="", ylabel="Density")
	
	plt.suptitle("Clinical measurement distributions by disease status", x=0.01, ha="left", y=1.02, fontweight="bold")
	plt.tight_layout()
	plt.show()
