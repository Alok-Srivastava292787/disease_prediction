import seaborn as sns
import pandas as pd
from setup import RISK_CMAP
from Clinical_Feature_Layer import add_clinical_features    
from matplotlib import pyplot as plt

def plot_age_glucose_risk_matrix(df_fe):

    matrix = (
		df_fe.groupby(["age_band", "glucose_band"], observed=True)["disease_flag"]
		.agg(rate="mean", n="size")
		.reset_index()
	)
	
    rate_pivot = matrix.pivot(index="age_band", columns="glucose_band", values="rate")
    n_pivot = matrix.pivot(index="age_band", columns="glucose_band", values="n")
    annot = rate_pivot.copy().astype(object)
	
    for i in rate_pivot.index:
    	for j in rate_pivot.columns:
    		if pd.isna(rate_pivot.loc[i, j]):
    			annot.loc[i, j] = ""
            else:
    			annot.loc[i, j] = f"{rate_pivot.loc[i, j]:.0%}\nn={int(n_pivot.loc[i, j])}"
	
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.heatmap(
		rate_pivot,
		annot=annot,
		fmt="",
		cmap=RISK_CMAP,
		vmin=0,
		vmax=1,
		linewidths=1,
		linecolor="white",
		cbar_kws={"label": "Disease rate"},
		ax=ax,
	)
    ax.set_xlabel("Glucose band")
    ax.set_ylabel("Age band")
    ax.set_title("Observed disease rate across age and glucose bands", loc="left", pad=12)
    plt.tight_layout()
    plt.show()
