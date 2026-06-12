import matplotlib.pyplot as plt
import seaborn as sns
from setup import CLINICAL, PALETTE, clean_axis

def plot_patient_field_map(df_fe):
	fig, ax = plt.subplots(figsize=(10, 6))
	sns.scatterplot(
		data=df_fe,
		x="age",
		y="glucose_mg_dl",
		hue="disease",
		hue_order=["No", "Yes"],
		size="bmi",
		sizes=(22, 145),
		alpha=0.58,
		edgecolor="white",
		linewidth=0.4,
		palette=PALETTE,
		ax=ax,
	)
	
	ax.axhline(100, color=CLINICAL["amber"], linestyle="--", linewidth=1, alpha=0.75)
	ax.axhline(126, color=CLINICAL["yes"], linestyle="--", linewidth=1, alpha=0.75)
	ax.text(df_fe["age"].min(), 101.5, "glucose 100", color=CLINICAL["amber"], fontsize=9)
	ax.text(df_fe["age"].min(), 127.5, "glucose 126", color=CLINICAL["yes"], fontsize=9)
	
	clean_axis(
		ax,
		title="Patient field map: age vs glucose, sized by BMI",
		xlabel="Age",
		ylabel="Glucose mg/dL",
	)
	ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
	plt.tight_layout()
	plt.show()
