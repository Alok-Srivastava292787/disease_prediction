#!/usr/bin/env python
"""
Heart Disease Risk Prediction¶
We will:

- audit the data
- profile clinically relevant risk patterns
- benchmark interpretable and high-performance models
- calibrate predicted risk
- explain model behavior
- test practical decision thresholds
"""
import warnings

#from audit import audit
warnings.filterwarnings("ignore")
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from IPython.display import display
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

try:
    import shap
except Exception:
    shap = None

SEED = 42
np.random.seed(SEED)

CLINICAL = {
    "ink": "#1F2933",
    "muted": "#667085",
    "grid": "#E6EAF0",
    "no": "#2F6F73",
    "yes": "#C4473D",
    "amber": "#D9902F",
    "blue": "#3A6EA5",
    "green": "#4C956C",
    "panel": "#F8FAFC",
}

PALETTE = {"No": CLINICAL["no"], "Yes": CLINICAL["yes"]}
RISK_CMAP = LinearSegmentedColormap.from_list(
    "clinical_risk",
    ["#EAF4F1", "#F4E9C7", "#E9B872", "#C4473D"],
)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": CLINICAL["grid"],
        "axes.labelcolor": CLINICAL["ink"],
        "xtick.color": CLINICAL["muted"],
        "ytick.color": CLINICAL["muted"],
        "grid.color": CLINICAL["grid"],
        "axes.titleweight": "bold",
        "axes.titlecolor": CLINICAL["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def clean_axis(ax, title=None, xlabel=None, ylabel=None) -> plt.Axes:
    if title:
        ax.set_title(title, loc="left", pad=12)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.6)
    ax.grid(False, axis="x")
    return ax


def pct_axis(ax, axis="x") -> plt.Axes:
    formatter = mtick.PercentFormatter(xmax=1.0, decimals=0)
    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.yaxis.set_major_formatter(formatter)
    return ax

# load and preprocess data
"""
Load Data
The target is disease. We convert it to disease_flag for modeling.
"""

def load_and_preprocess_data() -> pd.DataFrame:
    HOME = Path("c:\\gitrepo\\Disease_prediction_visualization")
    DATA_PATH = Path(HOME / "disease_prediction.csv")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df["disease"] = df["disease"].astype(str).str.strip()
    df["disease_flag"] = (df["disease"].str.lower() == "yes").astype(int)
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")
    print(df.head())
    return df.copy()

# Audit Data
"""
Data Audit
Before modeling, verify shape, missingness, duplicates, and class balance.
"""

def audit_data(df) -> pd.DataFrame:
    audit = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_rate": df.isna().mean(),
            "unique_values": df.nunique(dropna=False),
        }
    )
    class_balance = (
        df["disease"]
        .value_counts()
        .rename_axis("disease")
        .reset_index(name="rows")
    )
    class_balance["rate"] = class_balance["rows"] / len(df)
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    display(audit)
    display(class_balance)
    return df

"""
Clinical Feature Layer
Simple derived features make the model easier to inspect:

- pulse pressure
- BMI band
- glucose band
- blood-pressure stage
- age band
- lifestyle risk index
"""

def add_clinical_features(data) -> pd.DataFrame:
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


#df_fe = add_clinical_features(df)

def engineered_columns() -> list:
    engineered_cols = [
		"pulse_pressure",
		"bp_stage",
		"bmi_band",
		"glucose_band",
		"age_band",
		"lifestyle_risk_index",
	    ]    
    return engineered_cols

#display(df_fe[engineered_cols() + ["disease"]].head())

"""
Statistical Risk Profile
Observed disease rate is the first model. It exposes the dataset's risk geometry.
"""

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



def generate_risk_profile(df_fe):
    df_fe = df_fe.copy()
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
    risk_features = [f for f in risk_features if f in df_fe.columns]
    risk_prfle = categorical_risk_table(df_fe, risk_features)
    display(
		risk_prfle[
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
    return risk_prfle

#def build_risk_chart(risk_profile, df_fe, min_n,top_n,sort_order):
def build_risk_chart(risk_profile, df_fe):

    baseline_risk = df_fe["disease_flag"].mean()

    df = (
        risk_profile[risk_profile["n"] >= 25] # min_n
        .sort_values("risk_rate", ascending=True) #=(sort_order == "ascending"))
        .tail(58) #top_n)
        .copy()
    )

    # Color logic
    df["color"] = np.where(
        df["risk_rate"] >= baseline_risk,
        CLINICAL["yes"],
        CLINICAL["no"]
    )

    # Build Plotly figure
    fig = go.Figure()

    # Bars
    fig.add_trace(go.Bar(
        x=df["risk_rate"],
        y=df["label"],
        orientation='h',
        marker=dict(color=df["color"]),
        hovertemplate=(
            "<b>%{y}</b><br>" +
            "Risk: %{x:.1%}<br>" +
            "CI: [%{customdata[0]:.1%}, %{customdata[1]:.1%}]<br>" +
            "N: %{customdata[2]}<extra></extra>"
        ),
        customdata=np.stack([df["ci_low"], df["ci_high"], df["n"]], axis=-1)
    ))

    # Baseline line
    fig.add_vline(
        x=baseline_risk,
        line_dash="dash",
        line_color=CLINICAL["ink"]
    )

    fig.add_annotation(
        x=baseline_risk,
        y=1,
        yref="paper",
        text=f"Baseline {baseline_risk:.1%}",
        showarrow=False,
        font=dict(size=10, color=CLINICAL["ink"])
    )

    fig.update_layout(
        title="Observed Disease Rate by Risk Stratum",
        xaxis_title="Disease Rate",
        yaxis_title="",
        height=600,
        margin=dict(l=100, r=40, t=60, b=40),
    )

    fig.update_xaxes(range=[0, 1])

    return fig

def plot_risk_profile(risk_profile,df_fe):
	baseline_risk = df_fe["disease_flag"].mean()
	plot_risk = (
		risk_profile[risk_profile["n"] >= 25]
		.sort_values("risk_rate", ascending=True)
		.tail(18)
		.copy()
	    )

	fig, ax = plt.subplots(figsize=(8, 5))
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
#	return ax
	plt.tight_layout()
	plt.show()
	return ax.figure 
 

def plot_biomarker_distributions(df_fe):
	biomarkers = [
		"age",
		"glucose_mg_dl",
		"cholesterol_mg_dl",
		"systolic_bp",
		"bmi",
		"heart_rate",
	]
	
	fig, axes = plt.subplots(2, 3, figsize=(8, 5))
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
	return ax.figure
	
def plot_risk_matrix(df_fe):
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
	
	fig, ax = plt.subplots(figsize=(8, 5))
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
	return ax.figure

def plot_field_map(df_fe):
	fig, ax = plt.subplots(figsize=(8, 5))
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
	return ax.figure
# modeling dataset preparation
"""
Modeling Dataset
patient_id is an identifier, so it is excluded.

The model receives original predictors plus engineered clinical features.
"""
def prepare_modeling_data(df_fe) -> tuple:
	target = df_fe["disease_flag"]
	drop_cols = ["patient_id", "disease", "disease_flag"]
	X = df_fe.drop(columns=drop_cols)
	y = target.copy()
	numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
	categorical_features = [c for c in X.columns if c not in numeric_features]
	X_train, X_test, y_train, y_test = train_test_split(
		X,
		y,
		test_size=0.25,
		stratify=y,
		random_state=SEED,
	)
	print(f"Train rows: {len(X_train):,}")
	print(f"Test rows: {len(X_test):,}")
	print(f"Numeric features: {len(numeric_features)}")
	print(f"Categorical features: {len(categorical_features)}")
	return X_train, X_test, y_train, y_test, numeric_features, categorical_features


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def preprocessor(numeric_features, categorical_features):
    preprocessor_transformer = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_one_hot_encoder()),
                    ]
                ),
                categorical_features,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor_transformer


def make_pipeline(estimator,preprocessor_transformer):
    return Pipeline(
        steps=[
            ("preprocess", deepcopy(preprocessor_transformer)),
            ("model", estimator),
        ]
    )

# benchmarking and model evaluation
"""
Model Benchmark
We compare transparent baselines, tree ensembles, and boosting models.

Primary metric: ROC-AUC. Calibration and threshold behavior matter later.
"""
def benchmark_models(X_train, y_train,preprocessor_transformer) -> tuple:
	models = {
		"Logistic Regression": LogisticRegression(max_iter=4000, class_weight="balanced", random_state=SEED),
		"Shallow Decision Tree": DecisionTreeClassifier(
			max_depth=4,
			min_samples_leaf=25,
			class_weight="balanced",
			random_state=SEED,
		    ),
		"Random Forest": RandomForestClassifier(
			n_estimators=500,
			min_samples_leaf=5,
			class_weight="balanced",
			random_state=SEED,
			n_jobs=-1,
		    ),
		"HistGradientBoosting": HistGradientBoostingClassifier(
			max_iter=250,
			learning_rate=0.04,
			l2_regularization=0.10,
			random_state=SEED,
		    ),
	    }
	if XGBClassifier is not None:
		models["XGBoost"] = XGBClassifier(
			n_estimators=350,
			max_depth=2,
			learning_rate=0.035,
			subsample=0.85,
			colsample_bytree=0.85,
			reg_lambda=2.0,
			eval_metric="logloss",
			random_state=SEED,
			n_jobs=-1,
    		)
	if LGBMClassifier is not None:
		models["LightGBM"] = LGBMClassifier(
			n_estimators=350,
			max_depth=2,
			learning_rate=0.035,
			subsample=0.85,
			colsample_bytree=0.85,
			reg_lambda=2.0,
			random_state=SEED,
			n_jobs=-1,
			verbose=-1,
	    	)
	scoring = {
		"roc_auc": "roc_auc",
		"pr_auc": "average_precision",
		"accuracy": "accuracy",
		"f1": "f1",
		"brier": "neg_brier_score",
	    }
	cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
	benchmark_rows = []
	for name, estimator in models.items():
		pipe = make_pipeline(clone(estimator),preprocessor_transformer)
		scores = cross_validate(
			pipe,
			X_train,
			y_train,
			cv=cv,
			scoring=scoring,
			n_jobs=-1,
			error_score="raise",
		)
		benchmark_rows.append(
			{
				"model": name,
				"roc_auc_mean": scores["test_roc_auc"].mean(),
				"roc_auc_sd": scores["test_roc_auc"].std(),
				"pr_auc_mean": scores["test_pr_auc"].mean(),
				"accuracy_mean": scores["test_accuracy"].mean(),
				"f1_mean": scores["test_f1"].mean(),
				"brier_mean": -scores["test_brier"].mean(),
			}
		)
	benchmark = pd.DataFrame(benchmark_rows).sort_values("roc_auc_mean", ascending=False)
	display(
		benchmark.style.format(
			{
				"roc_auc_mean": "{:.3f}",
				"roc_auc_sd": "{:.3f}",
				"pr_auc_mean": "{:.3f}",
				"accuracy_mean": "{:.3f}",
				"f1_mean": "{:.3f}",
				"brier_mean": "{:.3f}",
			}
		)
    )
	fig, ax = plt.subplots(figsize=(8, 5))
	plot_bench = benchmark.sort_values("roc_auc_mean", ascending=True)
	ax.barh(
		plot_bench["model"],
		plot_bench["roc_auc_mean"],
		xerr=plot_bench["roc_auc_sd"],
		color=CLINICAL["blue"],
		alpha=0.86,
		error_kw={"ecolor": CLINICAL["ink"], "elinewidth": 1, "capsize": 2},
	)
	ax.set_xlim(0.5, 1.01)
	clean_axis(ax, title="Cross-validated model discrimination", xlabel="ROC-AUC", ylabel="")
	plt.tight_layout()
	plt.show()
	return ax.figure,benchmark, models

#holdout evaluation of best model
"""
Holdout Evaluation
Select the best cross-validated model, then evaluate once on the holdout set.
"""
def holdout_evaluation(benchmark, models, X_train, y_train, X_test, y_test,preprocessor_transformer) -> tuple:
	best_name = benchmark.iloc[0]["model"]
	best_model = make_pipeline(clone(models[best_name]),preprocessor_transformer)
	best_model.fit(X_train, y_train)
	test_proba = best_model.predict_proba(X_test)[:, 1]
	test_pred = (test_proba >= 0.50).astype(int)
	holdout_metrics = pd.DataFrame(
		[
			{
				"model": best_name,
				"roc_auc": roc_auc_score(y_test, test_proba),
				"pr_auc": average_precision_score(y_test, test_proba),
				"accuracy": accuracy_score(y_test, test_pred),
				"f1": f1_score(y_test, test_pred),
				"recall": recall_score(y_test, test_pred),
				"precision": precision_score(y_test, test_pred),
				"brier": brier_score_loss(y_test, test_proba),
			}
		]
	)
	print(f"Selected model: {best_name}")
	display(holdout_metrics.style.format({c: "{:.3f}" for c in holdout_metrics.columns if c != "model"}))
	cm = confusion_matrix(y_test, test_pred)
	fig, ax = plt.subplots(figsize=(8, 5))
	sns.heatmap(
		cm,
		annot=True,
		fmt="d",
		cmap=LinearSegmentedColormap.from_list("cm", ["#F8FAFC", CLINICAL["blue"]]),
		cbar=False,
		linewidths=1,
		linecolor="white",
		xticklabels=["Pred No", "Pred Yes"],
		yticklabels=["Actual No", "Actual Yes"],
		ax=ax,
	)
	ax.set_title("Holdout confusion matrix at threshold 0.50", loc="left", pad=12)
	ax.set_xlabel("")
	ax.set_ylabel("")
	plt.tight_layout()
	plt.show()
	return ax.figure, best_name, test_proba, best_model, test_pred, cm, holdout_metrics

# calibration analysis and probability threshold selection for best model
"""
Calibration
A risk model should estimate probability, not only rank patients.
We compare raw probabilities with isotonic calibration.
"""
def make_calibrated_classifier(base_estimator, method="isotonic", cv=3):
    try:
        return CalibratedClassifierCV(estimator=base_estimator, method=method, cv=cv)
    except TypeError:
        return CalibratedClassifierCV(base_estimator=base_estimator, method=method, cv=cv)

def calibration_analysis(benchmark, models, X_train, y_train, X_test, y_test, test_proba,preprocessor_transformer) -> tuple:
	best_name = benchmark.iloc[0]["model"]
	calibrated_model = make_calibrated_classifier(
		make_pipeline(clone(models[best_name]),preprocessor_transformer),
		method="isotonic",
		cv=3,
	)
	calibrated_model.fit(X_train, y_train)
	calibrated_proba = calibrated_model.predict_proba(X_test)[:, 1]
	calibration_compare = pd.DataFrame(
		[
			{
				"probability_source": "raw model",
				"roc_auc": roc_auc_score(y_test, test_proba),
				"brier": brier_score_loss(y_test, test_proba),
			},
			{
				"probability_source": "isotonic calibrated",
				"roc_auc": roc_auc_score(y_test, calibrated_proba),
				"brier": brier_score_loss(y_test, calibrated_proba),
			},
		]
	)
	return calibrated_model, calibrated_proba, calibration_compare

def plot_calibration_curve(y_test, test_proba, calibrated_proba, calibration_compare):	
	display(calibration_compare.style.format({"roc_auc": "{:.3f}", "brier": "{:.3f}"}))
	
	fig, ax = plt.subplots(figsize=(8, 5))
	
	for label, probs, color in [
		("raw model", test_proba, CLINICAL["blue"]),
		("isotonic calibrated", calibrated_proba, CLINICAL["yes"]),
	]:
		frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
		ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=label, color=color)
	
	ax.plot([0, 1], [0, 1], linestyle="--", color=CLINICAL["muted"], label="perfect calibration")
	pct_axis(ax, "x")
	pct_axis(ax, "y")
	clean_axis(
		ax,
		title="Calibration curve",
		xlabel="Mean predicted risk",
		ylabel="Observed disease rate",
	)
	ax.set_xlim(0, 1)
	ax.set_ylim(0, 1)
	ax.legend(loc="upper left")
	plt.tight_layout()
	plt.show()
	return ax.figure

# Threshold selection for calibrated probabilities, with emphasis on high recall for screening use case and Youden J statistic for balanced trade-off
"""
Threshold Design
For screening, missing a true case is often costlier than a false alarm.

We search thresholds and highlight a high-recall option.
"""
def threshold_analysis(calibrated_proba, y_test):
	thresholds = np.linspace(0.05, 0.95, 181)
	rows = []
	
	for threshold in thresholds:
		pred = (calibrated_proba >= threshold).astype(int)
		tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
		specificity = tn / (tn + fp) if (tn + fp) else 0
		rows.append(
			{
				"threshold": threshold,
				"recall": recall_score(y_test, pred),
				"specificity": specificity,
				"precision": precision_score(y_test, pred, zero_division=0),
				"f1": f1_score(y_test, pred, zero_division=0),
				"youden_j": recall_score(y_test, pred) + specificity - 1,
			}
		)
	
	threshold_table = pd.DataFrame(rows)
	
	high_recall = threshold_table[threshold_table["recall"] >= 0.90]
	if len(high_recall):
		screening_row = high_recall.sort_values(["specificity", "precision"], ascending=False).iloc[0]
	else:
		screening_row = threshold_table.sort_values("recall", ascending=False).iloc[0]
	
	balanced_row = threshold_table.sort_values("youden_j", ascending=False).iloc[0]
	
	selected_thresholds = pd.DataFrame(
		[
			{"policy": "high recall screening", **screening_row.to_dict()},
			{"policy": "balanced Youden J", **balanced_row.to_dict()},
		]
	)
	
	display(selected_thresholds.style.format({c: "{:.3f}" for c in selected_thresholds.columns if c != "policy"}))
	
	
	fig, ax = plt.subplots(figsize=(8, 5))
	
	ax.plot(threshold_table["threshold"], threshold_table["recall"], label="recall", color=CLINICAL["yes"], linewidth=2)
	ax.plot(threshold_table["threshold"], threshold_table["specificity"], label="specificity", color=CLINICAL["no"], linewidth=2)
	ax.plot(threshold_table["threshold"], threshold_table["precision"], label="precision", color=CLINICAL["blue"], linewidth=2)
	ax.axvline(screening_row["threshold"], color=CLINICAL["ink"], linestyle="--", linewidth=1)
	
	ax.text(
		screening_row["threshold"] + 0.01,
		0.05,
		f"screening threshold {screening_row['threshold']:.2f}",
		rotation=90,
		va="bottom",
		fontsize=9,
		color=CLINICAL["ink"],
	)
	
	pct_axis(ax, "y")
	clean_axis(
		ax,
		title="Threshold trade-off for calibrated risk",
		xlabel="Decision threshold",
		ylabel="Metric value",
	)
	ax.set_ylim(0, 1.02)
	ax.legend(loc="lower left")
	plt.tight_layout()
	plt.show()
	return ax.figure

"""
 Explainability
Use multiple explanations:

- permutation importance for model reliance
- logistic odds ratios for transparent directionality
- shallow rules for human-readable segments
- optional SHAP for local and global tree behavior
"""
def explain_model(best_model, X_test, y_test):
	perm = permutation_importance(
		best_model,
		X_test,
		y_test,
		n_repeats=25,
		random_state=SEED,
		scoring="roc_auc",
		n_jobs=-1,
	)
	perm_df = (
		pd.DataFrame(
			{
				"feature": X_test.columns,
				"auc_drop_mean": perm.importances_mean,
				"auc_drop_sd": perm.importances_std,
			}
		)
		.sort_values("auc_drop_mean", ascending=False)
		.head(14)
	)
	fig, ax = plt.subplots(figsize=(8, 5))
	plot_perm = perm_df.sort_values("auc_drop_mean", ascending=True)
	ax.barh(plot_perm["feature"], plot_perm["auc_drop_mean"], color=CLINICAL["green"], alpha=0.88)
	clean_axis(ax, title="Permutation importance on holdout set", xlabel="Mean ROC-AUC drop", ylabel="")
	plt.tight_layout()
	plt.show()
	display(perm_df.style.format({"auc_drop_mean": "{:.4f}", "auc_drop_sd": "{:.4f}"}))
	return ax.figure

def explain_model_1(best_model, X_train, y_train, X_test,preprocessor_transformer):
	logit_model = make_pipeline(
		LogisticRegression(max_iter=4000, class_weight="balanced", random_state=SEED),preprocessor_transformer
	)
	logit_model.fit(X_train, y_train)
	feature_names = logit_model.named_steps["preprocess"].get_feature_names_out()
	coefs = logit_model.named_steps["model"].coef_[0]
	coef_df = pd.DataFrame(
		{
			"feature": feature_names,
			"coefficient": coefs,
			"odds_ratio": np.exp(coefs),
		}
	)
	coef_plot = pd.concat(
		[
			coef_df.sort_values("coefficient", ascending=False).head(8),
			coef_df.sort_values("coefficient", ascending=True).head(8),
		]
	).sort_values("coefficient")
	fig, ax = plt.subplots(figsize=(8, 5))
	colors = np.where(coef_plot["coefficient"] >= 0, CLINICAL["yes"], CLINICAL["no"])
	ax.barh(coef_plot["feature"], coef_plot["odds_ratio"], color=colors, alpha=0.88)
	ax.axvline(1, color=CLINICAL["ink"], linestyle="--", linewidth=1)
	ax.set_xscale("log")
	clean_axis(
		ax,
		title="Logistic odds ratios, strongest directions",
		xlabel="Odds ratio on log scale",
		ylabel="",
	)
	plt.tight_layout()
	plt.show()
	display(coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index).head(16).style.format({"coefficient": "{:.3f}", "odds_ratio": "{:.2f}"}))
	return ax.figure

def explain_model_2(best_model, X_train, y_train, X_test,preprocessor_transformer):
	plt.close("all")
	rule_model = make_pipeline(
		DecisionTreeClassifier(
			max_depth=4,
			min_samples_leaf=25,
			class_weight="balanced",
			random_state=SEED,
		),preprocessor_transformer
	)
	rule_model.fit(X_train, y_train)
	rule_feature_names = rule_model.named_steps["preprocess"].get_feature_names_out()
	rules = export_text(
		rule_model.named_steps["model"],
		feature_names=list(rule_feature_names),
		decimals=1,
		max_depth=4,
	)
	print(rules)
	if shap is None:
		print("SHAP is not installed in this environment.")
	else:
		model_core = best_model.named_steps["model"]
		model_name = model_core.__class__.__name__
		compatible = model_name in {
			"XGBClassifier",
			"LGBMClassifier",
			"RandomForestClassifier",
			"DecisionTreeClassifier",
		}
		if not compatible:
			print(f"Skipping SHAP for {model_name}. Use permutation importance and odds ratios above.")
		else:
			try:
				X_test_encoded = best_model.named_steps["preprocess"].transform(X_test)
				encoded_names = best_model.named_steps["preprocess"].get_feature_names_out()
				X_shap = pd.DataFrame(X_test_encoded, columns=encoded_names, index=X_test.index)
				sample = X_shap.sample(min(200, len(X_shap)), random_state=SEED)
				explainer = shap.TreeExplainer(model_core)
				shap_values = explainer.shap_values(sample)
				if isinstance(shap_values, list):
					shap_to_plot = shap_values[-1]
				else:
					shap_to_plot = shap_values
				shap.summary_plot(shap_to_plot, sample, max_display=14, show=False, color=CLINICAL["yes"])
				plt.title("SHAP summary for selected model", loc="left", pad=14)
				plt.tight_layout()
				plt.show()
				fig = plt.gcf()   # ✅ capture current figure
			except Exception as exc:
				print(f"SHAP skipped: {exc}")
#	return shap_to_plot.figure
	plt.close(fig)    # ✅ prevent duplicate rendering
	return fig

    



"""
Counterfactual Risk Stress Test
This is not causal inference.

It asks: if the trained model saw a changed profile, how would predicted risk move?
"""
def raw_predict(df):
    return df.drop(columns=["patient_id", "disease", "disease_flag"])
#    raw_predictors = 


def to_model_features(raw_data,X_train):
    X=X_train.copy()
    return add_clinical_features(raw_data)[X.columns]


def predict_risk(raw_data,calibrated_model,X_Train):
    X=X_Train.copy()
    return calibrated_model.predict_proba(to_model_features(raw_data,X))[:, 1]

def apply_intervention(raw_data, intervention):
    changed = raw_data.copy()

    if intervention == "stop smoking":
        changed.loc[changed["smoking"] == "Yes", "smoking"] = "No"
    elif intervention == "remove alcohol":
        changed.loc[changed["alcohol_consumption"] == "Yes", "alcohol_consumption"] = "No"
    elif intervention == "raise activity":
        changed.loc[changed["physical_activity"].isin(["Low", "Medium"]), "physical_activity"] = "High"
    elif intervention == "bmi cap at 25":
        changed["bmi"] = np.minimum(changed["bmi"], 25)
    elif intervention == "lifestyle bundle":
        changed.loc[changed["smoking"] == "Yes", "smoking"] = "No"
        changed.loc[changed["alcohol_consumption"] == "Yes", "alcohol_consumption"] = "No"
        changed.loc[changed["physical_activity"].isin(["Low", "Medium"]), "physical_activity"] = "High"
        changed["bmi"] = np.minimum(changed["bmi"], 25)
    else:
        raise ValueError(intervention)

    return changed

def counterfact(df, X_train,y_train,X_test,y_test, model, benchmark,preprocessor_transformer,calibrated_model):
    models = model.copy()
    best_name = benchmark.iloc[0]["model"]
    interventions = [
    "stop smoking",
    "remove alcohol",
    "raise activity",
    "bmi cap at 25",
    "lifestyle bundle",
    ]
    counterfactual_rows = []
    for intervention in interventions:
        raw_predictors = raw_predict(df)
        raw_test = raw_predictors.loc[X_test.index].copy()
        changed = apply_intervention(raw_test, intervention)
        base_risk = predict_risk(raw_test,calibrated_model,X_train)
        new_risk = predict_risk(changed,calibrated_model,X_train)
        delta = base_risk - new_risk
        counterfactual_rows.append(
			{
				"intervention": intervention,
				"mean_abs_risk_reduction_pp": 100 * delta.mean(),
				"median_abs_risk_reduction_pp": 100 * np.median(delta),
				"share_with_lower_predicted_risk": (delta > 0).mean(),
			}
		)
    counterfactual = pd.DataFrame(counterfactual_rows).sort_values("mean_abs_risk_reduction_pp", ascending=False)
    display(
		counterfactual.style.format(
			{
				"mean_abs_risk_reduction_pp": "{:.2f}",
				"median_abs_risk_reduction_pp": "{:.2f}",
				"share_with_lower_predicted_risk": "{:.1%}",
			}
		)
	)
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_cf = counterfactual.sort_values("mean_abs_risk_reduction_pp")
    ax.barh(
		plot_cf["intervention"],
		plot_cf["mean_abs_risk_reduction_pp"],
		color=CLINICAL["green"],
		alpha=0.88,
	)
    clean_axis(
		ax,
		title="Model-estimated risk reduction under profile changes",
		xlabel="Mean absolute risk reduction, percentage points",
		ylabel="",
	)
    plt.tight_layout()
    plt.show()
    X_proper, X_cal, y_proper, y_cal = train_test_split(
		X_train,
		y_train,
		test_size=0.25,
		stratify=y_train,
		random_state=SEED,
	)
    conformal_model = make_pipeline(clone(models[best_name]),preprocessor_transformer)
    conformal_model.fit(X_proper, y_proper)
    classes = conformal_model.classes_
    cal_probs = conformal_model.predict_proba(X_cal)
    cal_true_idx = np.array([np.where(classes == label)[0][0] for label in y_cal])
    cal_scores = 1 - cal_probs[np.arange(len(y_cal)), cal_true_idx]
    alpha = 0.10
    quantile_level = np.ceil((len(cal_scores) + 1) * (1 - alpha)) / len(cal_scores)
    quantile_level = min(quantile_level, 1.0)
    q_hat = np.quantile(cal_scores, quantile_level, method="higher")
    test_probs_conf = conformal_model.predict_proba(X_test)
    prediction_sets = test_probs_conf >= (1 - q_hat)
    test_true_idx = np.array([np.where(classes == label)[0][0] for label in y_test])
    coverage = prediction_sets[np.arange(len(y_test)), test_true_idx].mean()
    set_size = prediction_sets.sum(axis=1)
    conformal_summary = pd.DataFrame(
		[
			{
				"target_coverage": 1 - alpha,
				"empirical_coverage": coverage,
				"average_set_size": set_size.mean(),
				"q_hat": q_hat,
			}
		]
	)
    display(conformal_summary.style.format({c: "{:.3f}" for c in conformal_summary.columns}))
    fig, ax = plt.subplots(figsize=(8, 5))
    size_counts = pd.Series(set_size).value_counts().sort_index()
    ax.bar(size_counts.index.astype(str), size_counts.values, color=CLINICAL["blue"], alpha=0.86)
    clean_axis(
		ax,
		title="Conformal prediction set sizes on holdout data",
		xlabel="Number of labels returned",
		ylabel="Patients",
	)
    plt.tight_layout()
    plt.show()
    return ax.figure

def main():
    df = load_and_preprocess_data()
    df = audit_data(df)
    df_fe = add_clinical_features(df)
    risk_profile = generate_risk_profile(df_fe)
    plot_risk_profile(risk_profile,df_fe)
    plot_biomarker_distributions(df_fe)
    plot_risk_matrix(df_fe)
    plot_field_map(df_fe)
    modeling_data = prepare_modeling_data(df_fe)
    X_train, X_test, y_train, y_test, numeric_features, categorical_features = modeling_data
    preprocessor_da = preprocessor(numeric_features, categorical_features)
    benchmrk = benchmark_models(X_train, y_train,preprocessor_da)
    benchmark, models = benchmrk 
    holdout_metrics = holdout_evaluation(benchmark, models, X_train, y_train, X_test, y_test,preprocessor_da)
    fig,best_name, test_proba, best_model, test_pred, cm, holdout_metrics = holdout_metrics
    calibrated_comparison = calibration_analysis(benchmark, models, X_train, y_train, X_test, y_test, test_proba,preprocessor_da)
    calibrated_model, calibrated_proba, calibration_compare = calibrated_comparison
    plot_calibration_curve(y_test, test_proba, calibrated_proba, calibration_compare)
    threshold_analysis(calibrated_proba, y_test)
    explain_model(best_model, X_train, y_train, X_test, y_test,preprocessor_da)
    counterfact(df, X_train,y_train,X_test,y_test, models, benchmark,preprocessor_da,calibrated_model)

if __name__ == "__main__":
      main()
