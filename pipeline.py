import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
#import matplotlib.ticker as mtick
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
#from IPython.display import display
#from sklearn.base import clone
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

from pathlib import Path
from disease_base import  (
    load_and_preprocess_data,
    audit_data,
    add_clinical_features, 
    generate_risk_profile,
    build_risk_chart,
    plot_biomarker_distributions,
    plot_risk_matrix,
    plot_field_map,
    prepare_modeling_data,
    preprocessor,
    benchmark_models,
    holdout_evaluation,
    calibration_analysis,
    plot_calibration_curve,
    threshold_analysis,
    explain_model,
    explain_model_1,
    explain_model_2,
    counterfact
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

#from Clinical_Feature_Layer import add_clinical_features, CLINICAL 

#from Disease_prediction_visualization.Clinical_Feature_Layer import add_clinical_features
#from Disease_prediction_visualization.disease_base import audit_data
#from Disease_prediction_visualization.setup import setup
sys.path.append(str(Path(os.getcwd()).parent))

def main():
    df = load_and_preprocess_data()
    df = audit_data(df)
    df_fe = add_clinical_features(df)
    risk_profile = generate_risk_profile(df_fe)
    build_risk_chart(risk_profile,df_fe)
    plot_biomarker_distributions(df_fe)
    plot_risk_matrix(df_fe)
    plot_field_map(df_fe)
    modeling_data = prepare_modeling_data(df_fe)
    X_train, X_test, y_train, y_test, numeric_features, categorical_features = modeling_data
    preprocessor_da = preprocessor(numeric_features, categorical_features)
    benchmrk = benchmark_models(X_train, y_train,preprocessor_da)
    fig, benchmark, models = benchmrk 
    holdout_metrics = holdout_evaluation(benchmark, models, X_train, y_train, X_test, y_test,preprocessor_da)
    fig, best_name, test_proba, best_model, test_pred, cm, holdout_metrics = holdout_metrics
    calibrated_comparison = calibration_analysis(benchmark, models, X_train, y_train, X_test, y_test, test_proba,preprocessor_da)
    calibrated_model, calibrated_proba, calibration_compare = calibrated_comparison
    plot_calibration_curve(y_test, test_proba, calibrated_proba, calibration_compare)
    threshold_analysis(calibrated_proba, y_test)
#    explain_model(best_model, X_train, y_train, X_test, y_test,preprocessor_da)
    explain_model(best_model, X_test, y_test)
    explain_model_1(best_model, X_train, y_train, X_test,preprocessor_da)
    explain_model_2(best_model, X_train, y_train, X_test,preprocessor_da)

    counterfact(df, X_train,y_train,X_test,y_test, models, benchmark,preprocessor_da,calibrated_model)

if __name__ == "__main__":
      main()
