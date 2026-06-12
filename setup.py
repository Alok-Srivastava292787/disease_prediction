import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd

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


def clean_axis(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, loc="left", pad=12)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.6)
    ax.grid(False, axis="x")
    return ax


def pct_axis(ax, axis="x"):
    formatter = mtick.PercentFormatter(xmax=1.0, decimals=0)
    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.yaxis.set_major_formatter(formatter)
    return ax

def setup():
    print("Setup complete. You can now import the modules for data processing, modeling, and visualization.")   
    return True
