import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from copy import deepcopy
from setup import SEED 

def prepare_modeling_dataset(df_fe, SEED=42):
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

def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


preprocessor = ColumnTransformer(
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


def make_pipeline(estimator):
    return Pipeline(
        steps=[
            ("preprocess", deepcopy(preprocessor)),
            ("model", estimator),
        ]
    )
def model_benchmark(pipeline, X_train, y_train, cv=5):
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
		pipe = make_pipeline(clone(estimator))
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

    return cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
        return_estimator=True,
        n_jobs=-1,
    )