"""
Configuration module for Explainable ML Breast Cancer Prediction.

All hyperparameters, random seeds, and analytical parameters are
centralized here to ensure reproducibility and transparency.
Corresponds to Supplementary Table S1 in the manuscript.
"""

# =============================================================
# GLOBAL SETTINGS
# =============================================================
RANDOM_SEED = 42
TEST_SIZE = 0.20          # 80:20 train/test split
CV_FOLDS = 10             # Stratified 10-fold cross-validation
N_SHAP_FEATURES = 15      # Top features for SHAP analysis
FIGURE_DPI = 300          # Publication-quality resolution
FIGURE_FORMAT = "png"     # Output format for figures

# =============================================================
# MODEL HYPERPARAMETERS (Supplementary Table S1)
# =============================================================
MODEL_PARAMS = {
    "Logistic Regression": {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "max_iter": 10000,
        "random_state": RANDOM_SEED,
    },
    "Random Forest": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": RANDOM_SEED,
    },
    "XGBoost": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "random_state": RANDOM_SEED,
        "use_label_encoder": False,
        "eval_metric": "logloss",
    },
    "LightGBM": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": RANDOM_SEED,
        "verbose": -1,
    },
    "SVM": {
        "C": 10,
        "gamma": "scale",
        "kernel": "rbf",
        "probability": True,
        "random_state": RANDOM_SEED,
    },
    "Gradient Boosting": {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "random_state": RANDOM_SEED,
    },
    "Decision Tree": {
        "max_depth": 5,
        "min_samples_split": 5,
        "random_state": RANDOM_SEED,
    },
    "K-Nearest Neighbors": {
        "n_neighbors": 7,
        "weights": "distance",
        "metric": "minkowski",
    },
}

# =============================================================
# FEATURE NAMING (human-readable labels for WBCD features)
# =============================================================
FEATURE_PROPERTIES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave points", "symmetry",
    "fractal dimension",
]

FEATURE_SUFFIXES = ["mean", "error", "worst"]

def get_feature_names():
    """Generate the 30 WBCD feature names in canonical order."""
    names = []
    for suffix in FEATURE_SUFFIXES:
        for prop in FEATURE_PROPERTIES:
            names.append(f"{prop} {suffix}" if suffix != "error"
                         else f"{prop} error")
    # scikit-learn uses a different ordering: all means, all errors, all worsts
    # We return in that order to match sklearn.datasets.load_breast_cancer
    means = [f"mean {p}" for p in FEATURE_PROPERTIES]
    errors = [f"{p} error" for p in FEATURE_PROPERTIES]
    worsts = [f"worst {p}" for p in FEATURE_PROPERTIES]
    return means + errors + worsts

# =============================================================
# VISUALIZATION SETTINGS
# =============================================================
COLOR_PALETTE = {
    "Logistic Regression": "#2196F3",
    "Random Forest": "#4CAF50",
    "XGBoost": "#FF5722",
    "LightGBM": "#9C27B0",
    "SVM": "#FF9800",
    "Gradient Boosting": "#795548",
    "Decision Tree": "#607D8B",
    "K-Nearest Neighbors": "#E91E63",
}

# Models included in SHAP cross-model consensus analysis
SHAP_CONSENSUS_MODELS = ["XGBoost", "Random Forest", "LightGBM"]

# Models included in confusion matrix figure (Figure 3)
CONFUSION_MATRIX_MODELS = ["XGBoost", "Random Forest", "LightGBM", "Gradient Boosting"]

# Models included in calibration analysis (Figure 4A)
CALIBRATION_MODELS = [
    "Logistic Regression", "XGBoost", "Random Forest",
    "LightGBM", "SVM",
]

# Models included in radar chart (Figure 4B)
RADAR_MODELS = [
    "Logistic Regression", "XGBoost", "Random Forest",
    "LightGBM", "K-Nearest Neighbors",
]

# Learning curve models (Supplementary Figure S1)
LEARNING_CURVE_MODELS = [
    "Logistic Regression", "Random Forest", "XGBoost",
    "LightGBM", "SVM", "Gradient Boosting",
]
