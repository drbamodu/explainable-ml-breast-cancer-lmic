"""
Model Training Module.

Defines and trains eight supervised classification algorithms as
described in Section 2.4 of the manuscript. Each model is instantiated
with the exact hyperparameters specified in Supplementary Table S1.

Algorithms:
    1. Logistic Regression (LR)
    2. Random Forest (RF)
    3. XGBoost
    4. LightGBM
    5. Support Vector Machine (SVM-RBF)
    6. Gradient Boosting Classifier (GBC)
    7. Decision Tree (DT)
    8. K-Nearest Neighbors (KNN)
"""

import time
import joblib
import numpy as np
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.config import MODEL_PARAMS, RANDOM_SEED


# Mapping from model names to sklearn/xgb/lgbm classes
MODEL_CLASSES = {
    "Logistic Regression": LogisticRegression,
    "Random Forest": RandomForestClassifier,
    "XGBoost": XGBClassifier,
    "LightGBM": LGBMClassifier,
    "SVM": SVC,
    "Gradient Boosting": GradientBoostingClassifier,
    "Decision Tree": DecisionTreeClassifier,
    "K-Nearest Neighbors": KNeighborsClassifier,
}


def build_models():
    """
    Instantiate all eight classifiers with manuscript hyperparameters.
    
    Returns
    -------
    models : dict
        {model_name: untrained_model_instance}
    """
    models = {}
    for name, cls in MODEL_CLASSES.items():
        params = MODEL_PARAMS[name]
        models[name] = cls(**params)
    
    print(f"Instantiated {len(models)} classifiers:")
    for name in models:
        print(f"  - {name}")
    
    return models


def train_models(models, X_train, y_train):
    """
    Train all models on the training set.
    
    Parameters
    ----------
    models : dict
        {model_name: untrained_model_instance}
    X_train : np.ndarray
        Standardized training features.
    y_train : np.ndarray
        Training labels.
        
    Returns
    -------
    trained_models : dict
        {model_name: trained_model_instance}
    training_times : dict
        {model_name: training_time_seconds}
    """
    trained_models = {}
    training_times = {}
    
    print("\nTraining models...")
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        
        trained_models[name] = model
        training_times[name] = elapsed
        print(f"  {name}: {elapsed:.3f}s")
    
    return trained_models, training_times


def save_models(trained_models, scaler, output_dir="models"):
    """
    Serialize trained models and scaler to disk.
    
    Parameters
    ----------
    trained_models : dict
        {model_name: trained_model_instance}
    scaler : StandardScaler
        Fitted scaler for deployment.
    output_dir : str
        Directory for model files.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save individual models
    for name, model in trained_models.items():
        fname = name.lower().replace(" ", "_").replace("-", "_")
        filepath = output_path / f"{fname}.joblib"
        joblib.dump(model, filepath)
    
    # Save scaler
    joblib.dump(scaler, output_path / "standard_scaler.joblib")
    
    # Save all models in single bundle for convenience
    bundle = {"models": trained_models, "scaler": scaler}
    joblib.dump(bundle, output_path / "all_models_bundle.joblib")
    
    print(f"\nModels saved to {output_path}/")
    print(f"  Individual models: {len(trained_models)} files")
    print(f"  Scaler: standard_scaler.joblib")
    print(f"  Bundle: all_models_bundle.joblib")


def load_models(output_dir="models"):
    """
    Load serialized model bundle from disk.
    
    Returns
    -------
    trained_models : dict
    scaler : StandardScaler
    """
    bundle = joblib.load(Path(output_dir) / "all_models_bundle.joblib")
    return bundle["models"], bundle["scaler"]
