"""
Model Evaluation Module.

Implements the dual evaluation protocol described in Section 2.5:
    - Internal validation: Stratified 10-fold cross-validation
    - External validation: Independent hold-out test set metrics

Metrics computed (Table 2):
    Accuracy, Precision, Recall, F1-Score, AUC-ROC, MCC,
    Brier Score, Log Loss, Average Precision.

Additional analyses:
    - Confusion matrices (Figure 3, Supplementary Table S2)
    - Calibration curves (Figure 4A)
    - Learning curves (Supplementary Figure S1)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    brier_score_loss,
    log_loss,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve

from src.config import RANDOM_SEED, CV_FOLDS


def evaluate_test_set(trained_models, X_test, y_test):
    """
    Compute all performance metrics on the independent test set.
    
    Corresponds to Table 2 (test set columns) and Supplementary Table S2.
    
    Parameters
    ----------
    trained_models : dict
        {model_name: trained_model}
    X_test : np.ndarray
        Standardized test features.
    y_test : np.ndarray
        True test labels.
        
    Returns
    -------
    results_df : pd.DataFrame
        Performance metrics for all models.
    confusion_matrices : dict
        {model_name: confusion_matrix_array}
    roc_data : dict
        {model_name: (fpr, tpr, auc)}
    pr_data : dict
        {model_name: (precision_arr, recall_arr, avg_precision)}
    """
    results = []
    confusion_matrices = {}
    roc_data = {}
    pr_data = {}
    
    print("\nEvaluating on hold-out test set (n={})...".format(len(y_test)))
    
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Core metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        mcc = matthews_corrcoef(y_test, y_pred)
        brier = brier_score_loss(y_test, y_prob)
        ll = log_loss(y_test, y_prob)
        avg_prec = average_precision_score(y_test, y_prob)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices[name] = cm
        
        # ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        
        # Precision-Recall curve data
        prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob)
        pr_data[name] = (prec_arr, rec_arr, avg_prec)
        
        # Extract TP, TN, FP, FN for Supplementary Table S2
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "AUC-ROC": round(auc, 4),
            "MCC": round(mcc, 4),
            "Brier Score": round(brier, 4),
            "Log Loss": round(ll, 4),
            "Avg Precision": round(avg_prec, 4),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Sensitivity": round(rec, 4),
            "Specificity": round(specificity, 4),
            "PPV": round(prec, 4),
            "NPV": round(npv, 4),
        })
        
        print(f"  {name}: Acc={acc:.4f}, AUC={auc:.4f}, MCC={mcc:.4f}")
    
    results_df = pd.DataFrame(results)
    return results_df, confusion_matrices, roc_data, pr_data


def evaluate_cross_validation(models, X_train, y_train):
    """
    Perform stratified 10-fold cross-validation on the training set.
    
    Corresponds to Table 2 (CV columns).
    
    Parameters
    ----------
    models : dict
        {model_name: untrained or trained model}
        Note: cross_validate re-fits internally.
    X_train : np.ndarray
        Standardized training features.
    y_train : np.ndarray
        Training labels.
        
    Returns
    -------
    cv_results : dict
        {model_name: {"accuracy_mean", "accuracy_std", "auc_mean", "auc_std"}}
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    cv_results = {}
    
    print(f"\nPerforming {CV_FOLDS}-fold stratified cross-validation...")
    
    for name, model in models.items():
        scores = cross_validate(
            model, X_train, y_train,
            cv=cv,
            scoring=["accuracy", "roc_auc"],
            return_train_score=False,
            n_jobs=-1,
        )
        
        cv_results[name] = {
            "accuracy_mean": scores["test_accuracy"].mean(),
            "accuracy_std": scores["test_accuracy"].std(),
            "auc_mean": scores["test_roc_auc"].mean(),
            "auc_std": scores["test_roc_auc"].std(),
        }
        
        print(f"  {name}: Acc={cv_results[name]['accuracy_mean']:.4f} "
              f"± {cv_results[name]['accuracy_std']:.4f}, "
              f"AUC={cv_results[name]['auc_mean']:.4f} "
              f"± {cv_results[name]['auc_std']:.4f}")
    
    return cv_results


def compute_calibration_data(trained_models, X_test, y_test, n_bins=10):
    """
    Compute calibration curve data for probability assessment.
    
    Corresponds to Figure 4A.
    
    Returns
    -------
    calibration_data : dict
        {model_name: (fraction_of_positives, mean_predicted_value)}
    """
    calibration_data = {}
    
    for name, model in trained_models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fraction_pos, mean_pred = calibration_curve(
            y_test, y_prob, n_bins=n_bins, strategy="uniform"
        )
        calibration_data[name] = (fraction_pos, mean_pred)
    
    return calibration_data


def compute_learning_curves(models, X_train, y_train, train_sizes=None):
    """
    Compute learning curves for model convergence analysis.
    
    Corresponds to Supplementary Figure S1.
    
    Parameters
    ----------
    models : dict
        {model_name: model_instance}
    X_train, y_train : arrays
        Training data.
    train_sizes : array-like, optional
        Fractions of training data to evaluate.
        
    Returns
    -------
    learning_data : dict
        {model_name: (train_sizes_abs, train_scores, val_scores)}
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    learning_data = {}
    
    print("\nComputing learning curves...")
    
    for name, model in models.items():
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X_train, y_train,
            train_sizes=train_sizes,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        
        learning_data[name] = (train_sizes_abs, train_scores, val_scores)
        print(f"  {name}: computed")
    
    return learning_data


def generate_results_tables(test_results, cv_results):
    """
    Generate publication-formatted Table 2 and Supplementary Table S2.
    
    Returns
    -------
    table2 : pd.DataFrame
        Main performance comparison table.
    table_s2 : pd.DataFrame
        Detailed confusion matrix metrics.
    """
    # Table 2: Main performance metrics
    table2_rows = []
    for _, row in test_results.iterrows():
        name = row["Model"]
        cv = cv_results.get(name, {})
        table2_rows.append({
            "Model": name,
            "Accuracy": row["Accuracy"],
            "Precision": row["Precision"],
            "Recall": row["Recall"],
            "F1-Score": row["F1-Score"],
            "AUC-ROC": row["AUC-ROC"],
            "MCC": row["MCC"],
            "Brier Score": row["Brier Score"],
            "CV Accuracy (10-fold)": (
                f"{cv.get('accuracy_mean', 0):.4f} ± "
                f"{cv.get('accuracy_std', 0):.4f}"
            ),
            "CV AUC (10-fold)": (
                f"{cv.get('auc_mean', 0):.4f} ± "
                f"{cv.get('auc_std', 0):.4f}"
            ),
        })
    
    table2 = pd.DataFrame(table2_rows)
    
    # Supplementary Table S2: Confusion matrix details
    table_s2 = test_results[[
        "Model", "TP", "TN", "FP", "FN",
        "Sensitivity", "Specificity", "PPV", "NPV"
    ]].copy()
    
    return table2, table_s2
