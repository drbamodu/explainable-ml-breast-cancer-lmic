"""
Data Preprocessing Module.

Handles loading the Wisconsin Breast Cancer Diagnostic Dataset (WBCD),
feature standardization, and train/test partitioning as described in
Sections 2.2 and 2.3 of the manuscript.

Dataset: 569 FNA cytological specimens, 30 nuclear morphometric features,
binary classification (212 malignant, 357 benign).
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import mannwhitneyu

from src.config import RANDOM_SEED, TEST_SIZE


def load_data():
    """
    Load the WBCD from scikit-learn and return as a pandas DataFrame.
    
    Returns
    -------
    X : pd.DataFrame
        Feature matrix (569 x 30) with human-readable column names.
    y : pd.Series
        Binary target: 0 = malignant, 1 = benign (scikit-learn encoding).
        NOTE: We recode to 1 = malignant, 0 = benign for clinical convention.
    feature_names : list of str
        Ordered feature names.
    """
    data = load_breast_cancer()
    
    # Create human-readable feature names
    feature_names = _create_feature_names(data.feature_names)
    
    X = pd.DataFrame(data.data, columns=feature_names)
    
    # Recode: sklearn uses 0=malignant, 1=benign
    # Clinical convention: 1=malignant, 0=benign
    y = pd.Series(1 - data.target, name="diagnosis")
    
    print(f"Dataset loaded: {X.shape[0]} specimens, {X.shape[1]} features")
    print(f"  Malignant: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
    print(f"  Benign: {(1-y).sum()} ({(1-y).sum()/len(y)*100:.1f}%)")
    print(f"  Missing values: {X.isnull().sum().sum()}")
    
    return X, y, feature_names


def _create_feature_names(sklearn_names):
    """
    Convert scikit-learn feature names to manuscript-style names.
    
    e.g., 'mean radius' -> 'mean radius'
          'radius error' -> 'radius error'  
          'worst radius' -> 'worst radius'
    """
    clean_names = []
    for name in sklearn_names:
        # sklearn names are already reasonably formatted
        name = name.replace("_", " ")
        clean_names.append(name)
    return clean_names


def split_and_scale(X, y):
    """
    Perform stratified train/test split and z-score standardization.
    
    Standardization is fitted ONLY on training data to prevent
    information leakage (Section 2.3).
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
        
    Returns
    -------
    X_train, X_test : np.ndarray
        Standardized feature matrices.
    y_train, y_test : np.ndarray
        Target arrays.
    scaler : StandardScaler
        Fitted scaler (for potential deployment use).
    feature_names : list
        Feature column names.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    
    feature_names = list(X.columns)
    
    # Z-score normalization fitted on training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    y_train = y_train.values
    y_test = y_test.values
    
    print(f"\nData partitioned:")
    print(f"  Training set: {X_train_scaled.shape[0]} samples "
          f"(malignant: {y_train.sum()}, benign: {(1-y_train).sum()})")
    print(f"  Test set:     {X_test_scaled.shape[0]} samples "
          f"(malignant: {y_test.sum()}, benign: {(1-y_test).sum()})")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def compute_descriptive_statistics(X, y, feature_names, top_features=None):
    """
    Compute descriptive statistics by diagnostic class (Table 1).
    
    Performs Mann-Whitney U tests with Bonferroni correction for
    all features (Section 2.8).
    
    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Raw (unstandardized) feature matrix.
    y : pd.Series or np.ndarray
        Target labels (1=malignant, 0=benign).
    feature_names : list
        Feature names.
    top_features : list, optional
        Subset of features to include. If None, includes all.
        
    Returns
    -------
    stats_df : pd.DataFrame
        Descriptive statistics with test results.
    """
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X, columns=feature_names)
    if isinstance(y, np.ndarray):
        y = pd.Series(y, name="diagnosis")
    
    results = []
    n_tests = len(feature_names)  # Bonferroni denominator
    
    for feat in feature_names:
        mal_vals = X.loc[y == 1, feat]
        ben_vals = X.loc[y == 0, feat]
        
        u_stat, p_val = mannwhitneyu(mal_vals, ben_vals, alternative="two-sided")
        p_corrected = min(p_val * n_tests, 1.0)  # Bonferroni
        
        results.append({
            "Feature": feat,
            "Malignant (Mean ± SD)": f"{mal_vals.mean():.3f} ± {mal_vals.std():.3f}",
            "Benign (Mean ± SD)": f"{ben_vals.mean():.3f} ± {ben_vals.std():.3f}",
            "U-statistic": f"{u_stat:.1f}",
            "p-value": f"{p_corrected:.2e}",
            "p_numeric": p_corrected,
        })
    
    stats_df = pd.DataFrame(results)
    
    if top_features is not None:
        stats_df = stats_df[stats_df["Feature"].isin(top_features)]
    
    return stats_df.sort_values("p_numeric").reset_index(drop=True)
