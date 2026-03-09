"""
Explainability Module — SHAP Analysis.

Implements the four-component SHAP analysis pipeline described
in Section 2.6 of the manuscript:

    (i)   Global importance ranking (mean |SHAP|)
    (ii)  Cross-model consensus analysis
    (iii) SHAP dependence analysis
    (iv)  Probability calibration assessment (handled in evaluation.py)

Uses TreeExplainer for tree-based models (XGBoost, Random Forest,
LightGBM) as specified in the manuscript.
"""

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from src.config import N_SHAP_FEATURES, SHAP_CONSENSUS_MODELS


def compute_shap_values(trained_models, X_test, feature_names):
    """
    Compute SHAP values for tree-based models using TreeExplainer.
    
    Parameters
    ----------
    trained_models : dict
        All trained models (SHAP computed for tree-based subset).
    X_test : np.ndarray
        Standardized test features.
    feature_names : list
        Feature names.
        
    Returns
    -------
    shap_results : dict
        {model_name: {
            "shap_values": np.ndarray (n_samples x n_features),
            "expected_value": float,
            "explainer": shap.TreeExplainer
        }}
    """
    shap_results = {}
    
    print("\nComputing SHAP values...")
    
    for name in SHAP_CONSENSUS_MODELS:
        if name not in trained_models:
            print(f"  WARNING: {name} not found in trained models, skipping")
            continue
        
        model = trained_models[name]
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        
        # Handle different SHAP output formats
        # For binary classification, some models return list of two arrays
        # or 3D arrays (n_samples, n_features, n_classes)
        if isinstance(shap_values, list):
            # Use positive class (malignant) SHAP values
            shap_values = shap_values[1]
        elif shap_values.ndim == 3:
            # 3D array: (n_samples, n_features, n_classes) — take class 1
            shap_values = shap_values[:, :, 1]
        
        # Ensure final shape is (n_samples, n_features)
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        
        expected_value = explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
        
        shap_results[name] = {
            "shap_values": shap_values,
            "expected_value": expected_value,
            "explainer": explainer,
        }
        
        print(f"  {name}: SHAP values computed "
              f"({shap_values.shape[0]} samples x {shap_values.shape[1]} features)")
    
    return shap_results


def compute_global_importance(shap_results, feature_names):
    """
    Compute global feature importance as mean |SHAP| values.
    
    Corresponds to Figure 2A (for XGBoost) and Table 3.
    
    Parameters
    ----------
    shap_results : dict
        Output from compute_shap_values.
    feature_names : list
        Feature names.
        
    Returns
    -------
    importance_df : dict
        {model_name: pd.DataFrame with columns ["Feature", "Mean |SHAP|", "Rank"]}
    """
    importance_df = {}
    
    for name, result in shap_results.items():
        sv = result["shap_values"]
        # Ensure 2D
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        mean_abs_shap = np.abs(sv).mean(axis=0)
        
        # Flatten in case of any remaining extra dimensions
        mean_abs_shap = np.asarray(mean_abs_shap).flatten()
        
        df = pd.DataFrame({
            "Feature": feature_names,
            "Mean |SHAP|": mean_abs_shap,
        })
        df = df.sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)
        df["Rank"] = range(1, len(df) + 1)
        
        importance_df[name] = df
    
    return importance_df


def compute_consensus_ranking(importance_dfs, feature_names):
    """
    Compute cross-model SHAP consensus ranking (Table 3).
    
    The consensus rank is the arithmetic mean of individual
    model ranks for each feature.
    
    Parameters
    ----------
    importance_dfs : dict
        {model_name: importance_df}
    feature_names : list
        Feature names.
        
    Returns
    -------
    consensus_df : pd.DataFrame
        Table 3 with ranks from each model and consensus rank.
    spearman_correlations : dict
        Pairwise Spearman rho between model rankings.
    """
    # Build rank lookup for each model
    rank_data = {"Feature": feature_names}
    
    for name, df in importance_dfs.items():
        rank_lookup = dict(zip(df["Feature"], df["Rank"]))
        rank_data[f"{name} Rank"] = [rank_lookup.get(f, 30) for f in feature_names]
    
    consensus_df = pd.DataFrame(rank_data)
    
    # Compute consensus (mean) rank
    rank_cols = [c for c in consensus_df.columns if "Rank" in c]
    consensus_df["Consensus Rank"] = consensus_df[rank_cols].mean(axis=1)
    consensus_df = consensus_df.sort_values("Consensus Rank").reset_index(drop=True)
    
    # Add mean |SHAP| from XGBoost (primary model)
    if "XGBoost" in importance_dfs:
        xgb_lookup = dict(zip(
            importance_dfs["XGBoost"]["Feature"],
            importance_dfs["XGBoost"]["Mean |SHAP|"],
        ))
        consensus_df["Mean |SHAP| (XGBoost)"] = [
            round(xgb_lookup.get(f, 0), 4) for f in consensus_df["Feature"]
        ]
    
    # Compute pairwise Spearman correlations
    model_names = list(importance_dfs.keys())
    spearman_correlations = {}
    
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            name_i, name_j = model_names[i], model_names[j]
            ranks_i = consensus_df[f"{name_i} Rank"].values
            ranks_j = consensus_df[f"{name_j} Rank"].values
            rho, pval = spearmanr(ranks_i, ranks_j)
            pair_key = f"{name_i} vs {name_j}"
            spearman_correlations[pair_key] = {"rho": round(rho, 4), "p": pval}
    
    # Print summary
    print("\nCross-model SHAP consensus (top 5):")
    for _, row in consensus_df.head(5).iterrows():
        print(f"  {row['Feature']}: Consensus Rank = {row['Consensus Rank']:.1f}")
    
    print("\nSpearman rank correlations:")
    for pair, vals in spearman_correlations.items():
        print(f"  {pair}: rho = {vals['rho']:.4f}")
    
    return consensus_df.head(N_SHAP_FEATURES), spearman_correlations


def compute_feature_correlations(X, feature_names, top_features):
    """
    Compute pairwise Pearson correlation matrix for top SHAP features.
    
    Corresponds to Supplementary Figure S2.
    
    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Raw or standardized feature matrix.
    feature_names : list
        All feature names.
    top_features : list
        Subset of top features to include.
        
    Returns
    -------
    corr_matrix : pd.DataFrame
        Pearson correlation matrix.
    """
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X, columns=feature_names)
    
    subset = X[[f for f in top_features if f in X.columns]]
    corr_matrix = subset.corr(method="pearson")
    
    return corr_matrix
