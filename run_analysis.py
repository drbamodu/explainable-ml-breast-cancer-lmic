#!/usr/bin/env python3
"""
Explainable Machine Learning for Breast Cancer Prediction
in Resource-Constrained Settings
==========================================================

Main analysis pipeline orchestrator.

This script reproduces ALL results, tables, and figures reported
in the manuscript. It executes the complete analytical pipeline:

    1. Data loading and preprocessing (Section 2.2-2.3)
    2. Model training with specified hyperparameters (Section 2.4)
    3. Performance evaluation: test set + 10-fold CV (Section 2.5)
    4. SHAP explainability analysis (Section 2.6)
    5. Figure generation (Figures 1-5, S1-S2)
    6. Results table generation (Tables 1-3, S1-S2)
    7. Model serialization for deployment

Usage:
    python run_analysis.py                  # Full pipeline
    python run_analysis.py --skip-figures   # Skip figure generation
    python run_analysis.py --load-models    # Load pre-trained models

Estimated runtime: ~10-15 minutes on standard hardware (no GPU required).

Author: [Redacted for Peer Review]
License: MIT
"""

import argparse
import time
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress non-critical warnings for clean output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Local modules
from src.config import (
    RANDOM_SEED, SHAP_CONSENSUS_MODELS, LEARNING_CURVE_MODELS,
    CALIBRATION_MODELS, N_SHAP_FEATURES,
)
from src.preprocessing import load_data, split_and_scale, compute_descriptive_statistics
from src.models import build_models, train_models, save_models, load_models
from src.evaluation import (
    evaluate_test_set, evaluate_cross_validation,
    compute_calibration_data, compute_learning_curves,
    generate_results_tables,
)
from src.explainability import (
    compute_shap_values, compute_global_importance,
    compute_consensus_ranking, compute_feature_correlations,
)
from src.visualization import generate_all_figures


def parse_args():
    parser = argparse.ArgumentParser(
        description="Explainable ML for Breast Cancer Prediction — Full Analysis Pipeline"
    )
    parser.add_argument(
        "--skip-figures", action="store_true",
        help="Skip figure generation (useful for quick validation runs)"
    )
    parser.add_argument(
        "--load-models", action="store_true",
        help="Load pre-trained models instead of retraining"
    )
    parser.add_argument(
        "--output-dir", type=str, default=".",
        help="Base output directory (default: current directory)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    start_total = time.time()
    
    base_dir = Path(args.output_dir)
    figures_dir = base_dir / "figures"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    
    for d in [figures_dir, models_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("EXPLAINABLE ML FOR BREAST CANCER PREDICTION")
    print("Multi-Algorithmic Framework with SHAP-Based Transparency")
    print("=" * 70)
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Output directory: {base_dir.resolve()}")
    
    # =========================================================
    # PHASE 1: DATA LOADING AND PREPROCESSING
    # =========================================================
    print("\n" + "=" * 70)
    print("PHASE 1: DATA LOADING AND PREPROCESSING")
    print("=" * 70)
    
    X_raw, y, feature_names = load_data()
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(X_raw, y)
    
    # =========================================================
    # PHASE 2: MODEL TRAINING
    # =========================================================
    print("\n" + "=" * 70)
    print("PHASE 2: MODEL TRAINING")
    print("=" * 70)
    
    if args.load_models:
        print("Loading pre-trained models...")
        trained_models, scaler = load_models(str(models_dir))
    else:
        models = build_models()
        trained_models, training_times = train_models(models, X_train, y_train)
        save_models(trained_models, scaler, str(models_dir))
    
    # =========================================================
    # PHASE 3: PERFORMANCE EVALUATION
    # =========================================================
    print("\n" + "=" * 70)
    print("PHASE 3: PERFORMANCE EVALUATION")
    print("=" * 70)
    
    # 3a. Test set evaluation
    test_results, confusion_matrices, roc_data, pr_data = evaluate_test_set(
        trained_models, X_test, y_test
    )
    
    # 3b. Cross-validation (fresh instances needed since CV re-fits)
    from src.models import MODEL_CLASSES
    from src.config import MODEL_PARAMS as MP
    cv_models = {name: MODEL_CLASSES[name](**MP[name]) for name in MODEL_CLASSES}
    cv_results = evaluate_cross_validation(cv_models, X_train, y_train)
    
    # 3c. Calibration analysis
    calib_models = {k: v for k, v in trained_models.items() if k in CALIBRATION_MODELS}
    calibration_data = compute_calibration_data(calib_models, X_test, y_test)
    
    # 3d. Learning curves
    from src.models import MODEL_CLASSES
    from src.config import MODEL_PARAMS
    lc_models = {}
    for name in LEARNING_CURVE_MODELS:
        lc_models[name] = MODEL_CLASSES[name](**MODEL_PARAMS[name])
    learning_data = compute_learning_curves(lc_models, X_train, y_train)
    
    # =========================================================
    # PHASE 4: SHAP EXPLAINABILITY ANALYSIS
    # =========================================================
    print("\n" + "=" * 70)
    print("PHASE 4: SHAP EXPLAINABILITY ANALYSIS")
    print("=" * 70)
    
    # 4a. Compute SHAP values for tree-based models
    shap_results = compute_shap_values(trained_models, X_test, feature_names)
    
    # 4b. Global feature importance
    importance_dfs = compute_global_importance(shap_results, feature_names)
    
    # 4c. Cross-model consensus ranking
    consensus_df, spearman_corrs = compute_consensus_ranking(
        importance_dfs, feature_names
    )
    
    # 4d. Feature correlations (Supplementary Figure S2)
    top_features = consensus_df["Feature"].tolist()
    corr_matrix = compute_feature_correlations(X_raw, list(X_raw.columns), top_features)
    
    # =========================================================
    # PHASE 5: TABLE GENERATION
    # =========================================================
    print("\n" + "=" * 70)
    print("PHASE 5: GENERATING RESULTS TABLES")
    print("=" * 70)
    
    # Table 1: Descriptive statistics
    table1 = compute_descriptive_statistics(X_raw, y, list(X_raw.columns), top_features)
    table1.to_csv(results_dir / "table1_descriptive_statistics.csv", index=False)
    print(f"  Table 1 saved: {results_dir / 'table1_descriptive_statistics.csv'}")
    
    # Table 2 + Supplementary Table S2
    table2, table_s2 = generate_results_tables(test_results, cv_results)
    table2.to_csv(results_dir / "table2_model_performance.csv", index=False)
    table_s2.to_csv(results_dir / "table_s2_confusion_metrics.csv", index=False)
    print(f"  Table 2 saved: {results_dir / 'table2_model_performance.csv'}")
    print(f"  Table S2 saved: {results_dir / 'table_s2_confusion_metrics.csv'}")
    
    # Table 3: SHAP consensus ranking
    consensus_df.to_csv(results_dir / "table3_shap_consensus.csv", index=False)
    print(f"  Table 3 saved: {results_dir / 'table3_shap_consensus.csv'}")
    
    # Spearman correlations
    spearman_df = pd.DataFrame([
        {"Pair": k, "Spearman rho": v["rho"], "p-value": v["p"]}
        for k, v in spearman_corrs.items()
    ])
    spearman_df.to_csv(results_dir / "spearman_correlations.csv", index=False)
    
    # Supplementary Table S1: Hyperparameters (from config)
    from src.config import MODEL_PARAMS
    s1_rows = []
    for name, params in MODEL_PARAMS.items():
        param_str = ", ".join(f"{k}={v}" for k, v in params.items()
                              if k not in ["random_state", "verbose",
                                           "use_label_encoder", "eval_metric"])
        s1_rows.append({"Model": name, "Key Hyperparameters": param_str})
    table_s1 = pd.DataFrame(s1_rows)
    table_s1.to_csv(results_dir / "table_s1_hyperparameters.csv", index=False)
    print(f"  Table S1 saved: {results_dir / 'table_s1_hyperparameters.csv'}")
    
    # =========================================================
    # PHASE 6: FIGURE GENERATION
    # =========================================================
    if not args.skip_figures:
        figure_paths = generate_all_figures(
            roc_data=roc_data,
            pr_data=pr_data,
            shap_results=shap_results,
            X_test=X_test,
            feature_names=feature_names,
            importance_dfs=importance_dfs,
            confusion_matrices=confusion_matrices,
            calibration_data=calibration_data,
            test_results=test_results,
            learning_data=learning_data,
            corr_matrix=corr_matrix,
            output_dir=str(figures_dir),
        )
    else:
        print("\n[Figure generation skipped (--skip-figures)]")
    
    # =========================================================
    # SUMMARY
    # =========================================================
    elapsed = time.time() - start_total
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"Total runtime: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    print(f"\nOutputs:")
    print(f"  Models:  {models_dir}/")
    print(f"  Results: {results_dir}/")
    if not args.skip_figures:
        print(f"  Figures: {figures_dir}/")
    print(f"\nTo reproduce: python run_analysis.py")
    print(f"To load pre-trained models: python run_analysis.py --load-models")


if __name__ == "__main__":
    main()
