"""
Visualization Module — Publication-Quality Figure Generation.

Generates all figures described in the manuscript:

Main Figures:
    Figure 1: ROC and Precision-Recall curves (Section 3.2)
    Figure 2: SHAP beeswarm + cross-model comparison (Section 3.3)
    Figure 3: Confusion matrices for top 4 ensembles (Section 3.4)
    Figure 4: Calibration curves + radar chart (Section 3.5)
    Figure 5: SHAP dependence plots for top 6 features (Section 3.6)

Supplementary Figures:
    Figure S1: Learning curves for 6 classifiers
    Figure S2: Pearson correlation heatmap for top 15 features
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap
from pathlib import Path

from src.config import (
    FIGURE_DPI, FIGURE_FORMAT, COLOR_PALETTE, N_SHAP_FEATURES,
    CONFUSION_MATRIX_MODELS, CALIBRATION_MODELS, RADAR_MODELS,
    LEARNING_CURVE_MODELS,
)


# Global matplotlib settings for publication quality
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": FIGURE_DPI,
    "savefig.dpi": FIGURE_DPI,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_figure(fig, filename, output_dir="figures"):
    """Save figure to the specified directory."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    filepath = path / f"{filename}.{FIGURE_FORMAT}"
    fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {filepath}")
    return filepath


# =============================================================
# FIGURE 1: ROC and Precision-Recall Curves
# =============================================================
def plot_figure1_roc_pr(roc_data, pr_data, output_dir="figures"):
    """
    Generate Figure 1: ROC and PR curves for all classifiers.
    
    Panel A: ROC curves with AUC values
    Panel B: Precision-Recall curves with Average Precision scores
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Panel A: ROC curves
    for name, (fpr, tpr, auc_val) in roc_data.items():
        color = COLOR_PALETTE.get(name, "#333333")
        ax1.plot(fpr, tpr, color=color, linewidth=1.5,
                 label=f"{name} (AUC = {auc_val:.3f})")
    
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="Random (AUC = 0.500)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("A. Receiver Operating Characteristic (ROC) Curves")
    ax1.legend(loc="lower right", fontsize=7, framealpha=0.9)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    
    # Panel B: Precision-Recall curves
    for name, (prec, rec, ap) in pr_data.items():
        color = COLOR_PALETTE.get(name, "#333333")
        ax2.plot(rec, prec, color=color, linewidth=1.5,
                 label=f"{name} (AP = {ap:.3f})")
    
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("B. Precision-Recall Curves")
    ax2.legend(loc="lower left", fontsize=7, framealpha=0.9)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([-0.02, 1.02])
    
    fig.tight_layout(pad=3.0)
    return save_figure(fig, "figure1_roc_pr", output_dir)


# =============================================================
# FIGURE 2: SHAP Beeswarm + Cross-Model Comparison
# =============================================================
def plot_figure2_shap(shap_results, X_test, feature_names,
                      importance_dfs, output_dir="figures"):
    """
    Generate Figure 2: SHAP-based explainability analysis.
    
    Panel A: SHAP beeswarm plot (XGBoost)
    Panel B: Cross-model mean |SHAP| comparison
    """
    fig = plt.figure(figsize=(16, 8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.2, 1])
    
    # Panel A: Beeswarm plot (XGBoost)
    ax1 = fig.add_subplot(gs[0])
    xgb_shap = shap_results["XGBoost"]["shap_values"]
    
    # Use shap library's summary plot
    plt.sca(ax1)
    shap.summary_plot(
        xgb_shap, X_test,
        feature_names=feature_names,
        max_display=N_SHAP_FEATURES,
        show=False,
        plot_size=None,
    )
    ax1.set_title("A. SHAP Beeswarm Plot (XGBoost)", fontsize=12, pad=10)
    ax1.set_xlabel("SHAP value (impact on model output)")
    
    # Panel B: Cross-model comparison bar chart
    ax2 = fig.add_subplot(gs[1])
    
    # Get top features from XGBoost ranking
    top_features = importance_dfs["XGBoost"].head(N_SHAP_FEATURES)["Feature"].tolist()
    
    bar_width = 0.25
    y_pos = np.arange(len(top_features))
    
    model_colors = {
        "XGBoost": "#FF5722",
        "Random Forest": "#4CAF50",
        "LightGBM": "#9C27B0",
    }
    
    for i, (name, df) in enumerate(importance_dfs.items()):
        lookup = dict(zip(df["Feature"], df["Mean |SHAP|"]))
        values = [lookup.get(f, 0) for f in top_features]
        ax2.barh(y_pos + i * bar_width, values, bar_width,
                 color=model_colors.get(name, "#666"),
                 label=name, alpha=0.85)
    
    ax2.set_yticks(y_pos + bar_width)
    ax2.set_yticklabels(top_features, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean |SHAP| value")
    ax2.set_title("B. Cross-Model Feature Importance", fontsize=12, pad=10)
    ax2.legend(fontsize=8)
    
    fig.tight_layout(pad=3.0)
    return save_figure(fig, "figure2_shap_analysis", output_dir)


# =============================================================
# FIGURE 3: Confusion Matrices
# =============================================================
def plot_figure3_confusion(confusion_matrices, output_dir="figures"):
    """
    Generate Figure 3: Confusion matrices for top 4 ensemble models.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    panel_labels = ["A", "B", "C", "D"]
    
    for idx, name in enumerate(CONFUSION_MATRIX_MODELS):
        if name not in confusion_matrices:
            continue
        ax = axes[idx // 2, idx % 2]
        cm = confusion_matrices[name]
        
        # Compute percentages within each true class
        cm_pct = cm.astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = cm_pct / row_sums * 100
        
        # Create annotation strings with counts and percentages
        annot = np.array([
            [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"
             for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ])
        
        sns.heatmap(
            cm, annot=annot, fmt="", cmap="Blues", ax=ax,
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"],
            cbar=False, linewidths=1, linecolor="white",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"{panel_labels[idx]}. {name}", fontsize=11, fontweight="bold")
    
    fig.suptitle("Confusion Matrices — Independent Test Set", fontsize=13, y=1.02)
    fig.tight_layout(pad=2.0)
    return save_figure(fig, "figure3_confusion_matrices", output_dir)


# =============================================================
# FIGURE 4: Calibration Curves + Radar Chart
# =============================================================
def plot_figure4_calibration_radar(calibration_data, test_results,
                                   output_dir="figures"):
    """
    Generate Figure 4: Calibration and multi-metric performance.
    
    Panel A: Probability calibration curves (reliability diagrams)
    Panel B: Radar chart of six performance dimensions
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    subplot_kw={"projection": None})
    
    # Panel A: Calibration curves
    for name in CALIBRATION_MODELS:
        if name not in calibration_data:
            continue
        fraction_pos, mean_pred = calibration_data[name]
        color = COLOR_PALETTE.get(name, "#333")
        ax1.plot(mean_pred, fraction_pos, "s-", color=color,
                 label=name, markersize=5, linewidth=1.5)
    
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Fraction of Positives")
    ax1.set_title("A. Probability Calibration Curves")
    ax1.legend(fontsize=8)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    
    # Panel B: Radar chart
    ax2.remove()
    ax2 = fig.add_subplot(122, polar=True)
    
    categories = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC", "MCC"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the polygon
    
    for name in RADAR_MODELS:
        row = test_results[test_results["Model"] == name]
        if row.empty:
            continue
        
        values = [row.iloc[0][cat] for cat in categories]
        # Normalize MCC to 0-1 range for comparability
        values[-1] = (values[-1] + 1) / 2  # MCC ranges [-1, 1]
        values += values[:1]
        
        color = COLOR_PALETTE.get(name, "#333")
        ax2.plot(angles, values, "o-", color=color, linewidth=1.5,
                 markersize=4, label=name)
        ax2.fill(angles, values, color=color, alpha=0.05)
    
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, fontsize=8)
    ax2.set_ylim(0.85, 1.02)
    ax2.set_title("B. Multi-Metric Performance\nComparison", fontsize=12, pad=20)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
    
    fig.tight_layout(pad=3.0)
    return save_figure(fig, "figure4_calibration_radar", output_dir)


# =============================================================
# FIGURE 5: SHAP Dependence Plots
# =============================================================
def plot_figure5_dependence(shap_results, X_test, feature_names,
                            importance_dfs, output_dir="figures"):
    """
    Generate Figure 5: SHAP dependence plots for top 6 features.
    """
    # Get top 6 features from XGBoost
    top6 = importance_dfs["XGBoost"].head(6)["Feature"].tolist()
    xgb_shap = shap_results["XGBoost"]["shap_values"]
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes_flat = axes.flatten()
    
    for idx, feat_name in enumerate(top6):
        ax = axes_flat[idx]
        feat_idx = feature_names.index(feat_name)
        
        feat_values = X_test[:, feat_idx]
        shap_values = xgb_shap[:, feat_idx]
        
        # Scatter plot colored by feature value
        scatter = ax.scatter(
            feat_values, shap_values,
            c=feat_values, cmap="coolwarm", s=15, alpha=0.7,
            edgecolors="none",
        )
        
        # Quadratic trend line
        coeffs = np.polyfit(feat_values, shap_values, 2)
        x_smooth = np.linspace(feat_values.min(), feat_values.max(), 100)
        y_smooth = np.polyval(coeffs, x_smooth)
        ax.plot(x_smooth, y_smooth, "k--", linewidth=1.5, alpha=0.6)
        
        # Reference line at SHAP = 0
        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.8, alpha=0.5)
        
        ax.set_xlabel(feat_name, fontsize=9)
        ax.set_ylabel("SHAP value", fontsize=9)
        ax.set_title(feat_name, fontsize=10, fontweight="bold")
    
    fig.suptitle("SHAP Dependence Plots — Top 6 Features (XGBoost)",
                 fontsize=13, y=1.02)
    fig.tight_layout(pad=2.0)
    return save_figure(fig, "figure5_shap_dependence", output_dir)


# =============================================================
# SUPPLEMENTARY FIGURE S1: Learning Curves
# =============================================================
def plot_figure_s1_learning(learning_data, output_dir="figures"):
    """
    Generate Supplementary Figure S1: Learning curves for 6 classifiers.
    """
    n_models = len(learning_data)
    ncols = 3
    nrows = (n_models + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
    axes_flat = axes.flatten() if n_models > 1 else [axes]
    
    for idx, (name, (sizes, train_sc, val_sc)) in enumerate(learning_data.items()):
        ax = axes_flat[idx]
        
        train_mean = train_sc.mean(axis=1)
        train_std = train_sc.std(axis=1)
        val_mean = val_sc.mean(axis=1)
        val_std = val_sc.std(axis=1)
        
        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std,
                         alpha=0.15, color="blue")
        ax.fill_between(sizes, val_mean - val_std, val_mean + val_std,
                         alpha=0.15, color="red")
        ax.plot(sizes, train_mean, "o-", color="blue", markersize=4,
                linewidth=1.5, label="Training accuracy")
        ax.plot(sizes, val_mean, "o-", color="red", markersize=4,
                linewidth=1.5, label="5-fold CV accuracy")
        
        ax.set_xlabel("Training Set Size")
        ax.set_ylabel("Accuracy")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.legend(fontsize=7, loc="lower right")
        ax.set_ylim(0.85, 1.02)
        ax.grid(True, alpha=0.3)
    
    # Remove empty subplots
    for idx in range(len(learning_data), len(axes_flat)):
        axes_flat[idx].set_visible(False)
    
    fig.suptitle("Learning Curves — Training vs Cross-Validation Accuracy",
                 fontsize=13, y=1.02)
    fig.tight_layout(pad=2.0)
    return save_figure(fig, "figure_s1_learning_curves", output_dir)


# =============================================================
# SUPPLEMENTARY FIGURE S2: Correlation Heatmap
# =============================================================
def plot_figure_s2_correlation(corr_matrix, output_dir="figures"):
    """
    Generate Supplementary Figure S2: Pearson correlation heatmap.
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        ax=ax, square=True,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        linewidths=0.5, linecolor="white",
        annot_kws={"size": 7},
    )
    
    ax.set_title("Pairwise Pearson Correlation — Top 15 SHAP-Ranked Features",
                 fontsize=13, pad=15)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    
    fig.tight_layout()
    return save_figure(fig, "figure_s2_correlation_heatmap", output_dir)


def generate_all_figures(
    roc_data, pr_data, shap_results, X_test, feature_names,
    importance_dfs, confusion_matrices, calibration_data,
    test_results, learning_data, corr_matrix, output_dir="figures"
):
    """
    Generate all manuscript figures in a single call.
    
    Returns
    -------
    figure_paths : dict
        {figure_name: filepath}
    """
    print("\n" + "=" * 60)
    print("GENERATING PUBLICATION FIGURES")
    print("=" * 60)
    
    paths = {}
    
    print("\nFigure 1: ROC and Precision-Recall curves...")
    paths["figure1"] = plot_figure1_roc_pr(roc_data, pr_data, output_dir)
    
    print("Figure 2: SHAP beeswarm + cross-model comparison...")
    paths["figure2"] = plot_figure2_shap(
        shap_results, X_test, feature_names, importance_dfs, output_dir
    )
    
    print("Figure 3: Confusion matrices...")
    paths["figure3"] = plot_figure3_confusion(confusion_matrices, output_dir)
    
    print("Figure 4: Calibration curves + radar chart...")
    paths["figure4"] = plot_figure4_calibration_radar(
        calibration_data, test_results, output_dir
    )
    
    print("Figure 5: SHAP dependence plots...")
    paths["figure5"] = plot_figure5_dependence(
        shap_results, X_test, feature_names, importance_dfs, output_dir
    )
    
    print("Supplementary Figure S1: Learning curves...")
    paths["figure_s1"] = plot_figure_s1_learning(learning_data, output_dir)
    
    print("Supplementary Figure S2: Correlation heatmap...")
    paths["figure_s2"] = plot_figure_s2_correlation(corr_matrix, output_dir)
    
    print(f"\nAll {len(paths)} figures generated successfully.")
    return paths
