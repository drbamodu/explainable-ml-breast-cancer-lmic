# Explainable Machine Learning for Breast Cancer Prediction in Resource-Constrained Settings

**A Multi-Algorithmic Framework Integrating SHAP-Based Transparency with Clinical Decision Support**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-blue)](https://doi.org/10.5281/zenodo.XXXXXXX)

---

## Overview

This repository contains the complete analytical codebase for the manuscript:

> **"Explainable Machine Learning for Breast Cancer Prediction in Resource-Constrained Settings: A Multi-Algorithmic Framework Integrating SHAP-Based Transparency with Clinical Decision Support"**
>
> Published in *PLOS Digital Health* (2025)

The study systematically benchmarks eight supervised learning classifiers for FNAC-based breast cancer diagnosis, implements a comprehensive SHAP-based explainability pipeline, and contextualizes findings for deployment in low- and middle-income countries (LMICs) where specialist pathology capacity is constrained.

## Key Findings

- **Logistic Regression** achieved the highest test accuracy (98.25%) and MCC (0.962) while providing inherent interpretability
- **XGBoost and SVM** attained the highest AUC-ROC (0.996)
- **Worst perimeter**, **worst concave points**, and **worst area** were identified as the three most influential predictive features across all tree-based models (cross-model SHAP consensus)
- Interpretable models match complex ensembles in performance while offering superior calibration — critical for resource-limited deployment

## Repository Structure

```
├── run_analysis.py          # Main pipeline orchestrator
├── src/
│   ├── __init__.py
│   ├── config.py            # Central configuration & hyperparameters
│   ├── preprocessing.py     # Data loading, standardization, statistics
│   ├── models.py            # Model definitions, training, serialization
│   ├── evaluation.py        # Performance metrics, CV, calibration
│   ├── explainability.py    # SHAP analysis & consensus ranking
│   └── visualization.py     # All figure generation (Figures 1-5, S1-S2)
├── models/                  # Trained model objects (generated)
├── figures/                 # Publication-quality figures (generated)
├── results/                 # CSV tables (generated)
├── supplementary/           # TRIPOD checklist
├── requirements.txt         # Version-pinned dependencies
├── LICENSE                  # MIT License
└── README.md                # This file
```

## Quick Start

### Prerequisites

- Python 3.10 or higher
- No GPU required — all analyses run on standard CPU hardware

### Installation

```bash
# Clone the repository
git clone https://github.com/[REPOSITORY_URL].git
cd explainable-ml-breast-cancer

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Analysis

```bash
# Complete pipeline (~10-15 minutes)
python run_analysis.py

# Quick validation (skip figure generation)
python run_analysis.py --skip-figures

# Use pre-trained models (after initial run)
python run_analysis.py --load-models
```

### Outputs

After running the pipeline, you will find:

| Directory   | Contents                                              |
|-------------|-------------------------------------------------------|
| `models/`   | Serialized trained models (.joblib) + fitted scaler   |
| `figures/`  | All 7 publication figures (300 DPI PNG)                |
| `results/`  | CSV tables: Tables 1, 2, 3, S1, S2 + Spearman correlations |

## Dataset

The study uses the **Wisconsin Breast Cancer Diagnostic Dataset (WBCD)**, a publicly available benchmark dataset:

- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
- **Also available via**: `sklearn.datasets.load_breast_cancer()`
- **Specimens**: 569 FNA cytological specimens (212 malignant, 357 benign)
- **Features**: 30 nuclear morphometric features (10 properties × 3 statistics: mean, SE, worst)
- **Original curation**: Dr. William H. Wolberg, University of Wisconsin Hospitals

No external data download is required — the dataset is loaded directly from scikit-learn.

## Models

Eight classifiers representing distinct learning paradigms (see `src/config.py` for exact hyperparameters):

| Model                  | Type                      | Key Parameters              |
|------------------------|---------------------------|-----------------------------|
| Logistic Regression    | Linear (baseline)         | C=1.0, L2 penalty           |
| Random Forest          | Bagging ensemble          | 300 trees, depth=10         |
| XGBoost                | Gradient boosting         | 200 trees, lr=0.05          |
| LightGBM               | Histogram-based boosting  | 200 trees, 31 leaves        |
| SVM (RBF)              | Kernel-based              | C=10, RBF kernel             |
| Gradient Boosting      | Sequential ensemble       | 200 trees, depth=4          |
| Decision Tree          | Single tree (baseline)    | depth=5                     |
| K-Nearest Neighbors    | Instance-based            | k=7, distance-weighted       |

## Explainability Framework

The SHAP analysis pipeline includes:

1. **Global importance**: Mean |SHAP| across all test instances
2. **Cross-model consensus**: Feature ranking concordance across XGBoost, Random Forest, and LightGBM
3. **Dependence analysis**: Feature value → SHAP contribution relationships with quadratic trend estimation
4. **Calibration assessment**: Probability reliability for clinical risk communication

## Reproducibility

This codebase is designed for exact reproducibility:

- All random seeds are fixed (`RANDOM_SEED = 42`)
- All dependencies are version-pinned in `requirements.txt`
- The dataset is loaded programmatically (no manual download)
- Train/test split uses stratified sampling with fixed seed
- Complete pipeline runs in ~10-15 minutes on standard hardware

## Reporting Standards

This study adheres to the **TRIPOD-ML** (Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis) guidelines for machine learning-based prediction studies.

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@article{author2025explainable,
  title={Explainable Machine Learning for Breast Cancer Prediction in 
         Resource-Constrained Settings: A Multi-Algorithmic Framework 
         Integrating SHAP-Based Transparency with Clinical Decision Support},
  author={[Authors]},
  journal={PLOS Digital Health},
  year={2025},
  doi={10.1371/journal.pdig.XXXXXXX}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Contact

For questions or collaborations, please contact: [Corresponding author email]

---

*This work contributes to the emerging paradigm of Translational Equity in AI-assisted oncology, demonstrating that equitable cancer diagnosis requires not merely accurate algorithms but transparent, interpretable, and contextually appropriate decision-support systems.*
