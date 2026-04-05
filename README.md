# Fetal Health Classification Pipeline

This repository contains an end-to-end Machine Learning pipeline for the early detection and classification of fetal health using Cardiotocography (CTG) data.

## Project Overview

Cardiotocography is a non-invasive medical procedure used to monitor the fetal heart rate and uterine contractions during pregnancy. This system predicts the fetal health status based on these metrics into three categories:

- **Normal**: Fetal health is stable.
- **Suspect**: Fetal health may require closer monitoring.
- **Pathological**: Fetal health is at risk.

## Pipeline Features

1. **Robust Preprocessing**: Standardizes features, drops noisy columns based on importance rankings, and removes any redundant correlations.
2. **Imbalance Handling**: Since normal cases vastly outnumber pathological cases, the Synthetic Minority Over-sampling Technique (SMOTE) is employed strictly within the cross-validation loops to prevent data leakage.
3. **Model Ensembling**: Evaluates multiple top-tier models (Decision Trees, Random Forests, LightGBM, CatBoost) dynamically.
4. **Performance Validation**: Employs a strict 5-fold Stratified Cross Validation method ensuring models perform truthfully on unseen test subsets.

## Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed along with the data stack libraries:
```bash
pip install pandas numpy scikit-learn seaborn matplotlib imbalanced-learn
# Optional but recommended for faster training trees:
pip install lightgbm catboost
```

### Running the Notebook

Simply start a Jupyter server or use an IDE like VS Code to open the provided `fetal_health_clean.ipynb`:
```bash
jupyter notebook
```
Navigate to `fetal_health_clean.ipynb` and run all cells sequentially. Results are thoroughly documented inside.

## Conclusion

This project successfully proves that ensemble machine learning models can accurately distinguish minute physiological differences in CTG data, granting healthcare professionals an automated "second opinion" to ensure fetal safety.
