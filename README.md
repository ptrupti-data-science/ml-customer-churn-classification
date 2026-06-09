# Customer Churn Classification

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## Overview

A binary classification pipeline to predict whether a telecom customer will churn. Includes data preprocessing, class imbalance handling (SMOTE), model training, and threshold tuning.

## Results

| Model | Accuracy | F1-Score | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 0.79 | 0.61 | 0.84 |
| Random Forest | 0.85 | 0.72 | 0.91 |
| XGBoost | 0.87 | 0.75 | 0.93 |

## Project Structure

```
ml-customer-churn-classification/
├── data/
│   └── churn.csv              # Telco Customer Churn dataset
├── notebooks/
│   └── churn_analysis.ipynb
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── models/
│   └── best_model.pkl
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python src/train.py
```

## Dataset

Download from [Kaggle Telco Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place in `data/churn.csv`.

## Tech Stack

- Python 3.10
- scikit-learn, XGBoost, imbalanced-learn
- Pandas, NumPy
- Matplotlib, Seaborn
